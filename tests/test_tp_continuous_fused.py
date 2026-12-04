"""Four-chip TPU controls for fused row sharding with per-request KV positions."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import TINY_A, build_hf_model

from gemma4_posttrain_jax.model import config_from_hf
from gemma4_posttrain_jax.sampler import SamplerConfig
from gemma4_posttrain_jax.tp_rollout import (
    generate_compiler_options,
    make_tp_continuous_batcher,
    make_tp_mesh,
    prepare_tp_params,
    tp_fixed_history,
    tp_param_specs,
    tp_prefill,
)
from gemma4_posttrain_jax.weights import convert_gemma4_text_params

pytestmark = pytest.mark.tpu


@pytest.fixture(scope="module")
def fused_model():
    if jax.default_backend() != "tpu" or len(jax.devices()) != 4:
        pytest.skip("requires four TPU chips to execute fused communication kernels")
    # Retain shared KV, distinct head dimensions, PLE and a sliding ring; cover a full vector tile.
    values = dict(
        TINY_A,
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=8,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=32,
        hidden_size_per_layer_input=128,
        vocab_size=128,
        vocab_size_per_layer_input=128,
    )
    model = build_hf_model(values, seed=7, weight_std=0.03, norm_std=0.05, layer_scalar_min=0.8)
    config = config_from_hf(values)
    return convert_gemma4_text_params(model.state_dict().__getitem__, config), config


@pytest.mark.parametrize("dtype,tolerance", [(jnp.float32, 2e-5), (jnp.bfloat16, 3e-2)])
@pytest.mark.parametrize("stream", [False, True, "prefetch"])
def test_fused_local_rows_keep_request_cache_positions(fused_model, dtype, tolerance, stream):
    params, config = fused_model
    mesh = make_tp_mesh(1, 4)
    current, _ = prepare_tp_params(params, mesh, dtype=dtype, attention_rows=True)
    prompts = np.arange(11, 119, dtype=np.int32).reshape(12, 9)
    for row in range(12):
        prompts[row, : (row % 3) * 3] = 0
    ids = np.repeat(prompts, 4, axis=0)
    limits = np.tile(np.asarray([1, 7, 2, 5], np.int32), 12)
    identities = np.stack((np.full(48, 19, np.uint32), np.arange(48, dtype=np.uint32)), axis=1)
    sampler = SamplerConfig(9, 7, temperature=0.8)
    options = dict(
        mesh=mesh,
        param_specs=tp_param_specs(params, attention_rows=True),
        slots=32,
        decode_quantum=3,
        prefix_reuse=True,
        prefill_widths=(3, 6),
        prefill_chunk_size=2,
        prefill_fp32=True,
    )
    results = []
    orders = []
    # Keep fused arithmetic fixed; different fusion layouts are not a reference for KV positions.
    for refill in (True, False):
        completed = []

        def decide(trajectory, completed=completed):
            group = int(trajectory.request_ids[0, 1]) // 4
            completed.append(group)
            return group % 2 == 1

        engine = make_tp_continuous_batcher(
            config, sampler, allreduce="one_shot_fused_high_rows_local", refill=refill, **options
        )
        controls = dict(group_decider=decide, target_groups=5, max_outstanding_groups=5) if stream else {}
        if stream == "prefetch":
            controls.update(max_outstanding_groups=7, prefetch_groups=2)
        result = engine.generate(
            current,
            ids,
            ids != 0,
            key=jax.random.key(173),
            identities=identities,
            limits=limits,
            group_size=4,
            policy_version=3,
            **controls,
        )
        expected_rows = 44 if stream == "prefetch" else 40 if stream else 48
        assert engine.metrics.refilled_requests > 0
        assert engine.metrics.generated_tokens == int(limits[:expected_rows].sum())
        assert engine.metrics.prefill_chunks > engine.metrics.prefill_calls
        np.testing.assert_array_equal(result.request_ids, identities[:expected_rows])
        np.testing.assert_array_equal(result.rollout.lengths, limits[:expected_rows])
        if stream:
            assert engine.metrics.accepted_groups == 5
            assert sorted(completed) == list(range(expected_rows // 4))
        results.append(result)
        orders.append(completed)
    actual, expected = results
    assert sorted(orders[0]) == sorted(orders[1])
    for name in ("completion_ids", "completion_mask", "lengths"):
        np.testing.assert_array_equal(getattr(actual.rollout, name), getattr(expected.rollout, name))
    np.testing.assert_allclose(actual.rollout.rollout_logps, expected.rollout.rollout_logps, atol=tolerance)
    np.testing.assert_allclose(actual.proposal_logps, expected.proposal_logps, atol=tolerance)
    np.testing.assert_array_equal(actual.finish_reasons, expected.finish_reasons)
    np.testing.assert_array_equal(actual.group_ids, expected.group_ids)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_fused_vector_positions_match_legacy_scalar_history(fused_model, dtype):
    params, config = fused_model
    mesh = make_tp_mesh(1, 4)
    specs = tp_param_specs(params, attention_rows=True)
    current, _ = prepare_tp_params(params, mesh, dtype=dtype, attention_rows=True)
    ids = np.resize(np.arange(11, 119, dtype=np.int32), (32, 9))
    ids[::2, :3] = 0
    history = np.resize(np.arange(3, 127, dtype=np.int32), (32, 7))
    _, cache = jax.jit(
        lambda weights: tp_prefill(
            weights, config, ids, ids != 0, mesh=mesh, max_new_tokens=7, param_specs=specs, attention_rows=True
        )
    )(current)
    allreduce = "one_shot_fused_high_rows_local"
    run = jax.jit(
        lambda weights, kv: tp_fixed_history(
            weights,
            config,
            kv,
            history,
            np.ones_like(history, bool),
            (ids != 0).sum(-1),
            mesh=mesh,
            param_specs=specs,
            reference_length=7,
            allreduce=allreduce,
        ),
        compiler_options=generate_compiler_options(allreduce),
    )
    scalar_scores, scalar_cache = run(current, cache)
    vector_scores, vector_cache = run(current, cache._replace(length=jnp.broadcast_to(cache.length, (32,))))
    np.testing.assert_array_equal(vector_scores, scalar_scores)
    expected = scalar_cache._replace(length=jnp.broadcast_to(scalar_cache.length, (32,)))
    for actual, reference in zip(jax.tree.leaves(vector_cache), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(actual, reference)
