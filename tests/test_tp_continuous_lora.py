"""TP2/TP4 LoRA refill, request streams, dynamic weights and cache invalidation controls."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_tp_rollout import tiny_mqa as tiny_mqa

from gemma4_posttrain_jax.lora import LoRAConfig, init_lora_params, prepare_lora_params
from gemma4_posttrain_jax.sampler import SamplerConfig
from gemma4_posttrain_jax.tp_rollout import (
    make_tp_continuous_batcher,
    make_tp_mesh,
    tp_lora_param_specs,
    tp_param_specs,
    tp_shardings,
)

pytestmark = pytest.mark.skipif(len(jax.devices()) != 4, reason="requires four CPU or TPU devices")


def setup_weights(tiny_mqa, tp_size, dtype):
    params, config = tiny_mqa
    mesh = make_tp_mesh(1, tp_size, jax.devices()[-tp_size:])
    settings = LoRAConfig()
    adapters = init_lora_params(params, settings, jax.random.PRNGKey(17))
    rng = np.random.default_rng(19)
    adapters = jax.tree.map(lambda v: v + jnp.asarray(rng.normal(0, 0.01, v.shape), jnp.float32), adapters)
    adapters = prepare_lora_params(adapters, settings)
    specs = tp_param_specs(params)
    params = jax.device_put(jax.tree.map(lambda v: v.astype(dtype), params), tp_shardings(mesh, specs))
    adapters = jax.device_put(adapters, tp_shardings(mesh, tp_lora_param_specs(adapters)))
    return params, config, adapters, dict(mesh=mesh, param_specs=specs)


def requests():
    ids = np.repeat(np.array([[0, 0, 2, 13], [2, 5, 16, 12], [0, 2, 7, 18]], np.int32), 2, axis=0)
    identities = np.array([[701, 0], [701, 1], [702, 0], [702, 1], [703, 0], [703, 1]], np.uint32)
    return ids, dict(identities=identities, group_size=2, limits=np.array([1, 7, 2, 6, 7, 3], np.int32))


def grouped_requests():
    prompts = np.array([[0, 0, 2, 13], [2, 5, 16, 12], [0, 2, 7, 18]], np.int32)
    ids = np.repeat(prompts, 4, axis=0)
    identities = np.stack((np.repeat(np.array([701, 702, 703]), 4), np.tile(np.arange(4), 3)), axis=1)
    limits = np.tile(np.array([1, 7, 2, 6], np.int32), 3)
    return ids, dict(identities=identities, group_size=4, limits=limits)


def assert_trajectory(actual, expected, *, exact_probabilities=False):
    for field in ("prompt_ids", "completion_ids", "completion_mask", "lengths"):
        np.testing.assert_array_equal(getattr(actual.rollout, field), getattr(expected.rollout, field))
    for field in ("request_ids", "group_ids", "candidate_indices", "finish_reasons", "generation_limits"):
        np.testing.assert_array_equal(getattr(actual, field), getattr(expected, field))
    for left, right in (
        (actual.rollout.rollout_logps, expected.rollout.rollout_logps),
        (actual.proposal_logps, expected.proposal_logps),
    ):
        if exact_probabilities:
            assert np.asarray(left).tobytes() == np.asarray(right).tobytes()
        else:
            np.testing.assert_allclose(left, right, atol=2e-5, rtol=0)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_fp32_refill_matches_static_requests_and_clears_reused_slots(tiny_mqa, tp_size):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, jnp.float32)
    sampler = SamplerConfig(4, 7, temperature=1, seed=23, eos_ids=(1,))
    ids, request = requests()
    with jax.default_device(options["mesh"].devices.flat[0]):
        static = make_tp_continuous_batcher(config, sampler, slots=2, decode_quantum=3, refill=False, **options)
        expected = static.generate(params, ids, ids != 0, lora=adapters, **request)
        engine = make_tp_continuous_batcher(config, sampler, slots=2, decode_quantum=3, **options)
        actual = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert engine.metrics.refilled_requests == 4
        # The refill boundary changes which rows share a decode batch. Keep token and state
        # semantics exact, but bound probabilities instead of requiring cross-schedule bits.
        assert_trajectory(actual, expected, exact_probabilities=False)
        repeated = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert engine.metrics.compilations == 0
        assert_trajectory(repeated, actual, exact_probabilities=True)


@pytest.mark.parametrize("tp_size", [2, 4])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_refill_repeat_is_bytewise_stable_for_each_model_dtype(tiny_mqa, tp_size, dtype):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, dtype)
    sampler = SamplerConfig(4, 7, temperature=1, seed=23, eos_ids=(1,))
    ids, request = requests()
    with jax.default_device(options["mesh"].devices.flat[0]):
        engine = make_tp_continuous_batcher(config, sampler, slots=2, decode_quantum=3, **options)
        first = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        repeated = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert engine.metrics.compilations == 0
        assert_trajectory(repeated, first, exact_probabilities=True)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_decode_quantum_batches_refills_and_compacts_prefill(tiny_mqa, tp_size):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, jnp.float32)
    sampler = SamplerConfig(4, 7, temperature=1, seed=23, eos_ids=(1,))
    ids, request = requests()
    results = {}
    observed_rows = {}
    decode_calls = {}
    with jax.default_device(options["mesh"].devices.flat[0]):
        for quantum in (1, 3):
            engine = make_tp_continuous_batcher(config, sampler, slots=4, decode_quantum=quantum, **options)
            prefill_rows = []
            original_call = engine._call

            def observe(kind, function, *values, _prefill_rows=prefill_rows, _original_call=original_call):
                if kind == "prefill":
                    _prefill_rows.append(int(values[1].shape[0]))
                return _original_call(kind, function, *values)

            engine._call = observe
            results[quantum] = engine.generate(params, ids, ids != 0, lora=adapters, **request)
            observed_rows[quantum] = prefill_rows
            decode_calls[quantum] = engine.metrics.decode_calls
            assert engine.metrics.prefill_rows == sum(prefill_rows)

    assert 2 in observed_rows[3]
    assert decode_calls[3] < decode_calls[1]
    assert_trajectory(results[3], results[1], exact_probabilities=False)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_new_policy_reuses_program_but_not_adapter_or_prefix(tiny_mqa, tp_size):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, jnp.float32)
    zero = jax.tree.map(jnp.zeros_like, adapters)
    sampler = SamplerConfig(4, 7, temperature=0, seed=23, eos_ids=(1,))
    ids, request = requests()
    with jax.default_device(options["mesh"].devices.flat[0]):
        engine = make_tp_continuous_batcher(config, sampler, slots=2, prefix_reuse=True, **options)
        first = engine.generate(params, ids, ids != 0, lora=adapters, policy_version=7, **request)
        second = engine.generate(params, ids, ids != 0, lora=zero, policy_version=8, **request)
        assert engine.metrics.compilations == 0
        fresh = make_tp_continuous_batcher(config, sampler, slots=2, prefix_reuse=True, **options)
        expected = fresh.generate(params, ids, ids != 0, lora=zero, policy_version=8, **request)
        assert_trajectory(second, expected, exact_probabilities=True)
        assert first.policy_version == 7 and second.policy_version == 8
        assert np.max(np.abs(np.asarray(first.rollout.rollout_logps) - second.rollout.rollout_logps)) > 1e-5


@pytest.mark.parametrize("tp_size", [2, 4])
def test_prefix_reuse_shares_g4_prefill_and_preserves_fp32_trajectory(tiny_mqa, tp_size):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, jnp.float32)
    sampler = SamplerConfig(4, 7, temperature=1, seed=23, eos_ids=(1,))
    ids, request = grouped_requests()
    with jax.default_device(options["mesh"].devices.flat[0]):
        static = make_tp_continuous_batcher(
            config, sampler, slots=2, decode_quantum=3, refill=False, prefix_reuse=False, **options
        )
        expected = static.generate(params, ids, ids != 0, lora=adapters, **request)
        engine = make_tp_continuous_batcher(config, sampler, slots=2, decode_quantum=3, prefix_reuse=True, **options)
        actual = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert engine.metrics.prefix_cache_hits > 0
        assert engine.metrics.prefill_rows < len(ids)
        # Different prefill row counts can change the last bits of FP32 logits;
        # keep token trajectories exact and bound the probability drift.
        assert_trajectory(actual, expected, exact_probabilities=False)
        repeated = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert_trajectory(repeated, actual, exact_probabilities=True)


@pytest.mark.parametrize("tp_size", [2, 4])
def test_fixed_prefix_prefill_batches_full_pool_and_repeats_exactly(tiny_mqa, tp_size):
    params, config, adapters, options = setup_weights(tiny_mqa, tp_size, jnp.float32)
    sampler = SamplerConfig(4, 7, temperature=1, seed=23, eos_ids=(1,))
    ids, request = grouped_requests()
    with jax.default_device(options["mesh"].devices.flat[0]):
        engine = make_tp_continuous_batcher(
            config,
            sampler,
            slots=2,
            decode_quantum=3,
            prefix_reuse=True,
            prefill_batch_rows=2,
            **options,
        )
        calls = []
        original_call = engine._call

        def observe(kind, function, *values):
            calls.append((kind, tuple(values[1].shape) if kind == "prefill" else None))
            return original_call(kind, function, *values)

        engine._call = observe
        first = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert calls[:2] == [("prefill", (2, 4)), ("prefill", (2, 4))]
        assert engine.metrics.prefill_calls == 2
        assert engine.metrics.prefill_rows == 4
        assert engine.metrics.prefix_cache_hits == 9

        calls.clear()
        repeated = engine.generate(params, ids, ids != 0, lora=adapters, **request)
        assert calls[:2] == [("prefill", (2, 4)), ("prefill", (2, 4))]
        assert engine.metrics.compilations == 0
        assert_trajectory(repeated, first, exact_probabilities=True)


def test_lora_rejects_unqualified_collective(tiny_mqa):
    params, config, adapters, options = setup_weights(tiny_mqa, 4, jnp.float32)
    engine = make_tp_continuous_batcher(config, SamplerConfig(4, 7), slots=2, allreduce="one_shot", **options)
    ids, request = requests()
    with pytest.raises(ValueError, match="LoRA"):
        engine.generate(params, ids, ids != 0, lora=adapters, **request)
