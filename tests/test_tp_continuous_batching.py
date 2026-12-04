"""Four-device TP/DP controls for per-request positions, refill and complete request pools."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_tp_rollout import tiny_mqa as tiny_mqa

from gemma4_posttrain_jax.continuous_batching import ContinuousBatcher
from gemma4_posttrain_jax.sampler import SamplerConfig
from gemma4_posttrain_jax.sharding import make_mesh, shard_gemma4_text_params
from gemma4_posttrain_jax.tp_rollout import (
    attention_rows,
    make_tp_continuous_batcher,
    make_tp_mesh,
    prepare_tp_params,
    tp_param_specs,
)

pytestmark = pytest.mark.skipif(len(jax.devices()) != 4, reason="requires four CPU or TPU devices")


@pytest.mark.parametrize("dp,tp,allreduce", [(1, 4, "xla"), (2, 2, "xla"), (1, 4, "xla_rows")])
@pytest.mark.parametrize("reuse", [False, True])
def test_tp_refill_matches_request_reference(tiny_mqa, dp, tp, allreduce, reuse):
    params, config = tiny_mqa
    ids = np.repeat(np.asarray([[0, 11], [21, 22], [0, 31], [41, 42]], np.int32), 2, axis=0)
    limits = np.asarray([1, 5, 2, 3, 6, 2, 4, 1], np.int32)
    identities = np.stack((np.full(8, 11, np.uint32), np.arange(8, dtype=np.uint32)), axis=1)
    sampler = SamplerConfig(2, 6, temperature=0.8)
    expected = ContinuousBatcher(config, sampler, slots=2, decode_quantum=2).generate(
        params, ids, ids != 0, group_size=2, identities=identities, limits=limits
    )
    mesh = make_tp_mesh(dp, tp)
    rows_mode = attention_rows(allreduce)
    current, _ = prepare_tp_params(params, mesh, dtype=jnp.float32, attention_rows=rows_mode)
    engine = make_tp_continuous_batcher(
        config,
        sampler,
        mesh=mesh,
        param_specs=tp_param_specs(params, attention_rows=rows_mode),
        slots=4,
        decode_quantum=3,
        allreduce=allreduce,
        prefix_reuse=reuse,
        prefill_widths=(1,) if reuse else (),
        sort_prompts=reuse,
    )
    actual = engine.generate(current, ids, ids != 0, group_size=2, identities=identities, limits=limits)
    np.testing.assert_array_equal(actual.rollout.completion_ids, expected.rollout.completion_ids)
    np.testing.assert_allclose(actual.rollout.rollout_logps, expected.rollout.rollout_logps, atol=2e-5)
    np.testing.assert_allclose(actual.proposal_logps, expected.proposal_logps, atol=2e-5)
    np.testing.assert_array_equal(actual.finish_reasons, expected.finish_reasons)
    np.testing.assert_array_equal(actual.request_ids, identities)
    assert engine.metrics.refilled_requests == 4
    if reuse:
        assert engine.metrics.prefix_cache_hits == 4


@pytest.mark.parametrize("reuse", [False, True])
def test_fsdp_request_positions_and_refill(tiny_mqa, reuse):
    params, config = tiny_mqa
    ids = np.repeat(np.asarray([[0, 11], [21, 22], [0, 31], [41, 42]], np.int32), 2, axis=0)
    limits = np.asarray([1, 5, 2, 3, 6, 2, 4, 1], np.int32)
    sampler = SamplerConfig(2, 6, temperature=0.8)
    expected = ContinuousBatcher(config, sampler, slots=2).generate(params, ids, ids != 0, group_size=2, limits=limits)
    mesh = make_mesh()
    current = shard_gemma4_text_params(params, config, mesh)
    actual = ContinuousBatcher(
        config, sampler, slots=4, mesh=mesh, prefix_reuse=reuse, prefill_widths=(1,) if reuse else ()
    ).generate(current, ids, ids != 0, group_size=2, limits=limits)
    np.testing.assert_array_equal(actual.rollout.completion_ids, expected.rollout.completion_ids)
    np.testing.assert_allclose(actual.rollout.rollout_logps, expected.rollout.rollout_logps, atol=2e-5)


@pytest.mark.parametrize("allreduce", ["xla", "xla_rows"])
def test_tp_chunked_prefill_crosses_sliding_window_and_refills(tiny_mqa, allreduce):
    params, config = tiny_mqa
    ids = np.arange(11, 47, dtype=np.int32).reshape(4, 9)
    ids[0, :6], ids[1, :4] = 0, 0
    ids = np.concatenate((ids, ids))
    limits = np.asarray([1, 5, 2, 6, 4, 1, 6, 3], np.int32)
    sampler = SamplerConfig(9, 6, temperature=0.8)
    mesh = make_tp_mesh(1, 4)
    rows_mode = attention_rows(allreduce)
    current, _ = prepare_tp_params(params, mesh, dtype=jnp.float32, attention_rows=rows_mode)
    options = dict(
        mesh=mesh, param_specs=tp_param_specs(params, attention_rows=rows_mode), slots=4, allreduce=allreduce
    )
    reference = make_tp_continuous_batcher(config, sampler, **options).generate(current, ids, ids != 0, limits=limits)
    engine = make_tp_continuous_batcher(
        config, sampler, prefix_reuse=True, prefill_widths=(4,), prefill_chunk_size=2, **options
    )
    actual = engine.generate(current, ids, ids != 0, limits=limits)
    np.testing.assert_array_equal(actual.rollout.completion_ids, reference.rollout.completion_ids)
    np.testing.assert_allclose(actual.rollout.rollout_logps, reference.rollout.rollout_logps, atol=2e-5)
    np.testing.assert_allclose(actual.proposal_logps, reference.proposal_logps, atol=2e-5)
    assert engine.metrics.prefill_chunks > engine.metrics.prefill_calls


@pytest.mark.parametrize("allreduce", ["xla", "xla_rows"])
def test_tp_streaming_groups_keep_reserved_slots_and_stop_at_target(tiny_mqa, allreduce):
    params, config = tiny_mqa
    ids = np.repeat(np.arange(11, 39, dtype=np.int32).reshape(7, 4), 2, axis=0)
    limits = np.asarray([1, 3, 7, 2, 1, 2, 2, 3, 1, 2, 3, 4, 1, 1], np.int32)
    sampler = SamplerConfig(4, 7, temperature=0.8)
    mesh = make_tp_mesh(1, 4)
    rows_mode = attention_rows(allreduce)
    current, _ = prepare_tp_params(params, mesh, dtype=jnp.float32, attention_rows=rows_mode)
    options = dict(
        mesh=mesh, param_specs=tp_param_specs(params, attention_rows=rows_mode), slots=4, allreduce=allreduce
    )
    reference = make_tp_continuous_batcher(config, sampler, **options).generate(
        current, ids[:12], ids[:12] != 0, limits=limits[:12], group_size=2
    )
    completed = []

    def decide(trajectory):
        index = int(trajectory.request_ids[0, 1]) // 2
        completed.append(index)
        return index % 2 == 1

    engine = make_tp_continuous_batcher(
        config, sampler, prefix_reuse=True, prefill_chunk_size=2, prefill_fp32=True, **options
    )
    actual = engine.generate(
        current,
        ids,
        ids != 0,
        limits=limits,
        group_size=2,
        group_decider=decide,
        target_groups=3,
        max_outstanding_groups=2,
    )
    assert set(completed) == set(range(6)) and len(completed) == 6
    assert engine.metrics.accepted_groups == 3
    assert engine.metrics.admitted_groups == engine.metrics.completed_groups == 6
    np.testing.assert_array_equal(actual.rollout.completion_ids, reference.rollout.completion_ids)
    np.testing.assert_array_equal(actual.rollout.completion_mask, reference.rollout.completion_mask)
    np.testing.assert_allclose(actual.rollout.rollout_logps, reference.rollout.rollout_logps, atol=2e-5)
    np.testing.assert_allclose(actual.proposal_logps, reference.proposal_logps, atol=2e-5)
