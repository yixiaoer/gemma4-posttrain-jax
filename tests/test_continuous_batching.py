"""Tiny-model controls for refill, request RNG, termination and probability semantics."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gemma4_posttrain_jax.continuous_batching import (
    EOS,
    LENGTH,
    RNG_PROTOCOL,
    ContinuousBatcher,
    request_keys,
    sample_requests,
)
from gemma4_posttrain_jax.sampler import SamplerConfig, generate, prefill


def test_refill_matches_independent_greedy_requests(grad_tiny):
    _, params, config = grad_tiny
    ids = np.asarray([[0, 0, 11], [21, 22, 23], [0, 31, 32], [41, 42, 43]], np.int32)
    limits = np.asarray([1, 7, 2, 4], np.int32)
    sampler = SamplerConfig(3, 7, temperature=0)
    engine = ContinuousBatcher(config, sampler, slots=2, decode_quantum=3)
    trajectory = engine.generate(params, ids, ids != 0, limits=limits, policy_version=13)
    for row, limit in enumerate(limits):
        expected = generate(
            params,
            config,
            jnp.asarray(ids[row : row + 1]),
            jnp.asarray(ids[row : row + 1] != 0),
            sampler_config=sampler._replace(max_new_tokens=int(limit)),
        )
        np.testing.assert_array_equal(trajectory.rollout.completion_ids[row, :limit], expected.completion_ids[0])
        np.testing.assert_allclose(trajectory.rollout.rollout_logps[row, :limit], expected.rollout_logps[0], atol=2e-5)
    np.testing.assert_array_equal(trajectory.rollout.lengths, limits)
    np.testing.assert_array_equal(trajectory.generation_limits, limits)
    np.testing.assert_array_equal(trajectory.finish_reasons, [LENGTH] * 4)
    np.testing.assert_array_equal(trajectory.proposal_logps, 0)
    assert trajectory.policy_version == 13 and trajectory.rng_protocol == RNG_PROTOCOL
    assert engine.metrics.refilled_requests == 2
    assert engine.metrics.generated_tokens == int(limits.sum())
    assert engine.metrics.decode_steps < 7 + 4  # With the same two slots, two static waves require 11 decode steps.
    assert engine.metrics.slot_utilization <= 1
    # Prefill, admission and decode are separate executables.
    assert engine.metrics.compilations == 3
    again = engine.generate(params, ids, ids != 0, limits=limits, policy_version=13)
    assert engine.metrics.compilations == 0
    np.testing.assert_array_equal(again.rollout.completion_ids, trajectory.rollout.completion_ids)


def test_request_rng_is_independent_of_slots_chunking_and_submission_order(grad_tiny):
    _, params, config = grad_tiny
    ids = np.asarray([[0, 11], [21, 22], [0, 31], [41, 42]], np.int32)
    identity = np.asarray([[7, 101], [7, 102], [8, 101], [8, 102]], np.uint32)
    limits = np.asarray([1, 5, 2, 4], np.int32)
    sampler = SamplerConfig(2, 5, temperature=0.8, top_k=13, top_p=0.9)
    key = jax.random.key(173)
    first = ContinuousBatcher(config, sampler, slots=1, decode_quantum=1).generate(
        params, ids, ids != 0, key=key, identities=identity, limits=limits
    )
    order = np.asarray([3, 1, 0, 2])
    engine = ContinuousBatcher(config, sampler, slots=3, decode_quantum=4)
    second = engine.generate(
        params, ids[order], ids[order] != 0, key=key, identities=identity[order], limits=limits[order]
    )
    undo = np.argsort(order)
    np.testing.assert_array_equal(first.rollout.completion_ids, second.rollout.completion_ids[undo])
    np.testing.assert_array_equal(first.rollout.completion_mask, second.rollout.completion_mask[undo])
    np.testing.assert_allclose(first.rollout.rollout_logps, second.rollout.rollout_logps[undo], atol=2e-5)
    np.testing.assert_allclose(first.proposal_logps, second.proposal_logps[undo], atol=2e-5)
    again = engine.generate(
        params, ids[order], ids[order] != 0, key=key, identities=identity[order], limits=limits[order]
    )
    np.testing.assert_array_equal(second.rollout.completion_ids, again.rollout.completion_ids)
    assert engine.metrics.compilations == 0


def test_eos_at_limit_has_eos_reason_and_complete_groups(grad_tiny):
    _, params, config = grad_tiny
    ids = jnp.asarray([[11, 12]], jnp.int32)
    initial = prefill(params, config, ids, jnp.ones_like(ids, jnp.bool_), max_new_tokens=3)
    eos = int(jnp.argmax(initial.logits[0, -1]))
    engine = ContinuousBatcher(config, SamplerConfig(2, 3, temperature=0, eos_ids=(eos,)), slots=3)
    repeated = np.repeat(np.asarray(ids), 4, axis=0)
    result = engine.generate(params, repeated, repeated != 0, group_size=2, limits=np.ones(4, np.int32))
    np.testing.assert_array_equal(result.finish_reasons, [EOS] * 4)
    np.testing.assert_array_equal(result.rollout.lengths, [1] * 4)
    np.testing.assert_array_equal(result.rollout.completion_ids[:, 0], [eos] * 4)
    np.testing.assert_array_equal(result.rollout.completion_mask[:, 1:], False)
    np.testing.assert_array_equal(result.rollout.rollout_logps[:, 1:], 0)
    np.testing.assert_array_equal(result.candidate_indices, [0, 1, 0, 1])
    np.testing.assert_array_equal(result.group_ids, [[0, 0], [0, 0], [0, 2], [0, 2]])


@pytest.mark.parametrize("temperature,top_k,top_p", [(0.0, 0, 1.0), (0.7, 0, 1.0), (0.8, 3, 0.8), (1.0, 0, 0.9)])
def test_raw_and_proposal_match_float64_distribution(temperature, top_k, top_p):
    logits = np.asarray([-3.0, -0.1, 0.7, 1.9, 2.2], np.float64)
    config = SamplerConfig(1, 1, temperature=temperature, top_k=top_k, top_p=top_p)
    keys = request_keys(jax.random.PRNGKey(4), jnp.asarray([[7, 9]], jnp.uint32))
    token, raw, proposal = sample_requests(
        jnp.asarray(logits[None], jnp.float32), keys, jnp.zeros(1, jnp.int32), config
    )
    chosen = int(token[0])
    expected_raw = logits[chosen] - np.log(np.exp(logits).sum())
    np.testing.assert_allclose(raw[0], expected_raw, atol=1e-6)
    if temperature <= 0:
        assert chosen == int(np.argmax(logits)) and float(proposal[0]) == 0
        return
    scores = logits / temperature
    indices = np.argsort(-scores, kind="stable") if top_k or top_p < 1 else np.arange(len(scores))
    if top_k:
        indices = indices[:top_k]
    probability = np.exp(scores[indices] - scores[indices].max())
    probability /= probability.sum()
    if top_p < 1:
        indices = indices[np.concatenate(([0.0], np.cumsum(probability)[:-1])) < top_p]
    assert chosen in indices
    expected_proposal = scores[chosen] - np.log(np.exp(scores[indices]).sum())
    np.testing.assert_allclose(proposal[0], expected_proposal, atol=1e-6)


def test_duplicate_identity_and_partial_groups_rejected(grad_tiny):
    _, params, config = grad_tiny
    engine = ContinuousBatcher(config, SamplerConfig(1, 2), slots=2)
    ids = np.asarray([[11], [12]], np.int32)
    with pytest.raises(ValueError, match="must not repeat"):
        engine.generate(params, ids, ids != 0, identities=np.zeros((2, 2), np.uint32))
    with pytest.raises(ValueError, match="complete prompt groups"):
        engine.generate(params, ids, ids != 0, group_size=3)


@pytest.mark.parametrize("refill,sort_prompts", [(True, False), (True, True), (False, True)])
def test_prefix_reuse_buckets_keep_positions_and_request_streams(grad_tiny, refill, sort_prompts):
    _, params, config = grad_tiny
    ids = np.repeat(np.asarray([[0, 0, 0, 11], [21, 22, 23, 24], [0, 0, 31, 32]], np.int32), 3, axis=0)
    limits = np.asarray([1, 7, 2, 3, 4, 1, 6, 2, 5], np.int32)
    sampler = SamplerConfig(4, 7, temperature=0.8, top_k=13, top_p=0.9)
    reference = ContinuousBatcher(config, sampler, slots=2).generate(params, ids, ids != 0, limits=limits, group_size=3)
    engine = ContinuousBatcher(
        config, sampler, slots=2, prefix_reuse=True, prefill_widths=(1, 2), sort_prompts=sort_prompts, refill=refill
    )
    actual = engine.generate(params, ids, ids != 0, limits=limits, group_size=3)
    np.testing.assert_array_equal(actual.rollout.completion_ids, reference.rollout.completion_ids)
    np.testing.assert_array_equal(actual.rollout.completion_mask, reference.rollout.completion_mask)
    np.testing.assert_allclose(actual.rollout.rollout_logps, reference.rollout.rollout_logps, atol=2e-5)
    np.testing.assert_allclose(actual.proposal_logps, reference.proposal_logps, atol=2e-5)
    np.testing.assert_array_equal(actual.request_ids, reference.request_ids)
    np.testing.assert_array_equal(actual.finish_reasons, reference.finish_reasons)
    assert engine.metrics.prefix_cache_hits == 6
    assert engine.metrics.prefill_rows == 3
    assert engine.metrics.prefill_tokens == 7
    assert engine.metrics.prefix_cache_peak_bytes > 0
    # A new policy must prefill again; it cannot reuse the previous call's KV or logits.
    changed = params._replace(embed_tokens=params.embed_tokens * 1.03)
    again = engine.generate(changed, ids, ids != 0, limits=limits, group_size=3, policy_version=1)
    expected = ContinuousBatcher(config, sampler, slots=2).generate(
        changed, ids, ids != 0, limits=limits, group_size=3, policy_version=1
    )
    np.testing.assert_array_equal(again.rollout.completion_ids, expected.rollout.completion_ids)
    np.testing.assert_allclose(again.rollout.rollout_logps, expected.rollout.rollout_logps, atol=2e-5)
    assert engine.metrics.prefix_cache_hits == 6 and engine.metrics.prefill_calls == 3


def test_prompt_tokens_reject_silent_integer_wrap(grad_tiny):
    _, params, config = grad_tiny
    engine = ContinuousBatcher(config, SamplerConfig(1, 2), slots=1)
    for ids in (np.asarray([[2**32 + 11]], np.uint64), np.asarray([[11.5]])):
        with pytest.raises(ValueError, match="integers"):
            engine.generate(params, ids, np.ones((1, 1), bool))
