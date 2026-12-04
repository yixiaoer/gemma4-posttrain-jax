"""Native continuous batching with fixed slots and one policy version per request pool."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax
from jax.sharding import Mesh

from gemma4_posttrain_jax.lora import Gemma4LoRAParams
from gemma4_posttrain_jax.model import Gemma4TextConfig, Gemma4TextParams, KVCache, init_kv_cache
from gemma4_posttrain_jax.sampler import RolloutBatch, SamplerConfig, _is_eos, decode_step, prefill
from gemma4_posttrain_jax.sharding import DATA_AXIS, shard_batch

RNG_PROTOCOL = "request-fold-in-v1"
EOS = 1
LENGTH = 2


class TrajectoryBatch(NamedTuple):
    """Return trajectories in input order, including probabilities, termination and policy/RNG identity."""

    rollout: RolloutBatch
    prompt_mask: Array
    request_ids: Array  # [N, 2] uint32; logical request identities, independent of physical slots
    group_ids: Array  # [N, 2] uint32
    candidate_indices: Array  # [N] int32
    policy_version: int
    proposal_logps: Array  # [N, T]; the greedy proposal is a point mass with log probability zero
    finish_reasons: Array  # [N]; EOS=1, length limit=2; EOS takes precedence when both apply
    rng_key: Array
    rng_protocol: str
    generation_limits: Array | None = None


@dataclass
class SchedulerMetrics:
    """Separate compilation and execution time; utilization includes empty slots."""

    compile_s: float = 0.0
    compile_artifact_s: float = 0.0
    compilations: int = 0
    prefill_s: float = 0.0
    decode_s: float = 0.0
    collect_s: float = 0.0
    total_s: float = 0.0
    prefill_calls: int = 0
    prefill_chunks: int = 0
    prefill_rows: int = 0
    prefill_tokens: int = 0
    prefix_cache_hits: int = 0
    prefix_cache_peak_bytes: int = 0
    admit_s: float = 0.0
    admit_calls: int = 0
    decode_calls: int = 0
    decode_steps: int = 0
    generated_tokens: int = 0
    slot_steps: int = 0
    refilled_requests: int = 0
    queue_wait_s: float = 0.0
    group_callback_s: float = 0.0
    admitted_groups: int = 0
    completed_groups: int = 0
    accepted_groups: int = 0
    surplus_accepted_groups: int = 0
    outstanding_groups_peak: int = 0
    queued_requests_peak: int = 0
    admission_limited_slot_steps: int = 0
    target_draining_slot_steps: int = 0

    @property
    def slot_utilization(self) -> float:
        return self.generated_tokens / self.slot_steps if self.slot_steps else 0.0


class SlotState(NamedTuple):
    cache: KVCache
    logits: Array
    prompt_lengths: Array
    request_keys: Array
    lengths: Array
    limits: Array
    active: Array
    completion_ids: Array
    completion_mask: Array
    raw_logps: Array
    proposal_logps: Array
    finish_reasons: Array


def request_keys(key: Array, identities: Array) -> Array:
    """Build request streams from two uint32 words; sampling also folds in token position."""

    return jax.vmap(lambda identity: jax.random.fold_in(jax.random.fold_in(key, identity[0]), identity[1]))(identities)


def _log_softmax(scores: Array) -> Array:
    shifted = scores - jnp.max(scores, axis=-1, keepdims=True)
    return shifted - lax.log(
        jnp.sum(lax.exp(shifted, accuracy=lax.AccuracyMode.HIGHEST), axis=-1, keepdims=True),
        accuracy=lax.AccuracyMode.HIGHEST,
    )


def sample_requests(logits: Array, keys: Array, positions: Array, config: SamplerConfig) -> tuple[Array, Array, Array]:
    """Sample by request and token position, returning raw and proposal log probabilities."""

    def one(logit: Array, key: Array, position: Array) -> tuple[Array, Array, Array]:
        scores = logit.astype(jnp.float32)
        raw = _log_softmax(scores)
        if config.temperature <= 0:
            token = jnp.argmax(scores).astype(jnp.int32)
            return token, raw[token], jnp.float32(0)
        proposal = scores / config.temperature
        indices = None
        if 0 < config.top_k < scores.shape[0]:
            proposal, indices = lax.top_k(proposal, config.top_k)
        elif config.top_p < 1:
            indices = jnp.argsort(proposal, descending=True, stable=True)
            proposal = proposal[indices]
        if config.top_p < 1:
            probabilities = lax.exp(_log_softmax(proposal), accuracy=lax.AccuracyMode.HIGHEST)
            previous_mass = jnp.concatenate((jnp.zeros((1,), jnp.float32), jnp.cumsum(probabilities)[:-1]))
            keep = (previous_mass < config.top_p) | (jnp.arange(proposal.shape[0]) == 0)
            proposal = jnp.where(keep, proposal, -jnp.inf)
        selected = jax.random.categorical(jax.random.fold_in(key, position), proposal).astype(jnp.int32)
        token = selected if indices is None else indices[selected]
        return token, raw[token], _log_softmax(proposal)[selected]

    return jax.vmap(one)(logits, keys, positions)


def _select_rows(replace: Array, new: Array, old: Array) -> Array:
    return jnp.where(replace.reshape((replace.shape[0],) + (1,) * (old.ndim - 1)), new, old)


class _Chunk(NamedTuple):
    state: SlotState
    steps: Array
    tokens: Array
    stopped: Array


class ContinuousBatcher:
    """Schedule a host queue on fixed device slots within one policy version.

    Refill completed slots at decode-quantum boundaries. Optional fixed prefill
    batches avoid data-dependent row shapes; otherwise prefill uses row buckets.
    Timing includes prefill and host scheduling. TP callbacks preserve request
    and prompt-group semantics.
    """

    def __init__(
        self,
        config: Gemma4TextConfig,
        sampler: SamplerConfig,
        *,
        slots: int,
        decode_quantum: int = 16,
        prefill_fn: Callable[..., tuple[Array, KVCache]] | None = None,
        decode_fn: Callable[..., tuple[Array, KVCache]] | None = None,
        place_state: Callable[[SlotState], SlotState] | None = None,
        compiler_options: dict[str, str] | None = None,
        mesh: Mesh | None = None,
        prefix_reuse: bool = False,
        prefill_widths: tuple[int, ...] = (),
        prefill_chunk_size: int = 0,
        prefill_fp32: bool = False,
        prefill_row_multiple: int | None = None,
        prefill_batch_rows: int | None = None,
        sort_prompts: bool = False,
        refill: bool = True,
        canonical_prefill_rows: bool = False,
        lowered_observer: Callable[[str, Any], None] | None = None,
        compiled_observer: Callable[[str, Any], None] | None = None,
    ) -> None:
        if slots <= 0 or decode_quantum <= 0:
            raise ValueError("slots and decode_quantum must be positive")
        if sampler.max_prompt_len <= 0 or sampler.max_new_tokens <= 0:
            raise ValueError("prompt and completion capacities must be positive")
        if not math.isfinite(sampler.temperature) or not math.isfinite(sampler.top_p) or not 0 < sampler.top_p <= 1:
            raise ValueError("temperature must be finite and top_p must lie in (0,1]")
        if sampler.top_k > config.vocab_size:
            raise ValueError("top_k exceeds the vocabulary")
        self.config, self.sampler = config, sampler
        self.slots, self.decode_quantum = slots, decode_quantum
        self.prefix_reuse, self.sort_prompts, self.refill = prefix_reuse, sort_prompts, refill
        self.canonical_prefill_rows = canonical_prefill_rows
        if canonical_prefill_rows and prefix_reuse:
            raise ValueError("canonical prefill rows currently require prefix_reuse=False")
        self.prefill_chunk_size = prefill_chunk_size
        if prefill_chunk_size < 0:
            raise ValueError("prefill_chunk_size must be nonnegative")
        self.prefill_widths = tuple(sorted(set(prefill_widths) | {sampler.max_prompt_len}))
        if any(w <= 0 or w > sampler.max_prompt_len for w in self.prefill_widths):
            raise ValueError("prefill widths must lie in [1,max_prompt_len]")
        if prefill_widths and not prefix_reuse:
            raise ValueError("prefill buckets require prefix_reuse")
        self.prefill_row_multiple = (
            (1 if mesh is None else mesh.shape[DATA_AXIS]) if prefill_row_multiple is None else prefill_row_multiple
        )
        if self.prefill_row_multiple <= 0 or slots % self.prefill_row_multiple:
            raise ValueError("slots must be divisible by the prefill row multiple")
        if prefill_batch_rows is not None and (
            isinstance(prefill_batch_rows, (bool, np.bool_))
            or not isinstance(prefill_batch_rows, (int, np.integer))
            or prefill_batch_rows <= 0
            or prefill_batch_rows > slots
            or prefill_batch_rows % self.prefill_row_multiple
        ):
            raise ValueError("fixed prefill rows must be a valid multiple within the slot capacity")
        if prefill_batch_rows is not None and not prefix_reuse:
            raise ValueError("fixed prefill batches require prefix_reuse")
        self.prefill_batch_rows = None if prefill_batch_rows is None else int(prefill_batch_rows)
        self.place_state = place_state or (lambda state: state if mesh is None else shard_batch(state, mesh))
        self.compiler_options = compiler_options
        self.lowered_observer = lowered_observer
        self.compiled_observer = compiled_observer
        self.metrics = SchedulerMetrics()
        self._executables: dict[Any, Any] = {}

        def native_prefill(current: Gemma4TextParams, ids: Array, mask: Array, *, lora=None) -> tuple[Array, KVCache]:
            out = prefill(
                current,
                config,
                ids,
                mask,
                max_new_tokens=sampler.max_new_tokens,
                cache_prompt_width=sampler.max_prompt_len,
                chunk_size=prefill_chunk_size,
                mesh=mesh,
                lora=lora,
            )
            assert out.kv_cache is not None
            return out.logits[:, -1].astype(jnp.float32), out.kv_cache

        def native_decode(
            current: Gemma4TextParams, ids: Array, positions: Array, mask: Array, cache: KVCache, *, lora=None
        ):
            out = decode_step(current, config, ids, positions, cache, attention_mask=mask, mesh=mesh, lora=lora)
            assert out.kv_cache is not None
            return out.logits[:, -1].astype(jnp.float32), out.kv_cache

        backend_prefill = native_prefill if prefill_fn is None else prefill_fn
        run_decode = native_decode if decode_fn is None else decode_fn

        def run_prefill(current, ids, mask, lora=None):
            storage_dtype = current.embed_tokens.dtype
            if prefill_fp32:
                current = jax.tree.map(lambda value: value.astype(jnp.float32), current)
                lora = jax.tree.map(lambda value: value.astype(jnp.float32), lora)
            logits, fresh = (
                backend_prefill(current, ids, mask) if lora is None else backend_prefill(current, ids, mask, lora=lora)
            )
            if prefill_fp32:
                fresh = fresh._replace(layers=jax.tree.map(lambda value: value.astype(storage_dtype), fresh.layers))
            return logits, fresh

        def admit(logits, fresh, row_map, prompt_lengths, state, replace, keys, limits):
            fresh = fresh._replace(length=jnp.broadcast_to(fresh.length, (logits.shape[0],)))
            fresh = jax.tree.map(lambda value: jnp.take(value, row_map, axis=0), fresh)
            logits = jnp.take(logits, row_map, axis=0)

            def select(new, old):
                return _select_rows(replace, new, old)

            return SlotState(
                jax.tree.map(select, fresh, state.cache),
                select(logits, state.logits),
                select(prompt_lengths, state.prompt_lengths),
                select(keys, state.request_keys),
                select(jnp.zeros_like(state.lengths), state.lengths),
                select(limits, state.limits),
                state.active | replace,
                select(jnp.full_like(state.completion_ids, config.pad_token_id), state.completion_ids),
                select(jnp.zeros_like(state.completion_mask), state.completion_mask),
                select(jnp.zeros_like(state.raw_logps), state.raw_logps),
                select(jnp.zeros_like(state.proposal_logps), state.proposal_logps),
                select(jnp.zeros_like(state.finish_reasons), state.finish_reasons),
            )

        def fill(current, ids, mask, state, replace, keys, limits, row_map, prompt_lengths, lora=None):
            logits, fresh = run_prefill(current, ids, mask, lora)
            return admit(logits, fresh, row_map, prompt_lengths, state, replace, keys, limits)

        def decode(current, state, lora=None):
            def cond(chunk):
                return (chunk.steps < decode_quantum) & jnp.any(chunk.state.active) & ~chunk.stopped

            def body(chunk):
                old = chunk.state
                tokens, raw, proposal = sample_requests(old.logits, old.request_keys, old.lengths, sampler)
                rows = jnp.arange(slots)
                columns = jnp.minimum(old.lengths, sampler.max_new_tokens - 1)

                def record(array, value):
                    return array.at[rows, columns].set(jnp.where(old.active, value, array[rows, columns]))

                lengths = old.lengths + old.active.astype(jnp.int32)
                eos = _is_eos(tokens, sampler.eos_ids)
                done = old.active & (eos | (lengths >= old.limits))
                active = old.active & ~done
                decode_args = (current, tokens, old.prompt_lengths + old.lengths, active, old.cache)
                logits, cache = run_decode(*decode_args) if lora is None else run_decode(*decode_args, lora=lora)
                # Empty slots do not advance; admission fully replaces their contents.
                cache = cache._replace(length=jnp.where(active, cache.length, old.cache.length))
                updated = SlotState(
                    cache,
                    logits,
                    old.prompt_lengths,
                    old.request_keys,
                    lengths,
                    old.limits,
                    active,
                    record(old.completion_ids, tokens),
                    record(old.completion_mask, True),
                    record(old.raw_logps, raw),
                    record(old.proposal_logps, proposal),
                    jnp.where(done, jnp.where(eos, EOS, LENGTH), old.finish_reasons),
                )
                # Keep decoding the remaining live rows until the quantum boundary. Returning
                # on the first finished row makes refill a one-request-at-a-time host loop.
                # Finished rows stay inactive and are collected/refilled together afterward.
                return _Chunk(updated, chunk.steps + 1, chunk.tokens + jnp.sum(old.active), jnp.bool_(False))

            return lax.while_loop(cond, body, _Chunk(state, jnp.int32(0), jnp.int32(0), jnp.bool_(False)))

        self._fill = jax.jit(fill)
        self._prefill = jax.jit(run_prefill)
        self._admit = jax.jit(admit)
        self._decode = jax.jit(decode)

    def _call(self, kind: str, function: Any, *args: Any) -> Any:
        # Dtypes and shardings are hashable; avoid formatting the parameter tree on every dispatch.
        signature = tuple((leaf.shape, leaf.dtype, leaf.sharding) for leaf in jax.tree.leaves(args))
        key = (kind, signature)
        if key not in self._executables:
            start = time.perf_counter()
            lowered = function.lower(*args)
            self.metrics.compile_s += time.perf_counter() - start
            label = f"{kind}-{len(self._executables)}"
            if self.lowered_observer is not None:
                start = time.perf_counter()
                self.lowered_observer(label, lowered)
                self.metrics.compile_artifact_s += time.perf_counter() - start
            start = time.perf_counter()
            try:
                self._executables[key] = lowered.compile(compiler_options=self.compiler_options)
            finally:
                self.metrics.compile_s += time.perf_counter() - start
            self.metrics.compilations += 1
            if self.compiled_observer is not None:
                start = time.perf_counter()
                self.compiled_observer(label, self._executables[key])
                self.metrics.compile_artifact_s += time.perf_counter() - start
        start = time.perf_counter()
        result = jax.block_until_ready(self._executables[key](*args))
        elapsed = time.perf_counter() - start
        if kind == "prefill":
            self.metrics.prefill_s += elapsed
            self.metrics.prefill_calls += 1
        elif kind == "admit":
            self.metrics.admit_s += elapsed
            self.metrics.admit_calls += 1
        else:
            self.metrics.decode_s += elapsed
            self.metrics.decode_calls += 1
        return result

    def generate(
        self,
        params: Gemma4TextParams,
        prompt_ids: Any,
        prompt_mask: Any,
        *,
        key: Array | None = None,
        identities: Any | None = None,
        group_size: int = 1,
        policy_version: int = 0,
        limits: Any | None = None,
        group_decider: Callable[[TrajectoryBatch], bool] | None = None,
        target_groups: int | None = None,
        max_outstanding_groups: int | None = None,
        prefetch_groups: int = 0,
        lora: Gemma4LoRAParams | None = None,
    ) -> TrajectoryBatch:
        """Generate complete prompt groups, optionally screening them as they finish.

        Admit candidates in input order and return the admitted prefix, including
        rejected groups. A collector must reject an incomplete training batch if
        the request budget is exhausted. Positive prefetch_groups reserves at most
        that many extra groups, subject to the concurrency limit. Once the target
        is reached, stop admission and drain every admitted group. The collector
        retains the first target_groups eligible groups in input order. Callbacks
        run at device completion boundaries, in input order within each boundary.
        LoRA adapters are dynamic executable inputs, already scaled by alpha/rank,
        and remain fixed throughout this call.
        """
        start = time.perf_counter()
        self.metrics = SchedulerMetrics()
        adapter_args = () if lora is None else (lora,)
        ids = np.asarray(prompt_ids)
        if ids.dtype.kind not in "iu" or np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("prompt tokens must be integers within the vocabulary")
        ids = ids.astype(np.int32)
        mask = np.asarray(prompt_mask, dtype=bool)
        if ids.ndim != 2 or ids.shape != mask.shape or ids.shape[1] != self.sampler.max_prompt_len:
            raise ValueError("prompt ids/mask must share [N,P] shape with the configured width")
        count, width = ids.shape
        if count == 0 or group_size <= 0 or count % group_size:
            raise ValueError("request pool must contain nonempty complete prompt groups")
        if (
            isinstance(prefetch_groups, (bool, np.bool_))
            or not isinstance(prefetch_groups, (int, np.integer))
            or prefetch_groups < 0
        ):
            raise ValueError("prefetch_groups must be a nonnegative integer")
        if group_decider is None:
            if target_groups is not None or max_outstanding_groups is not None or prefetch_groups:
                raise ValueError("group targets and concurrency limits require group_decider")
        else:
            if not callable(group_decider):
                raise ValueError("group_decider must be callable")
            if target_groups is None:
                raise ValueError("group_decider requires target_groups")
            for control in (target_groups, max_outstanding_groups):
                if control is not None and (
                    isinstance(control, (bool, np.bool_)) or not isinstance(control, (int, np.integer)) or control <= 0
                ):
                    raise ValueError("group targets and concurrency limits must be positive integers")
        if self.prefill_batch_rows is not None and (
            group_decider is not None
            or target_groups is not None
            or max_outstanding_groups is not None
            or prefetch_groups
        ):
            raise ValueError("fixed prefix prefill requires the complete request pool upfront")
        for values in (ids, mask):
            grouped = values.reshape(-1, group_size, width)
            if not np.all(grouped == grouped[:, :1]):
                raise ValueError("prompts and masks must match within each group")
        if np.any(mask.sum(axis=1) == 0) or np.any(mask[:, :-1] & ~mask[:, 1:]):
            raise ValueError("each prompt needs at least one valid token; only left padding is supported")
        if np.any(ids < 0) or np.any(ids >= self.config.vocab_size):
            raise ValueError("prompt token exceeds the vocabulary")
        if policy_version < 0:
            raise ValueError("policy_version must be nonnegative")
        identity = np.stack((np.zeros(count, np.uint32), np.arange(count, dtype=np.uint32)), axis=1)
        if identities is not None:
            value = np.asarray(identities)
            if (
                value.shape != (count, 2)
                or value.dtype.kind not in "iu"
                or np.any(value < 0)
                or np.any(value > 2**32 - 1)
            ):
                raise ValueError("request identities must be [N,2] integers representable as uint32")
            identity = value.astype(np.uint32)
        if len(np.unique(identity, axis=0)) != count:
            raise ValueError("request identities must not repeat within a pool")
        maximum = self.sampler.max_new_tokens
        budget = np.full(count, maximum, np.int32) if limits is None else np.asarray(limits)
        if budget.shape != (count,) or budget.dtype.kind not in "iu" or np.any(budget < 1) or np.any(budget > maximum):
            raise ValueError("per-request length limits must lie in [1,max_new_tokens]")
        budget = budget.astype(np.int32)
        root_key = jax.random.key_data(jax.random.PRNGKey(self.sampler.seed) if key is None else key)
        if root_key.shape != (2,):
            raise ValueError("request-fold-in-v1 requires a two-word Threefry key")
        # Preserve the Threefry protocol; fetch the small key table once and index admissions on the host.
        keys = np.asarray(jax.device_get(request_keys(root_key, jnp.asarray(identity))))
        slots = self.slots
        shape = (slots, maximum)
        state = self.place_state(
            SlotState(
                init_kv_cache(self.config, slots, width + maximum, params.embed_tokens.dtype, per_request=True),
                jnp.zeros((slots, self.config.vocab_size), jnp.float32),
                jnp.zeros(slots, jnp.int32),
                jnp.zeros((slots, 2), jnp.uint32),
                jnp.zeros(slots, jnp.int32),
                jnp.ones(slots, jnp.int32),
                jnp.zeros(slots, jnp.bool_),
                jnp.full(shape, self.config.pad_token_id, jnp.int32),
                jnp.zeros(shape, jnp.bool_),
                jnp.zeros(shape, jnp.float32),
                jnp.zeros(shape, jnp.float32),
                jnp.zeros(slots, jnp.int32),
            )
        )
        output_ids = np.full((count, maximum), self.config.pad_token_id, np.int32)
        output_mask = np.zeros((count, maximum), bool)
        raw = np.zeros((count, maximum), np.float32)
        proposal = np.zeros_like(raw)
        lengths = np.zeros(count, np.int32)
        reasons = np.zeros(count, np.int32)
        occupied = np.zeros(slots, bool)
        owners = np.full(slots, -1, np.int32)
        total_groups = count // group_size
        admitted = count
        if group_decider is not None:
            assert target_groups is not None
            admitted = (
                min(total_groups, target_groups + prefetch_groups, max_outstanding_groups or target_groups) * group_size
            )
        self.metrics.admitted_groups = admitted // group_size
        order = np.arange(count)
        if self.sort_prompts:
            # Adaptive admission sorts only the initial window; later candidates cannot jump the queue.
            order[:admitted] = np.argsort(mask[:admitted].sum(axis=1), kind="stable")
        group_remaining = np.full(total_groups, group_size, np.int32)
        groups = np.repeat(identity[::group_size], group_size, axis=0)
        candidate_indices = np.tile(np.arange(group_size, dtype=np.int32), total_groups)

        def trajectory(selection: slice) -> TrajectoryBatch:
            rollout = RolloutBatch(
                *(jnp.asarray(value[selection]) for value in (ids, output_ids, output_mask, raw, lengths))
            )
            return TrajectoryBatch(
                rollout,
                jnp.asarray(mask[selection]),
                jnp.asarray(identity[selection]),
                jnp.asarray(groups[selection]),
                jnp.asarray(candidate_indices[selection]),
                policy_version,
                jnp.asarray(proposal[selection]),
                jnp.asarray(reasons[selection]),
                root_key,
                RNG_PROTOCOL,
                jnp.asarray(budget[selection]),
            )

        # Reuse byte-identical prefixes only within this call and policy version.
        prefix_ids = np.empty(count, np.int32)
        prefix_lookup: dict[tuple[bytes, bytes], int] = {}
        for i in range(count):
            signature = (ids[i].tobytes(), mask[i].tobytes())
            prefix_ids[i] = prefix_lookup.setdefault(signature, len(prefix_lookup))
        remaining = np.bincount(prefix_ids)
        bank: dict[int, tuple[int, int]] = {}  # prefix -> (prefill batch, row within that batch)
        batches: dict[int, tuple[Array, KVCache]] = {}
        batch_counter = 0
        unclaimed_prefixes: set[int] = set()
        if self.prefill_batch_rows is not None:
            # This mode is for a fixed full request pool. Prefill each unique prompt once
            # in fixed-size batches before decode, so later refills only admit cached KV.
            representatives: dict[int, int] = {}
            for request, prefix_id in enumerate(prefix_ids):
                representatives.setdefault(int(prefix_id), request)
            by_width: dict[int, list[tuple[int, int]]] = {}
            for prefix_id, request in representatives.items():
                longest = int(mask[request].sum())
                bucket_width = next(w for w in self.prefill_widths if longest <= w)
                by_width.setdefault(bucket_width, []).append((prefix_id, request))
            for bucket_width, entries in sorted(by_width.items()):
                rows = self.prefill_batch_rows
                for offset in range(0, len(entries), rows):
                    chunk = entries[offset : offset + rows]
                    actual_rows = len(chunk)
                    prefill_ids = np.full((rows, bucket_width), self.config.pad_token_id, np.int32)
                    prefill_mask = np.zeros((rows, bucket_width), bool)
                    selected = [request for _, request in chunk]
                    prefill_ids[:actual_rows] = ids[selected, -bucket_width:]
                    prefill_mask[:actual_rows] = mask[selected, -bucket_width:]
                    batches[batch_counter] = self._call(
                        "prefill",
                        self._prefill,
                        params,
                        jnp.asarray(prefill_ids),
                        jnp.asarray(prefill_mask),
                        *adapter_args,
                    )
                    self.metrics.prefill_rows += rows
                    self.metrics.prefill_tokens += rows * bucket_width
                    self.metrics.prefill_chunks += math.ceil(bucket_width / (self.prefill_chunk_size or bucket_width))
                    bank.update({prefix_id: (batch_counter, row) for row, (prefix_id, _) in enumerate(chunk)})
                    unclaimed_prefixes.update(prefix_id for prefix_id, _ in chunk)
                    batch_counter += 1
                    self.metrics.prefix_cache_peak_bytes = max(
                        self.metrics.prefix_cache_peak_bytes,
                        sum(value.nbytes for batch in batches.values() for value in jax.tree.leaves(batch)),
                    )
        pending = finished = 0
        while finished < admitted:
            self.metrics.outstanding_groups_peak = max(
                self.metrics.outstanding_groups_peak, self.metrics.admitted_groups - self.metrics.completed_groups
            )
            self.metrics.queued_requests_peak = max(self.metrics.queued_requests_peak, admitted - pending)
            free = np.flatnonzero(~occupied)[: admitted - pending]
            if not self.refill and np.any(occupied):
                free = free[:0]
            if len(free):
                incoming = order[pending : pending + len(free)]
                new_ids = np.full((slots, width), self.config.pad_token_id, np.int32)
                new_mask = np.zeros((slots, width), bool)
                new_keys = np.zeros((slots, 2), np.uint32)
                new_keys[free] = keys[incoming]
                new_limits = np.ones(slots, np.int32)
                new_ids[free], new_mask[free], new_limits[free] = ids[incoming], mask[incoming], budget[incoming]
                replace = np.zeros(slots, bool)
                replace[free] = True
                self.metrics.queue_wait_s += (time.perf_counter() - start) * len(free)
                if self.prefix_reuse:
                    missing: dict[int, int] = {}
                    for request in incoming:
                        prefix_id = int(prefix_ids[request])
                        if prefix_id not in bank:
                            missing.setdefault(prefix_id, int(request))
                    if missing:
                        actual_rows = len(missing)
                        multiple = self.prefill_row_multiple
                        rows = min(slots, multiple * 2 ** math.ceil(math.log2(math.ceil(actual_rows / multiple))))
                        selected = list(missing.values())
                        longest = int(mask[selected].sum(axis=1).max())
                        bucket_width = next(w for w in self.prefill_widths if longest <= w)
                        short_ids = np.full((rows, bucket_width), self.config.pad_token_id, np.int32)
                        short_mask = np.zeros((rows, bucket_width), bool)
                        short_ids[:actual_rows] = ids[selected, -bucket_width:]
                        short_mask[:actual_rows] = mask[selected, -bucket_width:]
                        batches[batch_counter] = self._call(
                            "prefill",
                            self._prefill,
                            params,
                            jnp.asarray(short_ids),
                            jnp.asarray(short_mask),
                            *adapter_args,
                        )
                        self.metrics.prefill_rows += rows
                        self.metrics.prefill_tokens += rows * bucket_width
                        self.metrics.prefill_chunks += math.ceil(
                            bucket_width / (self.prefill_chunk_size or bucket_width)
                        )
                        bank.update({prefix_id: (batch_counter, i) for i, prefix_id in enumerate(missing)})
                        unclaimed_prefixes.update(missing)
                        batch_counter += 1
                        self.metrics.prefix_cache_peak_bytes = max(
                            self.metrics.prefix_cache_peak_bytes,
                            sum(value.nbytes for batch in batches.values() for value in jax.tree.leaves(batch)),
                        )
                    sources = dict.fromkeys(bank[int(prefix_ids[request])][0] for request in incoming)
                    for source in sources:
                        row_map = np.zeros(slots, np.int32)
                        source_replace = np.zeros(slots, bool)
                        for slot, request in zip(free, incoming, strict=True):
                            batch, source_row = bank[int(prefix_ids[request])]
                            if batch == source:
                                row_map[slot], source_replace[slot] = source_row, True
                        logits, fresh = batches[source]
                        state = self._call(
                            "admit",
                            self._admit,
                            logits,
                            fresh,
                            jnp.asarray(row_map),
                            jnp.asarray(new_mask.sum(axis=1, dtype=np.int32)),
                            state,
                            jnp.asarray(source_replace),
                            jnp.asarray(new_keys),
                            jnp.asarray(new_limits),
                        )
                    for request in incoming:
                        prefix_id = int(prefix_ids[request])
                        remaining[prefix_id] -= 1
                        if not remaining[prefix_id]:
                            del bank[prefix_id]
                    live_batches = {batch for batch, _ in bank.values()}
                    batches = {batch: value for batch, value in batches.items() if batch in live_batches}
                    # Release local references to the last consumed prefix.
                    del logits, fresh
                    for request in incoming:
                        prefix_id = int(prefix_ids[request])
                        if prefix_id in unclaimed_prefixes:
                            unclaimed_prefixes.remove(prefix_id)
                        else:
                            self.metrics.prefix_cache_hits += 1
                else:
                    if self.canonical_prefill_rows:
                        # Prefill results can vary with a TPU batch row. Anchor each request to
                        # its input-pool row modulo slot capacity, then scatter the cache to the
                        # scheduler's physical slot. If a sorted window collides, split it into
                        # multiple fixed-shape calls rather than changing a request's source row.
                        pending_rows = list(zip(free.tolist(), incoming.tolist(), strict=True))
                        while pending_rows:
                            prefill_ids = np.full((slots, width), self.config.pad_token_id, np.int32)
                            prefill_mask = np.zeros((slots, width), bool)
                            row_map = np.zeros(slots, np.int32)
                            chunk_replace = np.zeros(slots, bool)
                            chunk_keys = np.zeros((slots, 2), np.uint32)
                            chunk_limits = np.ones(slots, np.int32)
                            chunk_prompt_lengths = np.zeros(slots, np.int32)
                            seen_source_rows: set[int] = set()
                            deferred_rows: list[tuple[int, int]] = []
                            for slot, request in pending_rows:
                                source_row = int(request % slots)
                                if source_row in seen_source_rows:
                                    deferred_rows.append((slot, request))
                                    continue
                                seen_source_rows.add(source_row)
                                prefill_ids[source_row] = ids[request]
                                prefill_mask[source_row] = mask[request]
                                row_map[slot] = source_row
                                chunk_replace[slot] = True
                                chunk_keys[slot] = keys[request]
                                chunk_limits[slot] = budget[request]
                                chunk_prompt_lengths[slot] = int(mask[request].sum())
                            if not seen_source_rows:
                                raise RuntimeError("canonical prefill mapping made no progress")
                            state = self._call(
                                "prefill",
                                self._fill,
                                params,
                                jnp.asarray(prefill_ids),
                                jnp.asarray(prefill_mask),
                                state,
                                jnp.asarray(chunk_replace),
                                jnp.asarray(chunk_keys),
                                jnp.asarray(chunk_limits),
                                jnp.asarray(row_map),
                                jnp.asarray(chunk_prompt_lengths),
                                *adapter_args,
                            )
                            self.metrics.prefill_rows += slots
                            self.metrics.prefill_tokens += slots * width
                            self.metrics.prefill_chunks += math.ceil(width / (self.prefill_chunk_size or width))
                            pending_rows = deferred_rows
                    else:
                        actual_rows = len(incoming)
                        multiple = self.prefill_row_multiple
                        rows = min(slots, multiple * 2 ** math.ceil(math.log2(math.ceil(actual_rows / multiple))))
                        prefill_ids = np.full((rows, width), self.config.pad_token_id, np.int32)
                        prefill_mask = np.zeros((rows, width), bool)
                        prefill_ids[:actual_rows] = ids[incoming]
                        prefill_mask[:actual_rows] = mask[incoming]
                        row_map = np.zeros(slots, np.int32)
                        row_map[free] = np.arange(actual_rows, dtype=np.int32)
                        prompt_lengths = np.zeros(slots, np.int32)
                        prompt_lengths[free] = new_mask[free].sum(axis=1, dtype=np.int32)
                        state = self._call(
                            "prefill",
                            self._fill,
                            params,
                            jnp.asarray(prefill_ids),
                            jnp.asarray(prefill_mask),
                            state,
                            jnp.asarray(replace),
                            jnp.asarray(new_keys),
                            jnp.asarray(new_limits),
                            jnp.asarray(row_map),
                            jnp.asarray(prompt_lengths),
                            *adapter_args,
                        )
                        self.metrics.prefill_rows += rows
                        self.metrics.prefill_tokens += rows * width
                        self.metrics.prefill_chunks += math.ceil(width / (self.prefill_chunk_size or width))
                owners[free], occupied[free] = incoming, True
                if pending:
                    self.metrics.refilled_requests += len(free)
                pending += len(free)
            # Reclaim completed rows together at a quantum boundary, then admit waiting requests.
            empty_slots = slots - int(occupied.sum())
            chunk = self._call("decode", self._decode, params, state, *adapter_args)
            state = chunk.state
            collect_start = time.perf_counter()
            steps, tokens, finish_reasons = jax.device_get((chunk.steps, chunk.tokens, state.finish_reasons))
            self.metrics.decode_steps += int(steps)
            self.metrics.generated_tokens += int(tokens)
            self.metrics.slot_steps += slots * int(steps)
            if self.refill and group_decider is not None and pending == admitted:
                assert target_groups is not None
                if self.metrics.accepted_groups >= target_groups:
                    self.metrics.target_draining_slot_steps += empty_slots * int(steps)
                elif admitted < count:
                    self.metrics.admission_limited_slot_steps += empty_slots * int(steps)
            done = np.flatnonzero(occupied & (finish_reasons != 0))
            if len(done):
                values = jax.device_get(
                    (state.completion_ids, state.completion_mask, state.raw_logps, state.proposal_logps, state.lengths)
                )
                destinations = owners[done]
                for target, value in zip((output_ids, output_mask, raw, proposal, lengths), values, strict=True):
                    target[destinations] = value[done]
                reasons[destinations] = finish_reasons[done]
                occupied[done] = False
                finished += len(done)
            self.metrics.collect_s += time.perf_counter() - collect_start
            if len(done):
                changed_groups = destinations // group_size
                np.add.at(group_remaining, changed_groups, -1)
                complete = np.unique(changed_groups[group_remaining[changed_groups] == 0])
                self.metrics.completed_groups += len(complete)
                if group_decider is not None:
                    assert target_groups is not None
                    for group in complete:
                        callback_start = time.perf_counter()
                        try:
                            accepted = group_decider(trajectory(slice(group * group_size, (group + 1) * group_size)))
                            if not isinstance(accepted, (bool, np.bool_)):
                                raise TypeError("group_decider must return bool")
                            self.metrics.accepted_groups += int(accepted)
                        finally:
                            self.metrics.group_callback_s += time.perf_counter() - callback_start
                    outstanding = self.metrics.admitted_groups - self.metrics.completed_groups
                    missing_groups = max(0, target_groups - self.metrics.accepted_groups)
                    desired = min(
                        max_outstanding_groups or target_groups,
                        missing_groups + prefetch_groups if missing_groups else 0,
                    )
                    extra = min(max(0, desired - outstanding), total_groups - self.metrics.admitted_groups)
                    self.metrics.admitted_groups += extra
                    admitted += extra * group_size
        if target_groups is not None:
            self.metrics.surplus_accepted_groups = max(0, self.metrics.accepted_groups - target_groups)
        self.metrics.total_s = time.perf_counter() - start
        return trajectory(slice(0, admitted))
