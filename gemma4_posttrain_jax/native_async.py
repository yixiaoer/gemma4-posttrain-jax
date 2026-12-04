"""One-pending native GRPO pipeline with explicit completed checkpoint boundaries.

The rollout callback uses only the supplied policy snapshot, key and data cursor,
and returns every device result. The learner callback performs exactly one real
update, returning its complete state and metrics. It must use the two learner
devices; rollout uses the separate two-device policy owned by NativeLoRAPolicyOwner.
Callbacks must not launch untracked work or retain/donate rollout parameters.
This module schedules those callbacks; it does not certify their numerical or
device-layout correctness, E2B capacity, or TPU kernel overlap.
"""

from __future__ import annotations

import contextlib
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event, Lock
from typing import Any, NamedTuple

import jax
import numpy as np

from .checkpoint import load_train_state, read_checkpoint_metadata, save_train_state
from .native_lora_policy_owner import NativeLoRAPolicyOwner


class PendingRollout(NamedTuple):
    payload: Any
    behavior_version: Any
    data_cursor: Any
    key_data: Any


class AsyncCheckpoint(NamedTuple):
    learner: Any
    pending: PendingRollout
    rng_key_data: Any
    next_cursor: Any


def _integer(value: Any, name: str) -> int:
    array = np.asarray(jax.device_get(value))
    if array.shape != () or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an integer scalar")
    result = int(array)
    if not 0 <= result < np.iinfo(np.int32).max:
        raise ValueError(f"{name} is outside the supported nonnegative int32 range")
    return result


def _key(root: Any, cursor: int) -> np.ndarray:
    raw = np.asarray(jax.device_get(root))
    if raw.shape != (2,) or raw.dtype != np.uint32:
        raise ValueError("root RNG must be uint32[2] threefry key data")
    typed = jax.random.wrap_key_data(raw, impl="threefry2x32")
    return np.asarray(jax.random.key_data(jax.random.fold_in(typed, cursor))).copy()


def validate_checkpoint(state: AsyncCheckpoint) -> int:
    leaves = jax.tree.leaves(state.pending.payload)
    if not leaves or any(not hasattr(value, "shape") or not hasattr(value, "dtype") for value in leaves):
        raise ValueError("pending rollout must retain its complete nonempty array payload")
    step = _integer(state.learner.step, "learner step")
    behavior = _integer(state.pending.behavior_version, "behavior version")
    cursor = _integer(state.pending.data_cursor, "pending cursor")
    if behavior != max(0, step - 1) or cursor != step or _integer(state.next_cursor, "next cursor") != step + 1:
        raise ValueError("checkpoint is not the completed one-step-lag boundary")
    key = np.asarray(jax.device_get(state.pending.key_data))
    if key.dtype != np.uint32 or not np.array_equal(key, _key(state.rng_key_data, cursor)):
        raise ValueError("pending RNG does not match the saved root key and cursor")
    return step


class NativeAsyncGRPO:
    """Overlap one future rollout with one learner update, never two of either.

    Use a dedicated owner. Do not retain learner state across step(): the real
    learner callback may donate it. Only save() creates a durable resume point.

    Alternatively, pass update=None and owned_update(owner, pending). This
    callback must consume the mutable {"state": learner} owner before returning
    (learner, metrics), and release its own array aliases on failure. The
    scheduler drops its old learner references before calling it. Callers must
    also release external state aliases; ownership does not certify capacity.
    """

    def __init__(
        self,
        owner: NativeLoRAPolicyOwner,
        rollout: Callable,
        update: Callable | None,
        sampler_config: Any,
        *,
        owned_update: Callable | None = None,
    ) -> None:
        if (update is None) == (owned_update is None) or not callable(update if owned_update is None else owned_update):
            raise ValueError("provide exactly one callable: update or owned_update")
        if (sampler_config.temperature, sampler_config.top_k, sampler_config.top_p) != (1.0, 0, 1.0):
            raise ValueError("native async currently requires temperature=1 and the full vocabulary")
        if owner.version is not None or owner.failed:
            raise ValueError("a fresh dedicated policy owner is required")
        self.owner, self.rollout, self.update = owner, rollout, update
        self.owned_update = owned_update
        self.contract = json.loads(
            json.dumps(
                {
                    "protocol": "native-one-pending-grpo-v1",
                    "updates_per_rollout": 1,
                    "max_staleness": 1,
                    "sampler": sampler_config._asdict(),
                    "rng": "threefry2x32-fold-in-cursor",
                }
            )
        )
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-rollout")
        self._lock = Lock()
        self._state: AsyncCheckpoint | None = None
        self._failed = False
        self._closed = False

    @property
    def state(self) -> AsyncCheckpoint:
        self._enter()
        try:
            return self._current()
        finally:
            self._lock.release()

    def _current(self) -> AsyncCheckpoint:
        if self._state is None or self._failed or self._closed:
            raise RuntimeError("no usable completed async checkpoint boundary")
        return self._state

    def _enter(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("async pipeline is busy; no overlapping step/save/restore is permitted")
        if self._failed or self._closed:
            self._lock.release()
            raise RuntimeError("async pipeline failed or is closed")

    def _produce(self, version: int, cursor: int, key: np.ndarray, started: Event | None = None):
        timing = {}

        def consume(params):
            timing["rollout_start"] = time.perf_counter()
            if started is not None:
                started.set()
            return self.rollout(params, key, cursor)

        try:
            payload = self.owner.consume(version, consume)
            timing["rollout_ready"] = time.perf_counter()
        finally:
            if started is not None:
                started.set()  # Also release the waiting scheduler if consume failed before entry.
        return PendingRollout(payload, np.int32(version), np.int32(cursor), key), timing

    def start(self, learner: Any, *, rng_key_data: Any) -> None:
        self._enter()
        try:
            if self._state is not None or _integer(learner.step, "initial step") != 0:
                raise ValueError("start requires an unused pipeline and step zero; use restore for saved state")
            raw_key = np.asarray(jax.device_get(rng_key_data)).copy()
            key = _key(raw_key, 0)
            try:
                self.owner.publish(learner.params_f32, version=0)
                pending, _ = self._produce(0, 0, key)
                self._state = AsyncCheckpoint(learner, pending, raw_key, np.int32(1))
            except BaseException:
                self._failed = True
                raise
        finally:
            self._lock.release()

    def step(self) -> tuple[Any, dict[str, Any]]:
        self._enter()
        future = None
        owned = None
        try:
            current = self._current()
            step = validate_checkpoint(current)
            cursor = _integer(current.next_cursor, "next cursor")
            key = _key(current.rng_key_data, cursor)
            if self.owner.version != step:
                self.owner.publish(current.learner.params_f32, version=step)
            # Publication is complete before either callback can donate/read.
            started = Event()
            future = self._pool.submit(self._produce, step, cursor, key, started)
            started.wait()
            if future.done() and future.exception() is not None:
                future.result()
            update_start = time.perf_counter()
            root_key = current.rng_key_data
            consumed_pending = current.pending
            behavior_step = int(consumed_pending.behavior_version)
            consumed_cursor = int(consumed_pending.data_cursor)
            if self.owned_update is None:
                learner, metrics = self.update(current.learner, current.pending)
            else:
                owned = {"state": current.learner}
                self._state = None
                del current
                learner, metrics = self.owned_update(owned, consumed_pending)
                if owned:
                    raise ValueError("owned_update must consume its state owner before returning")
            jax.block_until_ready((learner, metrics))
            consumed_pending = None
            update_ready = time.perf_counter()
            pending, timing = future.result()
            next_state = AsyncCheckpoint(learner, pending, root_key, np.int32(cursor + 1))
            if _integer(learner.step, "updated step") != step + 1:
                raise ValueError("learner must advance exactly once per pending rollout")
            validate_checkpoint(next_state)
            self._state = next_state
            timing.update(update_start=update_start, update_ready=update_ready)
            return metrics, {
                "target_old_policy_step": step,
                "behavior_policy_step": behavior_step,
                "consumed_cursor": consumed_cursor,
                "pending_cursor": cursor,
                "pending_behavior_version": step,
                "max_pending": 1,
                **timing,
                "completed_interval_overlap_s": max(
                    0.0, min(update_ready, timing["rollout_ready"]) - max(update_start, timing["rollout_start"])
                ),
                "timing_scope": "Host dispatch-to-ready brackets, possibly including compilation; not kernel overlap",
            }
        except BaseException:
            self._failed = True
            if self.owned_update is not None:
                self._state = None
                current = consumed_pending = learner = metrics = next_state = None
                if owned is not None:
                    owned.clear()
            if future is not None:
                with contextlib.suppress(BaseException):
                    future.result()
            raise
        finally:
            self._lock.release()

    def save(self, path: str | Path, *, metadata: dict[str, Any]) -> Path:
        self._enter()
        try:
            state = self._current()
            validate_checkpoint(state)
            jax.block_until_ready(state)
            return save_train_state(state, path, metadata={"native_async": self.contract, "run": metadata})
        finally:
            self._lock.release()

    def restore(self, path: str | Path, template: AsyncCheckpoint, shardings: Any, *, metadata: dict[str, Any]) -> None:
        self._enter()
        try:
            if self._state is not None or self.owner.version is not None:
                raise ValueError("restore requires a fresh pipeline and owner")
            expected = json.loads(json.dumps({"native_async": self.contract, "run": metadata}))
            if read_checkpoint_metadata(path)["metadata"] != expected:
                raise ValueError("async checkpoint contract or run metadata differs")
            state = load_train_state(path, template, shardings=shardings)
            jax.block_until_ready(state)
            validate_checkpoint(state)
            # Match start(): the root RNG is an owned host copy, including in saved metadata.
            state = state._replace(rng_key_data=np.asarray(jax.device_get(state.rng_key_data)).copy())
            self._state = state
        finally:
            self._lock.release()

    def close(self) -> None:
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("cannot close while the async pipeline is busy")
        try:
            self._pool.shutdown(wait=True)
            if not self._failed and not self.owner.failed and not self._closed:
                self.owner.close()
                self._state = None
            self._closed = True
        finally:
            self._lock.release()
