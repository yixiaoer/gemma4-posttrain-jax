"""Portable, validated checkpoints for the complete SFT train state."""

from __future__ import annotations

import json
import math
import os
import shutil
import uuid
from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import lru_cache
from itertools import product
from pathlib import Path
from typing import Any, BinaryIO, cast

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save

# Full training-state format used by gemma4_posttrain_jax.
FORMAT_NAME = "gemma4_posttrain_jax-train-state"
# Read the original format for compatibility; write new checkpoints with FORMAT_NAME.
LEGACY_FORMAT_NAMES = frozenset({"gemma4-rl-jax-train-state"})
FORMAT_VERSION = 1
_CHECKPOINT_CHUNK_BYTES = 64 * 2**20
_SAVE_WORKERS = 16


def _flatten_named(tree: Any) -> tuple[list[str], list[Any], Any]:
    path_leaves, treedef = jax.tree_util.tree_flatten_with_path(tree)
    names = [jax.tree_util.keystr(path) for path, _ in path_leaves]
    if len(names) != len(set(names)):
        raise ValueError("train-state pytree produced duplicate checkpoint keys")
    return names, [leaf for _, leaf in path_leaves], treedef


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"checkpoint metadata value is not JSON serializable: {type(value).__name__}")


@lru_cache
def _safetensors_dtype(dtype: np.dtype) -> str:
    """Let safetensors validate the dtype and obtain its format name from an empty array."""

    encoded = save({"array": np.empty((0,), dtype=dtype)})
    header_size = int.from_bytes(encoded[:8], "little")
    return cast(str, json.loads(encoded[8 : 8 + header_size])["array"]["dtype"])


@jax.jit(static_argnums=(2, 3))
def _checkpoint_slice(value: jax.Array, starts: tuple, sizes: tuple, local_shape: tuple) -> jax.Array:
    """Read a contiguous block from one local shard, returning float bit patterns without numeric conversion."""
    result = jax.lax.dynamic_slice(value.reshape(local_shape), starts, sizes)
    dtype = np.dtype(value.dtype)
    if dtype.kind == "f" or dtype == jnp.bfloat16:
        return jax.lax.bitcast_convert_type(result, np.dtype(f"uint{8 * dtype.itemsize}"))
    return result


def iter_host_array_blocks(leaf: Any, *, max_bytes: int = _CHECKPOINT_CHUNK_BYTES) -> Generator[np.ndarray, None, None]:
    """Yield bounded blocks in global C order; release each after use and close the iterator on failure."""
    if not isinstance(leaf, jax.Array):
        leaf = np.asarray(leaf)
    dtype = np.dtype(leaf.dtype)
    shape = tuple(leaf.shape)
    if not isinstance(max_bytes, int) or max_bytes < dtype.itemsize:
        raise ValueError("host block limit must fit at least one array element")
    if isinstance(leaf, jax.Array) and not leaf.is_fully_addressable:
        raise ValueError("checkpoint requires fully addressable arrays on a single host")
    if math.prod(shape) * dtype.itemsize <= max_bytes:
        temporary = None
        try:
            if isinstance(leaf, jax.Array):
                temporary = jax.device_put(leaf, leaf.sharding, may_alias=False)
            value = np.asarray(jax.device_get(leaf if temporary is None else temporary), order="C")
            yield value
            del value
        finally:
            if temporary is not None:
                temporary.delete()
        return
    # Iterate over preceding axes, chunk the current axis, and keep subsequent axes intact.
    # Each block is contiguous in the file, including blocks from wide matrices or higher-rank parameters.
    budget = max_bytes // dtype.itemsize
    axis = 0
    while math.prod(shape[axis + 1 :]) > budget:
        axis += 1
    rows = min(shape[axis], budget // math.prod(shape[axis + 1 :]))
    shards = []
    if isinstance(leaf, jax.Array):
        seen = set()
        for shard in leaf.addressable_shards:
            bounds = tuple(
                (index, index + 1) if isinstance(index, int) else index.indices(size)[:2]
                for index, size in zip(shard.index, shape, strict=True)
            )
            if bounds not in seen:
                seen.add(bounds)
                shards.append((bounds, shard.data))
    for prefix in product(*(range(size) for size in shape[:axis])):
        for offset in range(0, shape[axis], rows):
            start = (*prefix, offset, *((0,) * (len(shape) - axis - 1)))
            block_shape = (*((1,) * axis), min(rows, shape[axis] - offset), *shape[axis + 1 :])
            if isinstance(leaf, jax.Array):
                block = np.empty(block_shape, dtype=dtype)
                covered = 0
                for bounds, data in shards:
                    lower = tuple(max(a, origin) for (a, _), origin in zip(bounds, start, strict=True))
                    upper = tuple(
                        min(b, origin + size) for (_, b), origin, size in zip(bounds, start, block_shape, strict=True)
                    )
                    sizes = tuple(b - a for a, b in zip(lower, upper, strict=True))
                    if any(size <= 0 for size in sizes):
                        continue
                    starts = tuple(a - bound[0] for a, bound in zip(lower, bounds, strict=True))
                    local_shape = tuple(b - a for a, b in bounds)
                    temporary = _checkpoint_slice(data, starts, sizes, local_shape)
                    try:
                        host = np.asarray(jax.device_get(temporary), order="C")
                        if host.dtype != dtype:
                            host = host.view(dtype)
                        destination = tuple(
                            slice(a - origin, b - origin) for a, b, origin in zip(lower, upper, start, strict=True)
                        )
                        block[destination] = host
                        covered += math.prod(sizes)
                        del host
                    finally:
                        temporary.delete()
                if covered != block.size:
                    raise ValueError("checkpoint shards do not cover the complete array block")
            else:
                selection = tuple(slice(a, a + size) for a, size in zip(start, block_shape, strict=True))
                block = np.asarray(leaf[selection], order="C")
            yield block
            del block


def _write_leaf(file: BinaryIO, leaf: Any) -> None:
    """Write contiguous logical blocks of at most 64 MiB without assembling the full parameter on the host."""
    with closing(iter_host_array_blocks(leaf, max_bytes=_CHECKPOINT_CHUNK_BYTES)) as blocks:
        for block in blocks:
            if not block.dtype.isnative:
                block = block.astype(block.dtype.newbyteorder("="))
            if not np.little_endian:
                block = block.byteswap()
            view = memoryview(block.reshape(-1).view(np.uint8))
            if file.write(view) != len(view):
                raise OSError("incomplete checkpoint tensor write")
            del view, block


class _PositionedWriter:
    """Write a tensor's disjoint file region using positioned writes."""

    def __init__(self, fd: int, offset: int) -> None:
        self.fd = fd
        self.position = offset

    def write(self, data: Any) -> int:
        view = memoryview(data).cast("B")
        done = 0
        while done < len(view):
            count = os.pwrite(self.fd, view[done:], self.position + done)
            if count <= 0:
                raise OSError("checkpoint tensor write made no progress")
            done += count
        self.position += done
        return done


def _save_arrays(names: list[str], leaves: list[Any], path: Path) -> list[dict[str, Any]]:
    """Write standard safetensors with a header derived from shapes and dtypes.

    Tensor offsets allow parallel readback and disjoint writes. At most
    ``_SAVE_WORKERS`` bounded blocks are held on the host at once.
    """

    header: dict[str, Any] = {"__metadata__": {"format": FORMAT_NAME}}
    offset = 0
    ordered = sorted(zip(names, leaves, strict=True), key=lambda item: (-np.dtype(item[1].dtype).itemsize, item[0]))
    starts = []
    for name, leaf in ordered:
        dtype = np.dtype(leaf.dtype)
        size = math.prod(leaf.shape) * dtype.itemsize
        header[name] = {
            "dtype": _safetensors_dtype(dtype),
            "shape": list(leaf.shape),
            "data_offsets": [offset, offset + size],
        }
        starts.append(offset)
        offset += size
    encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    encoded += b" " * (-len(encoded) % 8)
    data_start = 8 + len(encoded)
    with path.open("wb") as file:
        file.write(len(encoded).to_bytes(8, "little"))
        file.write(encoded)
        file.flush()
        fd = file.fileno()

        def write(item: tuple[int, Any]) -> int:
            start, leaf = item
            writer = _PositionedWriter(fd, data_start + start)
            _write_leaf(cast(BinaryIO, writer), leaf)
            return writer.position - data_start - start

        items = [(start, leaf) for start, (_, leaf) in zip(starts, ordered, strict=True)]
        if hasattr(os, "pwrite"):
            with ThreadPoolExecutor(max_workers=max(1, _SAVE_WORKERS)) as pool:
                written = list(pool.map(write, items))
        else:
            # Platforms without positioned writes use the same bounded serial writer.
            written = []
            for _, leaf in ordered:
                before = file.tell()
                _write_leaf(file, leaf)
                written.append(file.tell() - before)
            file.flush()
        expected = [math.prod(leaf.shape) * np.dtype(leaf.dtype).itemsize for _, leaf in ordered]
        if written != expected or os.fstat(fd).st_size != data_start + offset:
            raise OSError("checkpoint file size differs from tensor header")
    return [
        {
            "name": name,
            "shape": list(leaf.shape),
            "dtype": str(np.dtype(leaf.dtype).newbyteorder("=")),
            "sharding": None if getattr(leaf, "sharding", None) is None else str(leaf.sharding),
        }
        for name, leaf in zip(names, leaves, strict=True)
    ]


def save_train_state(state: Any, path: str | os.PathLike[str], *, metadata: Mapping[str, Any]) -> Path:
    """Save training state one array at a time, then atomically publish the checkpoint directory.

    Preserve the version 1 format and refuse to overwrite an existing directory. Large arrays use blocks of at
    most 64 MiB. Host memory holds the current block and one shard readback buffer; files on tmpfs also consume
    physical host memory.
    """

    target = Path(path)
    if target.exists():
        raise FileExistsError(f"checkpoint already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    temporary.mkdir()
    try:
        names, leaves, _ = _flatten_named(state)
        user_metadata = _jsonable(metadata)
        leaf_metadata = _save_arrays(names, leaves, temporary / "state.safetensors")
        document = {
            "format": FORMAT_NAME,
            "version": FORMAT_VERSION,
            "metadata": user_metadata,
            "leaves": leaf_metadata,
        }
        with open(temporary / "meta.json", "w", encoding="utf-8") as file:
            json.dump(document, file, ensure_ascii=False, indent=2, sort_keys=True)
            file.write("\n")
        os.rename(temporary, target)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return target


def read_checkpoint_metadata(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read and validate the non-array checkpoint manifest."""

    checkpoint = Path(path)
    with open(checkpoint / "meta.json", encoding="utf-8") as file:
        document = json.load(file)
    if document.get("format") not in {FORMAT_NAME, *LEGACY_FORMAT_NAMES} or document.get("version") != FORMAT_VERSION:
        raise ValueError(
            f"unsupported checkpoint format/version: {document.get('format')!r}/{document.get('version')!r}"
        )
    if not isinstance(document.get("metadata"), dict) or not isinstance(document.get("leaves"), list):
        raise ValueError("checkpoint manifest is missing metadata or leaves")
    return cast(dict[str, Any], document)


def load_train_state[T](
    path: str | os.PathLike[str],
    template: T,
    *,
    shardings: Any | None = None,
) -> T:
    """Restore a train state after exact key/shape/dtype validation.

    ``template`` provides the Python pytree node types and expected array
    signatures. ``shardings`` may mirror it to place restored global arrays
    directly onto a device mesh.
    """

    checkpoint = Path(path)
    document = read_checkpoint_metadata(checkpoint)
    names, template_leaves, treedef = _flatten_named(template)
    manifest = {entry["name"]: entry for entry in document["leaves"]}
    if len(manifest) != len(document["leaves"]) or set(manifest) != set(names):
        raise ValueError("checkpoint manifest leaf keys differ from the template")
    if shardings is None:
        sharding_leaves = [None] * len(names)
    else:
        sharding_leaves, sharding_treedef = jax.tree.flatten(shardings)
        if sharding_treedef != treedef:
            raise ValueError("checkpoint sharding tree does not match the train-state template")

    restored_leaves = []
    with safe_open(checkpoint / "state.safetensors", framework="np") as stored:
        if set(stored.keys()) != set(names):
            missing = sorted(set(names) - set(stored.keys()))
            extra = sorted(set(stored.keys()) - set(names))
            raise ValueError(f"checkpoint pytree keys differ: missing={missing} extra={extra}")
        # Validate every shape and dtype before allocating device memory.
        for name, template_leaf in zip(names, template_leaves, strict=True):
            signature = stored.get_slice(name)
            shape, dtype = tuple(signature.get_shape()), signature.get_dtype()
            expected_shape, expected_dtype = tuple(template_leaf.shape), np.dtype(template_leaf.dtype)
            if np.dtype(jax.dtypes.canonicalize_dtype(expected_dtype)) != expected_dtype:
                raise ValueError(
                    f"checkpoint leaf {name} requires {expected_dtype}; enable JAX_ENABLE_X64=1 before restoring"
                )
            if shape != expected_shape or dtype != _safetensors_dtype(expected_dtype):
                raise ValueError(
                    f"checkpoint leaf {name} has {shape}/{dtype}, expected {expected_shape}/{expected_dtype}"
                )
            entry = manifest[name]
            if tuple(entry["shape"]) != shape or np.dtype(entry["dtype"]) != expected_dtype:
                raise ValueError(f"checkpoint manifest disagrees with state.safetensors for {name}")
        try:
            for name, sharding in zip(names, sharding_leaves, strict=True):
                array = stored.get_tensor(name)
                restored = jnp.asarray(array) if sharding is None else jax.device_put(array, sharding)
                restored_leaves.append(restored)
                # Wait for this transfer so the dispatch queue does not retain all host arrays at once.
                restored.block_until_ready()
                del array
        except BaseException:
            for restored in restored_leaves:
                restored.delete()
            raise
    return cast(T, jax.tree.unflatten(treedef, restored_leaves))
