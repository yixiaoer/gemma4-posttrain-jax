"""TP LoRA training with synchronous or one-batch-lag asynchronous execution.

The resident base is read-only. Checkpoints include adapters, Adam, pending
rollout, data cursor and RNG. This module manages placement and scheduling;
training mathematics remain in losses.grpo_train_step.
"""

from __future__ import annotations

import gc
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from . import checkpoint, data, lora, losses, rewards, sampler, sharding, state_audit, tp_rollout, weights
from .continuous_batching import RNG_PROTOCOL
from .lora_training import lora_base_identity, make_lora_optimizer
from .native_async import AsyncCheckpoint, NativeAsyncGRPO, PendingRollout, validate_checkpoint
from .native_lora_policy_owner import NativeLoRAPolicyOwner


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_options(args, provided=None):
    """Reject unsupported options instead of silently ignoring legacy CLI flags."""
    supported = {
        "execution",
        "rollout-engine",
        "model-path",
        "output-dir",
        "dataset",
        "data-path",
        "data-order",
        "prompt-style",
        "lora-rank",
        "lora-alpha",
        "lora-targets",
        "lora-init-seed",
        "seed",
        "prompt-batch-size",
        "group-size",
        "max-prompt-len",
        "max-new-tokens",
        "max-steps",
        "learning-rate",
        "microbatch-size",
        "remat",
        "layer-remat-policy",
        "vocab-chunk",
        "sequence-chunk",
        "sampler-is-cap",
        "rollout-slots",
        "rollout-prefill-rows",
        "rollout-decode-quantum",
        "reward-workers",
        "format-bonus",
        "save-every",
        "save-at-steps",
        "checkpoint-dir",
        "resume",
        "save-hlo",
        "audit-final-state",
        "audit-update-state",
        "audit-rollout-batches",
        "rollout-layout",
        "tp-allreduce",
        "beta",
        "algorithm",
        "updates-per-rollout",
        "rollout-backend",
        "freeze-embeddings",
    }
    if provided is not None:
        unsupported = set(provided) - supported
        if unsupported:
            raise ValueError(f"Unsupported TP LoRA options: {sorted(unsupported)}")
    if args.lora_rank is None or args.model_path is None:
        raise ValueError("TP LoRA requires --model-path and --lora-rank")
    if args.beta != 0 or args.algorithm != "grpo" or args.updates_per_rollout != 1 or args.rollout_backend != "jax":
        raise ValueError("TP LoRA supports native GRPO with beta=0 and one update per batch")
    if args.rollout_layout not in ("replicated", "tp") or args.tp_allreduce not in ("auto", "xla"):
        raise ValueError("TP LoRA requires TP rollout and XLA collectives")
    for name in (
        "max_steps",
        "prompt_batch_size",
        "max_prompt_len",
        "max_new_tokens",
        "reward_workers",
        "rollout_prefill_rows",
        "rollout_decode_quantum",
        "vocab_chunk",
        "sequence_chunk",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if args.group_size < 2 or args.rollout_slots < 0 or args.save_every < 0:
        raise ValueError("group_size must be >= 2; slots and save_every must be nonnegative")
    if args.microbatch_size is not None and args.microbatch_size <= 0:
        raise ValueError("microbatch_size must be positive")
    for name in ("learning_rate", "sampler_is_cap"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value <= 0):
            raise ValueError(f"{name} must be positive and finite")
    if not np.isfinite(args.format_bonus):
        raise ValueError("format_bonus must be finite")
    if args.save_at_steps is not None and (
        args.save_every
        or len(set(args.save_at_steps)) != len(args.save_at_steps)
        or any(x <= 0 or x > args.max_steps for x in args.save_at_steps)
    ):
        raise ValueError(
            "save-at-steps must be distinct positive steps within the budget and cannot combine with save-every"
        )
    args.rollout_engine = args.rollout_engine or "native"
    if args.execution == "async" and args.sampler_is_cap is None:
        raise ValueError("async requires explicit --sampler-is-cap to correct stale behavior probabilities")
    settings = lora.LoRAConfig(
        args.lora_rank,
        2 * args.lora_rank if args.lora_alpha is None else args.lora_alpha,
        tuple(args.lora_targets or lora.LoRAConfig().targets),
    )
    lora.check_lora_config(settings)
    return settings


def load_records(args):
    if args.data_path is not None:
        records = [json.loads(line) for line in args.data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif args.dataset == "gsm8k":
        records = list(data.load_gsm8k("train"))
    else:
        from .math_data import load_math_training_data

        records = list(load_math_training_data().dataset)
    if len(records) < args.prompt_batch_size:
        raise ValueError("dataset contains fewer records than one prompt batch")
    for row in records:
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError("each training record requires a nonempty question")
        data.example_gold(row)
    identity = hashlib.sha256(json.dumps(records, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return records, identity


def source_indices(cursor, count, batch_size, *, order, seed):
    if order == "shuffle":
        return np.asarray(data.grpo_prompt_indices(count, batch_size, cursor, seed=seed), np.int32)
    start = (cursor % (count // batch_size)) * batch_size
    return np.arange(start, start + batch_size, dtype=np.int32)


def request_identities(cursor, prompt_batch_size, group_size):
    first = cursor * prompt_batch_size
    if cursor < 0 or first + prompt_batch_size > 2**32:
        raise ValueError("request identity exceeds uint32 range")
    groups = np.arange(first, first + prompt_batch_size, dtype=np.uint32)
    return np.stack(
        (np.repeat(groups, group_size), np.tile(np.arange(group_size, dtype=np.uint32), prompt_batch_size)), axis=1
    )


def cursor_key(root, cursor):
    with jax.default_device(jax.devices("cpu")[0]):
        return np.asarray(
            jax.random.key_data(jax.random.fold_in(jax.random.wrap_key_data(root, impl="threefry2x32"), cursor))
        ).copy()


def save_arrays(path, tree):
    names, values, _ = checkpoint._flatten_named(tree)
    np.savez(path, **{name: np.asarray(jax.device_get(value)) for name, value in zip(names, values, strict=True)})


def runtime_identity():
    versions = {}
    for name in ("jax", "jaxlib", "libtpu", "optax", "transformers"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")}
    return {"versions": versions, "sources": sources, "matmul_precision": str(jax.config.jax_default_matmul_precision)}


def hbm(devices):
    return [{"id": d.id, "stats": d.memory_stats()} for d in devices]


def compiled_capacity(compiled, inputs, requested, mesh):
    """Include externally resident inputs; static allocation is not the runtime peak."""
    actual = jax.tree.structure(inputs).flatten_up_to(compiled.input_shardings[0])
    layouts = jax.tree.structure(inputs).flatten_up_to(requested)
    retained = {d.id: 0 for d in mesh.devices.flat}
    for value, layout, observed in zip(jax.tree.leaves(inputs), layouts, actual, strict=True):
        if observed is None:
            size = math.prod(layout.shard_shape(value.shape)) * np.dtype(value.dtype).itemsize
            for device in layout.addressable_devices:
                retained[device.id] += size
        elif observed.memory_kind != "device" or not layout.is_equivalent_to(observed, value.ndim):
            raise ValueError("compiled inputs were offloaded or changed layout")
    if any(s.memory_kind != "device" for s in jax.tree.leaves(compiled.output_shardings)):
        raise ValueError("compiled outputs were offloaded")
    memory = compiled.memory_analysis()
    names = ("argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes", "temp_size_in_bytes")
    if any(getattr(memory, "host_" + name, None) != 0 for name in names):
        raise ValueError("complete host-offload accounting must be present and zero")
    net = (
        memory.argument_size_in_bytes
        + memory.output_size_in_bytes
        + memory.temp_size_in_bytes
        - memory.alias_size_in_bytes
    )
    rows = []
    for device in mesh.devices.flat:
        limit = device.memory_stats()["bytes_limit"]
        margin = limit - net - retained[device.id] - 2 * 1024**3
        rows.append(
            {
                "id": device.id,
                "limit_bytes": limit,
                "compiler_net_bytes": net,
                "external_live_bytes": retained[device.id],
                "reserve_bytes": 2 * 1024**3,
                "remaining_bytes": margin,
                "passes": margin >= 0,
            }
        )
    return {
        "passes": all(row["passes"] for row in rows),
        "devices": rows,
        "scope": "learner static compile only; rollout arrays and runtime peaks are measured separately",
    }


def stage_bases(host, learner_layouts, rollout_layouts):
    values, structure = jax.tree.flatten(host)
    learner, rollout = [], []
    for i, (left, right) in enumerate(
        zip(jax.tree.leaves(learner_layouts), jax.tree.leaves(rollout_layouts), strict=True)
    ):
        learner.append(sharding.stage_host_array(values[i], left))
        rollout.append(sharding.stage_host_array(values[i], right))
        values[i] = None
    return jax.tree.unflatten(structure, learner), jax.tree.unflatten(structure, rollout)


def compile_learner(args, state, frozen, state_layouts, base_layouts, mesh, config, optimizer, settings, report):
    """Compile from abstract base shapes before staging weights; retain dynamic capture and donation."""
    batch_layout = NamedSharding(mesh, P("d", None))
    vector = NamedSharding(mesh, P("d"))
    scalar = NamedSharding(mesh, P())
    rows = args.prompt_batch_size * args.group_size
    shape = jax.ShapeDtypeStruct
    batch = (
        shape((rows, args.max_prompt_len), np.int32, sharding=batch_layout),
        shape((rows, args.max_prompt_len), np.bool_, sharding=batch_layout),
        shape((rows, args.max_new_tokens), np.int32, sharding=batch_layout),
        shape((rows, args.max_new_tokens), np.bool_, sharding=batch_layout),
        shape((rows,), np.float32, sharding=vector),
        shape((rows, args.max_new_tokens), np.float32, sharding=batch_layout),
        None,
        None,
        shape((rows, args.max_new_tokens), np.float32, sharding=batch_layout) if args.sampler_is_cap else None,
        shape((), np.bool_, sharding=scalar),
    )

    def update(current, ids, mask, completions, cmask, advantage, old, ref, loss_mask, behavior, capture, base):
        return losses.grpo_train_step(
            current,
            ids,
            mask,
            completions,
            cmask,
            advantage,
            old,
            ref,
            config=config,
            optimizer=optimizer,
            trainable_mask=None,
            compute_dtype=jnp.bfloat16,
            vocab_chunk=args.vocab_chunk,
            sequence_chunk=args.sequence_chunk,
            remat_layers=args.remat,
            layer_remat_policy=args.layer_remat_policy,
            mesh=mesh,
            logprob_backend="jax",
            beta=0.0,
            kl_clamp_value=None,
            microbatch_size=args.microbatch_size,
            loss_mask=loss_mask,
            use_current_policy_as_old=capture,
            behavior_logps=behavior,
            sampler_is_cap=args.sampler_is_cap,
            frozen_base=base,
            lora_config=settings,
            agg_mode="sequence-mean-token-mean",
            clip_policy=True,
            eps_high=0.2,
            eps_low=0.2,
            ratio_level="token",
            token_scale=None,
        )

    program = jax.jit(
        update,
        donate_argnums=(0,),
        in_shardings=(state_layouts,)
        + tuple(value.sharding if value is not None else None for value in batch[:-1])
        + (None, base_layouts),
        out_shardings=(state_layouts, None),
    )
    abstract_state = jax.tree.map(lambda v, s: shape(v.shape, v.dtype, sharding=s), state, state_layouts)
    abstract_base = jax.tree.map(lambda v, s: shape(v.shape, v.dtype, sharding=s), frozen, base_layouts)
    report["hbm_before_update_compile"] = hbm(list(mesh.devices.flat))
    started = time.perf_counter()
    lowered = program.lower(abstract_state, *batch, abstract_base)
    options = {"xla_tpu_scheduler_percent_shared_memory_limit": "75"} if jax.default_backend() == "tpu" else None
    compiled = lowered.compile(compiler_options=options)
    if jax.default_backend() == "tpu":
        report["static_capacity"] = compiled_capacity(
            compiled,
            (abstract_state, *batch, abstract_base),
            (state_layouts, *(v.sharding if v is not None else None for v in batch), base_layouts),
            mesh,
        )
        if not report["static_capacity"]["passes"]:
            raise ValueError("learner compilation failed the capacity gate with a 2 GiB reserve per chip")
    memory = compiled.memory_analysis()
    report["update_compilation"] = {
        "seconds": time.perf_counter() - started,
        "compiler_options": options,
        "memory": {
            name: int(getattr(memory, name))
            for name in ("argument_size_in_bytes", "output_size_in_bytes", "alias_size_in_bytes", "temp_size_in_bytes")
        },
    }
    if args.save_hlo:
        (args.output_dir / "update.stablehlo.mlir").write_text(lowered.as_text())
        (args.output_dir / "update.optimized.hlo").write_text(compiled.as_text())
    return compiled


def pending_template(rows, prompt_len, new_tokens, continuous):
    shape = jax.ShapeDtypeStruct
    payload = {
        "rollout": sampler.RolloutBatch(
            shape((rows, prompt_len), np.int32),
            shape((rows, new_tokens), np.int32),
            shape((rows, new_tokens), np.bool_),
            shape((rows, new_tokens), np.float32),
            shape((rows,), np.int32),
        ),
        "prompt_mask": shape((rows, prompt_len), np.bool_),
        "reward": rewards.RewardOutput(*(shape((rows,), np.float32) for _ in range(5))),
        "source_indices": shape((rows,), np.int32),
    }
    if continuous:
        payload.update(
            request_ids=shape((rows, 2), np.uint32),
            group_ids=shape((rows, 2), np.uint32),
            candidate_indices=shape((rows,), np.int32),
            finish_reasons=shape((rows,), np.int32),
            proposal_logps=shape((rows, new_tokens), np.float32),
            policy_version=shape((), np.int32),
        )
    return payload


def run_lora_grpo(args, *, cycle_observer=None):
    started = time.perf_counter()
    provided = {item[2:].split("=", 1)[0] for item in sys.argv[1:] if item.startswith("--")}
    settings = validate_options(args, provided)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"complete": False, "execution": args.execution, "steps": []}
    write_json(args.output_dir / "summary.json", report)
    try:
        _train(args, settings, report, started, cycle_observer)
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["process_seconds"] = time.perf_counter() - started
        write_json(args.output_dir / "summary.json", report)


def _train(args, settings, report, started, cycle_observer):
    from transformers import AutoTokenizer

    devices = sorted(jax.devices(), key=lambda d: d.id)
    if len(devices) != 4 or len({d.platform for d in devices}) != 1:
        raise ValueError("TP LoRA requires four devices in one process: sync4 or async2+2")
    asynchronous = args.execution == "async"
    learner_devices = devices[:2] if asynchronous else devices
    rollout_devices = devices[2:] if asynchronous else devices
    mesh = sharding.make_mesh(learner_devices)
    tp_mesh = tp_rollout.make_tp_mesh(1, len(rollout_devices), rollout_devices)
    scalar, batch_layout, vector = (NamedSharding(mesh, spec) for spec in (P(), P("d", None), P("d")))
    receiver = NamedSharding(tp_mesh, P())
    rows = args.prompt_batch_size * args.group_size
    if rows % mesh.size or (args.microbatch_size and (rows % args.microbatch_size or args.microbatch_size % mesh.size)):
        raise ValueError("batch and microbatch sizes must be divisible by the learner mesh size")
    records, data_digest = load_records(args)
    tokenizer = AutoTokenizer.from_pretrained(str(args.model_path), local_files_only=True)

    def indices(cursor):
        return source_indices(cursor, len(records), args.prompt_batch_size, order=args.data_order, seed=args.seed)

    def prompt_for(cursor):
        return data.collate_grpo_prompts(
            [records[int(i)] for i in indices(cursor)],
            tokenizer,
            group_size=args.group_size,
            max_prompt_len=args.max_prompt_len,
            pad_token_id=tokenizer.pad_token_id,
            chat=args.prompt_style == "chat",
        )

    # Validate prompt lengths before compilation without retaining token matrices for the entire run.
    for cursor in range(args.max_steps + int(asynchronous)):
        prompt_for(cursor)
    init_seed = args.seed if args.lora_init_seed is None else args.lora_init_seed
    run = {
        "protocol": "native-tp-lora-grpo-cli-v1",
        "execution": args.execution,
        "model": lora_base_identity(args.model_path),
        "data_sha256": data_digest,
        "data_rows": len(records),
        "lora": settings._asdict(),
        "lora_init_seed": init_seed,
        "runtime": runtime_identity(),
        **{
            name: getattr(args, name)
            for name in (
                "seed",
                "data_order",
                "prompt_style",
                "prompt_batch_size",
                "group_size",
                "max_prompt_len",
                "max_new_tokens",
                "microbatch_size",
                "learning_rate",
                "remat",
                "layer_remat_policy",
                "vocab_chunk",
                "sequence_chunk",
                "sampler_is_cap",
                "format_bonus",
                "rollout_engine",
            )
        },
        "rollout_slots": args.rollout_slots or 64,
        "prefill_rows": args.rollout_prefill_rows,
        "decode_quantum": args.rollout_decode_quantum,
        "rng_protocol": RNG_PROTOCOL if args.rollout_engine != "native" else "batch-key-fold-in-cursor-v1",
        "training_device_ids": [d.id for d in learner_devices],
        "rollout_device_ids": [d.id for d in rollout_devices],
        "device_kinds": [d.device_kind for d in devices],
    }
    run = json.loads(json.dumps(run))
    if args.resume and checkpoint.read_checkpoint_metadata(args.resume)["metadata"].get("run") != run:
        raise ValueError("resume identity changed: configuration, source, runtime, model or dataset")
    write_json(args.output_dir / "run_config.json", run)
    report["identity"] = run
    host, config = weights.load_hf_params(str(args.model_path), dtype=jnp.bfloat16, device=jax.devices("cpu")[0])
    learner_layouts = sharding.named_shardings(sharding.param_specs_fsdp(config, mesh.size), mesh)
    tp_specs = tp_rollout.tp_param_specs(host, attention_rows=False)
    rollout_layouts = tp_rollout.tp_shardings(tp_mesh, tp_specs)
    with jax.default_device(jax.devices("cpu")[0]):
        root_key = np.asarray(jax.random.PRNGKey(args.seed))
        adapters = lora.init_lora_params(host, settings, jax.random.fold_in(jax.random.PRNGKey(init_seed), 0x4C4F5241))
    adapters = jax.device_put(adapters, scalar)
    optimizer = make_lora_optimizer(args.learning_rate)
    initial = jax.device_put(losses.init_train_state(adapters, optimizer), scalar)
    del adapters
    state_layouts = jax.tree.map(lambda _: scalar, initial)
    update_fn = compile_learner(
        args, initial, host, state_layouts, learner_layouts, mesh, config, optimizer, settings, report
    )
    report["hbm_before_base_stage"] = hbm(devices)
    learner_base, rollout_base = stage_bases(host, learner_layouts, rollout_layouts)
    del host
    gc.collect()
    report["hbm_after_base_stage"] = hbm(devices)
    sampler_config = sampler.SamplerConfig(
        args.max_prompt_len,
        args.max_new_tokens,
        temperature=1.0,
        top_k=0,
        top_p=1.0,
        eos_ids=weights.load_hf_eos_token_ids(str(args.model_path), config),
        seed=args.seed,
    )
    reward_config = rewards.RewardConfig(1.0, 0.0, args.format_bonus, args.max_new_tokens, 0, 0.0)
    adapter_layouts = tp_rollout.tp_shardings(tp_mesh, tp_rollout.tp_lora_param_specs(initial.params_f32))
    continuous = args.rollout_engine != "native"
    batcher = None
    if continuous:
        batcher = tp_rollout.make_tp_continuous_batcher(
            config,
            sampler_config,
            mesh=tp_mesh,
            param_specs=tp_specs,
            slots=args.rollout_slots or 64,
            decode_quantum=args.rollout_decode_quantum if args.rollout_engine == "refill64" else args.max_new_tokens,
            allreduce="xla",
            prefix_reuse=True,
            prefill_batch_rows=args.rollout_prefill_rows,
            refill=args.rollout_engine == "refill64",
        )
    generate = jax.jit(
        lambda base, adapt, ids, mask, key: tp_rollout.tp_generate(
            base,
            config,
            ids,
            mask,
            sampler_config=sampler_config,
            key=key,
            mesh=tp_mesh,
            param_specs=tp_specs,
            allreduce="xla",
            lora=adapt,
        ),
        in_shardings=(rollout_layouts, adapter_layouts, receiver, receiver, receiver),
    )
    prepare = jax.jit(
        lambda raw: lora.prepare_lora_params(raw, settings),
        in_shardings=(state_layouts.params_f32,),
        out_shardings=adapter_layouts,
    )
    owner = (
        NativeLoRAPolicyOwner(rollout_base, adapter_layouts, settings, roundtrip_check=True) if asynchronous else None
    )
    if asynchronous:
        rollout_base = None
    generation_times, update_times = {}, {}
    with ProcessPoolExecutor(max_workers=args.reward_workers, mp_context=multiprocessing.get_context("spawn")) as pool:

        def rollout(policy, key, cursor):
            prompt = prompt_for(cursor)
            base = policy.frozen_base if asynchronous else rollout_base
            adapted = policy.adapters_f32 if asynchronous else prepare(policy)
            start = time.perf_counter()
            extra = {}
            if batcher is not None:
                with jax.default_device(rollout_devices[0]):
                    trajectory = batcher.generate(
                        base,
                        prompt.prompt_ids,
                        prompt.prompt_mask,
                        key=key,
                        identities=request_identities(cursor, args.prompt_batch_size, args.group_size),
                        group_size=args.group_size,
                        policy_version=cursor,
                        lora=adapted,
                    )
                generated = jax.tree.map(lambda v: jax.device_put(v, receiver), trajectory.rollout)
                extra = {
                    name: jax.device_put(np.asarray(getattr(trajectory, name)), receiver)
                    for name in ("request_ids", "group_ids", "candidate_indices", "finish_reasons", "proposal_logps")
                }
                extra["policy_version"] = jax.device_put(np.asarray(cursor, np.int32), receiver)
            else:
                generated = generate(
                    base, adapted, *(jax.device_put(v, receiver) for v in (prompt.prompt_ids, prompt.prompt_mask, key))
                )
            jax.block_until_ready(generated)
            ready = time.perf_counter()
            host_sample = jax.device_get(generated)
            texts = tokenizer.batch_decode(
                [v[: int(n)] for v, n in zip(host_sample.completion_ids, host_sample.lengths, strict=True)],
                skip_special_tokens=True,
            )
            decoded = time.perf_counter()
            reward = rewards.score_completions(
                texts, prompt.golds, completion_lengths=host_sample.lengths, config=reward_config, executor=pool
            )
            generation_times[cursor] = {
                "generation_ready_seconds": ready - start,
                "readback_decode_seconds": decoded - ready,
                "reward_seconds": time.perf_counter() - decoded,
                "generated_tokens": int(host_sample.lengths.sum()),
            }
            if batcher is not None:
                generation_times[cursor]["scheduler"] = {
                    name: getattr(batcher.metrics, name)
                    for name in (
                        "total_s",
                        "prefill_s",
                        "decode_s",
                        "prefill_calls",
                        "prefill_rows",
                        "prefix_cache_hits",
                        "decode_calls",
                        "decode_steps",
                        "generated_tokens",
                        "compilations",
                        "refilled_requests",
                    )
                }
            return {
                "rollout": generated,
                "prompt_mask": jax.device_put(prompt.prompt_mask, receiver),
                "reward": jax.device_put(reward, receiver),
                "source_indices": jax.device_put(np.repeat(indices(cursor), args.group_size), receiver),
                **extra,
            }

        def update(current, pending):
            step, cursor = int(current.step), int(pending.data_cursor)
            payload = jax.device_get(pending.payload)
            if not np.array_equal(payload["source_indices"], np.repeat(indices(cursor), args.group_size)):
                raise ValueError("pending data order does not match the saved cursor")
            sample, reward = payload["rollout"], payload["reward"].score
            with jax.default_device(jax.devices("cpu")[0]):
                advantage = np.asarray(losses.compute_advantages(jnp.asarray(reward), args.group_size))
            arguments = (
                sample.prompt_ids,
                payload["prompt_mask"],
                sample.completion_ids,
                sample.completion_mask,
                advantage,
                np.zeros((rows, args.max_new_tokens), np.float32),
                None,
                None,
                sample.rollout_logps if args.sampler_is_cap else None,
                np.asarray(True),
            )
            placed = tuple(
                None
                if v is None
                else jax.device_put(v, scalar if v.ndim == 0 else vector if v.ndim == 1 else batch_layout)
                for v in arguments
            )
            before = state_audit.snapshot_parameter_witness(current.params_f32, None, max_elements=32768)
            start = time.perf_counter()
            changed, metrics = jax.block_until_ready(update_fn(current, *placed, learner_base))
            elapsed = time.perf_counter() - start
            witness = state_audit.compare_parameter_witness(
                before, state_audit.snapshot_parameter_witness(changed.params_f32, None, max_elements=32768)
            )
            if not witness["all_finite"]:
                raise ValueError("LoRA parameters contain nonfinite values")
            grouped = reward.reshape(args.prompt_batch_size, args.group_size)
            update_times[step] = {
                "learner_ready_seconds": elapsed,
                "actual_parameter_witness": witness,
                "active_reward_groups": int(np.count_nonzero(np.any(grouped != grouped[:, :1], axis=1))),
                "reward_mean": float(np.mean(reward)),
                "consumed_tokens": int(sample.lengths.sum()),
            }
            return changed, metrics

        pipeline = NativeAsyncGRPO(owner, rollout, update, sampler_config) if asynchronous else None
        try:
            shape = jax.ShapeDtypeStruct
            if pipeline is not None:
                if args.resume:
                    payload = pending_template(rows, args.max_prompt_len, args.max_new_tokens, continuous)
                    template = AsyncCheckpoint(
                        jax.eval_shape(lambda v: v, initial),
                        PendingRollout(payload, shape((), np.int32), shape((), np.int32), shape((2,), np.uint32)),
                        shape((2,), np.uint32),
                        shape((), np.int32),
                    )
                    layouts = AsyncCheckpoint(
                        state_layouts,
                        PendingRollout(jax.tree.map(lambda _: receiver, payload), scalar, scalar, scalar),
                        scalar,
                        scalar,
                    )
                    initial = None
                    pipeline.restore(args.resume, template, layouts, metadata=run)
                else:
                    pipeline.start(initial, rng_key_data=root_key)
                current = pipeline.state
                start_step = validate_checkpoint(current)
                if not np.array_equal(np.asarray(current.rng_key_data), root_key):
                    raise ValueError("restored async root RNG does not match seed")
            else:
                current = initial
                if args.resume:
                    template = {
                        "learner": jax.eval_shape(lambda v: v, initial),
                        "rng_key_data": shape((2,), np.uint32),
                        "next_cursor": shape((), np.int32),
                    }
                    initial = current = None
                    restored = checkpoint.load_train_state(
                        args.resume,
                        template,
                        shardings={"learner": state_layouts, "rng_key_data": scalar, "next_cursor": scalar},
                    )
                    current = restored["learner"]
                    if int(restored["next_cursor"]) != int(current.step) or not np.array_equal(
                        np.asarray(restored["rng_key_data"]), root_key
                    ):
                        raise ValueError("restored sync RNG/data cursor does not match the update step")
                    del restored
                start_step = int(current.step)
            initial = None
            if not start_step < args.max_steps:
                raise ValueError("no training steps remain after resume")
            report["start_step"] = start_step
            report["initial_pending_generation"] = generation_times.get(start_step) if asynchronous else None
            for step in range(start_step, args.max_steps):
                if cycle_observer:
                    cycle_observer(step, "start")
                iteration = time.perf_counter()
                if pipeline is not None:
                    if args.audit_rollout_batches:
                        save_arrays(args.output_dir / f"consumed_{step:04d}.npz", current.pending)
                    current = None
                    metrics, timing = pipeline.step()
                    current = pipeline.state
                else:
                    key = cursor_key(root_key, step)
                    pending = PendingRollout(
                        rollout(current.params_f32, key, step), np.int32(step), np.int32(step), key
                    )
                    if args.audit_rollout_batches:
                        save_arrays(args.output_dir / f"consumed_{step:04d}.npz", pending)
                    current, metrics = update(current, pending)
                    timing = {}
                save_arrays(args.output_dir / f"metrics_{step:04d}.npz", metrics)
                report["steps"].append(
                    {
                        "step": step + 1,
                        "iteration_wall_seconds": time.perf_counter() - iteration,
                        "generation": generation_times.get(step + int(asynchronous)),
                        "update": update_times.pop(step),
                        **timing,
                    }
                )
                # Save only completed updates; async state also retains the completed next rollout.
                if (
                    (args.save_every and (step + 1) % args.save_every == 0)
                    or step + 1 in (args.save_at_steps or ())
                    or step + 1 == args.max_steps
                ):
                    destination = (args.checkpoint_dir or args.output_dir / "checkpoints") / f"step_{step + 1:08d}"
                    if pipeline is not None:
                        pipeline.save(destination, metadata=run)
                    else:
                        checkpoint.save_train_state(
                            {"learner": current, "rng_key_data": root_key, "next_cursor": np.int32(step + 1)},
                            destination,
                            metadata={"run": run},
                        )
                    report.setdefault("checkpoints", []).append(
                        {
                            "step": step + 1,
                            "path": str(destination),
                            "process_elapsed_seconds": time.perf_counter() - started,
                        }
                    )
                report["steps"][-1]["process_elapsed_seconds"] = time.perf_counter() - started
                write_json(args.output_dir / "summary.json", report)
                if cycle_observer:
                    cycle_observer(step, "end")
            report["final_state"] = state_audit.summarize_train_state(current)
            if not report["final_state"]["all_finite"]:
                raise ValueError("complete final state contains nonfinite values")
            report.update(final_step=args.max_steps, hbm_final=hbm(devices), complete=True)
        finally:
            if pipeline is not None:
                pipeline.close()
