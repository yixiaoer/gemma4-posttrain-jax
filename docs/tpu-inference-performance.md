# Integrating tpu-inference into synchronous GRPO: where the time goes and what we tried

**English** | [简体中文](tpu-inference-performance.zh-CN.md)

In our synchronous GRPO benchmarks on TPU v4-8, native JAX rollout was consistently faster than calling `tpu-inference`. This note breaks down where the extra time goes and documents the engine-side sampling optimizations we tested (both what helped and what regressed).

## 1. Where the extra time goes

In the [performance comparison](tpu-performance-optimization.md) (Gemma 4 E2B-it, four TPU v4 chips, fixed responses, medians over iterations 7–12 across two independent runs), switching from native rollout to `tpu-inference` changes complete iteration time as follows:

| Configuration | This project (native → engine) | Ratio | Tunix (native → engine) | Ratio |
|---|---:|---:|---:|---:|
| B8 / N1024 | 4.095 / 4.098 s → 9.754 / 9.623 s | 2.35–2.38× | 7.177 / 7.350 s → 11.084 / 10.825 s | 1.47–1.54× |
| B16 / N2048 | 15.188 / 15.177 s → 25.280 / 25.018 s | 1.65–1.66× | 25.703 / 25.843 s → 26.064 / 25.937 s | 1.004–1.014× |

Two patterns stand out:

1. **Both frameworks converge once on the same engine.** At B16/N2048, Tunix is nearly unchanged (+0.4%–1.4%), while this project slows from ~15.2 s to ~25.0–25.3 s—close to Tunix's ~26.0 s.
2. **The gap is entirely outside the learner.** Breaking down this project's B16/N2048 runs shows that parameter updates stay virtually identical (`8.118 / 8.119 s` native vs. `8.146 / 8.149 s` with `tpu-inference`), while generation increases from `6.945 / 6.944 s` to `16.187 / 15.945 s` and weight reshard/sync rises from `0.022 / 0.022 s` to `0.722 / 0.702 s`.

These runs used a four-chip experimental adapter that alternates training and rollout on all four chips, with `TP=4`, `async_scheduling=False`, and `enable_prefix_caching=False` (full stack and flags are listed in [TPU performance optimization](tpu-performance-optimization.md)).

## 2. Profiling and optimizing the sampling path

Since most of the ~10 s gap sits inside generation, we profiled the shared `LLM.generate` path under natural generation. (The fixed-response benchmark above uses a custom sampler that bypasses `tpu-inference`'s normal sampling transforms, so testing sampling optimizations requires natural generation.) All experiments below check exact agreement with the baseline on token IDs, masks, lengths, selected raw logprobs, and RNG state.

### What worked: skipping disabled top-k and top-p filters

GRPO here samples at temperature 1 over the full vocabulary (top-k disabled, top-p = 1). Even so, `tpu-inference`'s default `_apply_sampling_transforms` still ran top-k and top-p searches and then masked out the results.

Guarding each filter with a device conditional skips the search whenever no request in the batch enables it, while preserving the original path when enabled. Across two independent runs per configuration (warm `LLM.generate` medians in seconds, cold call excluded; five warm calls per run), both frameworks sped up consistently:

| Configuration | Framework | Default sampling | Conditional filtering | Speedup |
|---|---|---:|---:|---:|
| B8 / N1024 | This project | 7.709 / 7.625 | 6.619 / 6.802 | 14.1% / 10.8% |
| B8 / N1024 | Tunix | 7.561 / 7.432 | 6.885 / 6.685 | 8.9% / 10.1% |
| B16 / N2048 | This project | 10.831 / 10.637 | 9.641 / 9.665 | 11.0% / 9.1% |
| B16 / N2048 | Tunix | 10.733 / 10.747 | 9.793 / 9.903 | 8.8% / 7.9% |

Workload sizes are 32 responses / 11,350 valid tokens (max length 661) for B8, and 64 responses / 26,404 valid tokens (max length 860) for B16. Because the B16 framework queues were run separately rather than interleaved, this table compares each framework against its own baseline. Both frameworks also passed CPU/TPU sampling checks and two-step natural GRPO numerical checks (identical training arrays and final-state checksums).

### What did not work: aggressive sampling fusion

Starting from conditional filtering, we tested three further fusion ideas on B16 (eight independent processes per experiment, five warm calls per process):

| Experiment | This project (two runs) | Tunix (two runs) | Decision |
|---|---|---|---|
| Fuse RNG splitting with sampling | 2.08% faster / 2.28% slower | 1.51% / 3.80% faster | Unstable for this project; not adopted |
| Fuse sampling + selected raw logprob (compact outputs) | 11.68% / 11.25% slower | 10.92% / 11.69% slower | Regressed; rejected |
| Keep auxiliary logits output to preserve vocabulary sharding | 0.49% slower / 0.92% faster | 0.25% faster / 2.27% slower | Mixed; not adopted |

The compact-output regression was a useful XLA lesson: inspecting profiles, loaded HLO, and tpuasm showed that dropping the auxiliary logits output caused XLA to insert a full-vocabulary all-gather, forcing sampling to run over all 262,144 entries per row instead of a 65,536-entry shard. Keeping the auxiliary output restored the expected sharding in op-level checks, but still yielded no consistent end-to-end gain.

In addition, a broader fusion variant for processed logprobs changed 43 probability values across seven TPU test cases and was rejected immediately.
