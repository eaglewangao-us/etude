# Measurement Methodology

[English](methodology.md) | [中文](methodology_zh.md)

This document describes how `etude` evaluates numerical precision, measures device execution time, computes roofline efficiency, and validates results for publication.

## Precision (`etude compare`)

Precision verdicts are binary: `pass` or `fail` (or `error` if the reference itself is non-finite). For each test case, three outputs are computed:

- **Golden**: the operator's `reference.py` executed on CPU in `fp64`, then rounded to the target output dtype before comparison.
- **Same-precision reference**: the same reference implementation executed on CPU at working precision, representing the baseline error expected at that precision.
- **Implementation under test**: executed on the accelerator.

Relative error is defined as `|x - golden| / (|golden| + 1e-7)`, with `MERE` as the mean and `MARE` as the maximum. Evaluation runs in three steps:

1. **NaN / Inf check**: NaN positions must match the golden output. If only one side is Inf, it is clamped to the dtype's largest finite value before comparison; if both sides are Inf, their signs must match.
2. **Global threshold**: If overall `MERE < T` and `MARE < 10T`, the case passes immediately.
3. **Three-region check**: Otherwise, every output element is partitioned into three regions and all three must pass:
   - **Small-value region** (`|golden| < S` and `|output| < cancellation boundary`): elements with absolute error `> E` may not exceed `2×` the same-precision reference count (at least 1 allowed).
   - **Cancellation region** (`|output|` and `|golden|` both `< cancellation boundary`, with `|golden| >= S`): elements with relative error `> 10T` follow the same `2×` (min 1) rule.
   - **Normal region** (remaining elements): either `MERE < T` and `MARE < 10T`, or within `5×` the reference's `MARE` and `1.5×` its `MERE`.

Thresholds depend only on the output dtype (no per-operator custom tolerances):

| Output dtype | `T` | `S` (small-value) | `E` (small-value abs err) | Cancellation boundary |
| --- | --- | --- | --- | --- |
| `bf16` | 2⁻⁷ | 2⁻⁸ | 2⁻¹⁶ | 2⁻³ |
| `fp16` | 2⁻¹⁰ | 2⁻¹¹ | 2⁻¹⁶ | 2⁻⁵ |
| `fp32` | 2⁻¹³ | 2⁻¹⁴ | 2⁻³⁰ | 2⁻⁸ |

Additional rules:

- Each case is tested on three synthetic input distributions (`basic`, `outlier`, `boundary`) generated on CPU with fixed seeds so every accelerator receives bit-identical inputs. All three must pass.
- Reference implementations use pure PyTorch only (no vendor libraries or serving-engine kernels) so the golden output never shares code with the implementation under test.
- For matrix-unit reduction operators (e.g., GEMMs), tensor-core accumulation order differs from CPU fp32 accumulation, which can make cancellation-region error several times larger than a CPU reference even for valid kernels. Those operators replace the CPU reference in step 3 with error statistics recorded from a reference card's production path (`etude baseline` -> `operators/<op>/baseline.json`), while steps 1 and 2 still compare against the fp64 golden.
- If the same-precision reference produces non-finite error, the case is marked `error`.

## Performance (`etude bench`)

`etude bench` measures on-device execution time per call, excluding CPU launch overhead:

- **Graph differencing** (default when the backend supports graph capture): Graph A is `U × (reset + call)` and Graph B is `U × reset`, where a reset restores in-place inputs and flushes L2; the two are replayed alternately and `(A - B) / U` is one sample. The flush is in both graphs, so it cancels out, and every timed call starts from a cold L2.
- **Profiler fallback** (when graph capture is unavailable): sums device kernel durations between resets using the profiler. Because the two recipes have systematic differences, `etude report compare` does not compute speed ratios across different timing recipes.

Every timed case runs post-timing integrity checks:

- The timed path must match the eager/direct call output.
- Perturbing inputs must change the output.
- Measured latency cannot be faster than the physical roofline lower bound or a single kernel launch floor.
- `etude_setup` runs with zeroed activations to prevent precomputing input-dependent results.
- Passing `--controls` runs additional negative controls (the reference implementation and a cached-output stub).

## Roofline Efficiency & Cross-Chip Decomposition

Using peaks measured by `etude spec`, each `(case, card)` pair is classified as compute-bound, bandwidth-bound, or launch-bound from its FLOPs and memory traffic, and efficiency is reported against the limiting resource (`theoretical_min_time / measured_time`). Launch-bound cases do not report an efficiency number.

When comparing two cards bound by the same resource, `etude report compare` decomposes the latency ratio:

```text
time ratio = spec ratio × efficiency ratio
```

- `spec ratio` reflects the difference in measured hardware peaks between the two cards.
- `efficiency ratio` reflects how much of each card's peak the respective kernel achieves.

`etude` deliberately does not aggregate different operators, stages, or bottlenecks into a single composite score, and never compares latency for cases that failed precision verification.

## Reproducibility & Publish Gate (`--public`)

Every JSONL record includes the `etude` version, environment snapshot (driver, PyTorch, loaded packages), device exclusivity evidence, telemetry summary, and SHA-256 hashes of the harness, operator definition, shape set, and implementation file.

Running `etude report html --public` strips host-specific metadata and refuses to generate a report if any of the following fail:

1. The hardware model is listed in `publishable_hardware.toml`.
2. Shapes come from the repository's public shape set.
3. The implementation lives in the repository (reproducible by others).
4. Container runs specify `ETUDE_CONTAINER_IMAGE`.
5. Exclusivity checks confirm no other compute process shared the device during measurement.
