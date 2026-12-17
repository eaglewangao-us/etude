# etude

**English** | [中文](README_zh.md)

`etude` is an operator-level benchmark for LLM inference on heterogeneous AI accelerators. End-to-end serving throughput mixes together numerical bugs, hardware spec gaps, and kernel quality; `etude` isolates individual operators from real models (**DeepSeek-V4.1-Flash**, **GLM-5.3**, **GLM-5.3-Flash**, **Kimi K3**) using shapes extracted from official **vLLM** and **SGLang** deployments, and runs the exact same cases across chips.

> [!NOTE]
> Early development release (`0.1`, 10 operators). CLI flags, JSONL schema, and HTML report layouts may still change; every record logs its tool/schema version and reports show their format version in the header.

| Command | Purpose | Output |
| --- | --- | --- |
| `etude spec` | Measure real device peaks (memory bandwidth, per-dtype compute, kernel launch floor) | Measured peaks (`spec.jsonl`) |
| `etude compare` | Verify numerical correctness against CPU `fp64` golden + same-precision reference | Per-case `pass` / `fail` (`precision.jsonl`) |
| `etude bench` | Measure cold-L2 on-device execution time, bottleneck, and roofline efficiency | Per-case latency & efficiency (`perf.jsonl`) |
| `etude report` | Render single-card or cross-card comparison HTML reports *(currently in Chinese)* | Fixed-format HTML |

When comparing cards bound by the same resource, `etude` decomposes latency into **`time ratio = spec ratio × efficiency ratio`** to separate hardware peak differences from kernel utilization. See [docs/methodology.md](docs/methodology.md) for precision thresholds, timing recipes, and integrity checks.

## Quick start

Requirements: Linux with GPU driver, Docker, and NVIDIA Container Toolkit (for NVIDIA GPUs). `etude` itself only needs Python >=3.10 and PyTorch >=2.4; the example below uses the public SGLang image so SGLang kernels can be compared against pure PyTorch.

```bash
git clone https://github.com/eaglewangao-us/etude.git && cd etude

docker run --rm -it --gpus all --ipc=host --pid=host \
  -e ETUDE_CONTAINER_IMAGE=lmsysorg/sglang:v1.0.0 \
  -v "$PWD":/etude -w /etude \
  lmsysorg/sglang:v1.0.0 bash
```

- `--pid=host` lets `etude` verify via host process lists that no other compute process used the GPU during measurement.
- `ETUDE_CONTAINER_IMAGE` records the container image in result provenance (required for `report --public`).

Inside the container, benchmark `rms_norm_bf16` (if you only want a ~6-minute smoke check, run steps 1 and 3's `compare` first):

```bash
# 1. Check device detection, timing support, and loadable implementations
python bin/etude doctor

# 2. Measure hardware peaks (--extended runs a dedicated Triton memory-read kernel)
python bin/etude spec --extended --out results/spec.jsonl

# 3. Pure PyTorch baseline
python bin/etude compare --op rms_norm_bf16 --impl impls/portable/pytorch --device 0 --out results/pytorch/precision.jsonl
python bin/etude bench   --op rms_norm_bf16 --impl impls/portable/pytorch --device 0 --spec results/spec.jsonl --out results/pytorch/perf.jsonl

# 4. SGLang kernel on the same card
python bin/etude compare --op rms_norm_bf16 --impl impls/nvidia/sglang --device 0 --out results/sglang/precision.jsonl
python bin/etude bench   --op rms_norm_bf16 --impl impls/nvidia/sglang --device 0 --spec results/spec.jsonl --out results/sglang/perf.jsonl

# 5. Generate single-card and comparison HTML reports
python bin/etude report html results/sglang/*.jsonl results/spec.jsonl --out results/sglang.html
python bin/etude report compare --ref results/sglang/*.jsonl --vs results/pytorch/*.jsonl --out results/compare.html
```

Example `compare` output on an NVIDIA H20-3e (abridged; `ratio` is the error as a fraction of its limit, and below 1 the case passes outright):

```text
compare rms_norm_bf16 (reduction) on NVIDIA H20-3e: 44 cases x 3 dists, golden=fp64 on cpu, same-precision reference on cpu
  dsv41flash-decode-t1         basic     pass   ratio=0
  dsv41flash-decode-t64        basic     pass   ratio=0.0677
  dsv41flash-prefill-t32768    basic     pass   ratio=0.1
  ...
wrote 132 precision records to results/pytorch/precision.jsonl
```

On an H20-3e, the full sequence takes ~22 minutes (`spec` ~1 min; each `compare`/`bench` ~5 min). `compare` runs a representative subset by default (44 of 128 shapes for `rms_norm_bf16`); pass `--all-cases` to cover every shape. Comparison reports only include cases that passed precision on both sides.

Full example results across all 10 operators on NVIDIA H20-3e (SGLang, vLLM, and PyTorch): [example/result/H20-3e.md](example/result/H20-3e.md) *(in Chinese)*.

## Operators & supported hardware

Every operator includes a portable pure-PyTorch implementation under `impls/portable/pytorch/`.

| Operator | Description | Source models | NVIDIA | Other backends |
| --- | --- | --- | --- | --- |
| `rms_norm_bf16` | RMSNorm | All 4 models | SGLang, vLLM, vLLM (Inductor) | MetaX SGLang, Iluvatar vLLM |
| `gemm_bf16` | Dense BF16 GEMM (prefill / large M) | All 4 models | SGLang, vLLM | MetaX SGLang |
| `skinny_gemm_bf16` | Dense BF16 small-M GEMM (decode) | All 4 models | SGLang, vLLM | MetaX SGLang |
| `gemm_fp8_block128` | FP8 block-quantized GEMM (act 1×128, wt 128×128) | GLM-5.3, GLM-5.3-Flash | SGLang, vLLM | — |
| `gemm_w8a8_int8` | INT8 W8A8 GEMM (per-channel wt, dynamic per-token act) | GLM-5.3 / Flash W8A8 | PyTorch only | MetaX SGLang |
| `fused_moe_fp8_block128` | FP8 block-quantized fused MoE experts (wt 128×128 blocks, dynamic act) | GLM-5.3, GLM-5.3-Flash | SGLang, SGLang (DeepGEMM), vLLM | — |
| `indexer_mqa_logits_fp8` | Sparse-attention indexer scoring (FP8 MQA logits: per-head relu, gate-weighted, -inf outside each row's range) | GLM-5.3, GLM-5.3-Flash | SGLang, vLLM | — |
| `indexer_topk_fp32` | Sparse-attention indexer selection (the `index_topk` highest-scoring keys of each row's range, as offsets into it, `-1` padded) | GLM-5.3, GLM-5.3-Flash | SGLang, vLLM | — |
| `chunk_kda_bf16` | KDA chunked prefill (gated delta rule) | GLM-5.3-Flash, Kimi K3 | SGLang, vLLM | MetaX SGLang |
| `fused_recurrent_kda_bf16` | KDA decode step (conv1d, gating, L2 norm, recurrence, gated RMSNorm) | GLM-5.3-Flash, Kimi K3 | SGLang, vLLM | MetaX SGLang |

Planned next: indexer top-k selection (the other half of the scoring operator above), sparse MLA/MQA, Kimi K3 dense MLA decode, MXFP4 grouped GEMM & fused MoE, decode FP8 small-M & MXFP8 block-32 GEMMs, and TP/EP collectives.

| Vendor | Backend | PyTorch device | Monitor | Status |
| --- | --- | --- | --- | --- |
| NVIDIA | `nvidia` | `cuda` | NVML | Verified on H20-3e |
| MetaX | `metax` | `cuda` (compat) | `mx-smi` | Verified on C500 (MACA 3.10.2, PyTorch 2.10) |
| Iluvatar CoreX | `iluvatar` | `cuda` (compat) | `ixsmi` | Verified on BI-V150 (CoreX 5.0.1 / PyTorch 2.13; CoreX 4.4.4 / PyTorch 2.7.1) |
| Biren / Hygon | — | — | — | Planned |

Backends are auto-detected from device names and isolated under `src/maestro_etude/backends/` (checked by `tests/test_backend_boundary.py`). Non-NVIDIA benchmark results are not stored in this repository.

## Testing your own implementation

An implementation under test is a standalone Python file anywhere on disk:

```python
class Model(nn.Module):  # constructor & forward match operators/<op>/reference.py
    ...


ETUDE_STATE = "native"  # native | emulated | unsupported | shape_adapted
ETUDE_NOTE = "short description of the implementation path"
ETUDE_NAME = "vendor/kernel"  # optional, defaults to filename
ETUDE_COMPUTE_FORMAT = "int8"  # optional: fp32 | tf32 | bf16 | fp16 | fp8 | int8


def etude_setup(model, inputs):  # optional: one-off setup timed outside forward
    ...
```

- `ETUDE_STATE`: `native` (native kernel), `emulated` (higher precision or composite kernels), `unsupported` (cannot run), or `shape_adapted` (runs with padding/alignment changes).
- `ETUDE_COMPUTE_FORMAT`: sets which measured peak (`etude spec`) is used as the roofline denominator when the implementation computes in a different format from the case definition.
- Pass `--impl /path/to/my_impl.py` to `etude compare` / `etude bench`. In-repo implementations live at `impls/<backend|portable>/<stack>/<op>.py`.

## CLI & environment notes

- Run directly via `python bin/etude ...` (no `PYTHONPATH` needed), or install editable with `pip install -e .` to use `etude ...`.
- **Optional dependencies**: `pynvml` (NVIDIA telemetry), `triton` (`spec --extended` read-bandwidth and INT8 probes), `jsonschema` (record validation). Report rendering does not require PyTorch.
- **Multi-operator & multi-GPU**: pass multiple IDs or `@ops.txt` to `--op` with a directory for `--impl`. By default `compare` and `bench` use all idle GPUs; restrict with `--devices 0,2,5`, `--devices 0-3`, or `--device 0`.
- **Useful commands**: `etude list` (list operators), `etude check <op>` (operator acceptance checklist), `etude bench ... --controls` (add negative controls), `etude report html ... --public` (enforce publishability gate).
- `etude` does not manage containers, drivers, or framework installations; run `etude doctor` first on any new environment.

## Documentation & layout

- [docs/methodology.md](docs/methodology.md) — precision thresholds, graph-differencing vs. profiler timing, integrity checks, roofline decomposition, and `--public` checks.
- [docs/architecture.md](docs/architecture.md) — module layers, multi-GPU parallel dispatch, and diagrams.
- [schema/result.schema.json](schema/result.schema.json) — JSONL result record schema.

```text
bin/etude                    CLI entry point
src/maestro_etude/           core measurement, roofline, reporting, and backends/
operators/<op>/              operator.toml, reference.py, inputs.py, shapes.json, shapes.md
operators/deployments.toml   official vLLM / SGLang deployment configs behind the shape sets
impls/<platform>/<stack>/    implementations under test
schema/                      JSON Schema for JSONL results
publishable_hardware.toml    hardware allowlist for `report html --public`
docs/                        methodology and architecture docs
example/result/              sample H20-3e results
tests/                       unit tests
```

## Contributing

PRs for implementations, operators, and hardware backends are welcome. Before opening a PR:

```bash
pip install -e ".[test]"
pytest -q
ruff check . && ruff format --check .
```

- **Adding an operator**: create `operators/<op>/` (`operator.toml`, `reference.py`, `inputs.py`, `shapes.json`, `shapes.md`) and validate with `etude check <op>`.
- **Adding a backend**: add a single module under `src/maestro_etude/backends/<name>.py` defining a `Backend` subclass with `name = "<name>"`. Unverified capabilities should report unsupported rather than falling back silently.
- **Hash stability**: `operators/` and `impls/` are excluded from ruff formatting because their SHA-256 hashes are embedded in result records. If you modify `reference.py` or `inputs.py` for an operator with a `baseline.json`, regenerate the baseline with `etude baseline`.

## References

Design and methodology draw from:

- [cann-bench](https://gitcode.com/cann/cann-bench)
- [MLPerf Inference](https://github.com/mlcommons/inference)
- [RSInfer](https://github.com/open-agent-infra/RSInfer)
- atrex-bench

Vendor adapters build on:

- [MetaX-MACA/sglang](https://github.com/MetaX-MACA/sglang)
- [Deep-Spark/vllm-iluvatar](https://github.com/Deep-Spark/vllm-iluvatar)

## License

[Apache-2.0](LICENSE)
