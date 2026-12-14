# Architecture

[English](architecture.md) | [中文](architecture_zh.md)

## Module Layers

*(Diagram labels are currently in Chinese; the SVG files contain embedded draw.io sources.)*

![Module layers: inputs, dispatch, measurement, JSONL, reports](../assets/architecture.drawio.svg)

A run flows through five layers:

1. **Definitions (`operators/`, `impls/`)**: Plain Python/TOML/JSON files describing operators, reference implementations, shape sets, and implementations under test. Adding an operator or implementation requires no changes to `src/maestro_etude/`.
2. **CLI & Dispatch (`cli.py`)**: Resolves operators and available GPUs, splits work into shares, and runs each share in an isolated worker subprocess.
3. **Measurement (`session.py`, `spec.py`, `precision.py`, `perf.py`, `backends/`)**: Each worker opens a single `Session` that records pre/post device process lists (exclusivity), samples telemetry, and attaches provenance metadata. All device-specific calls go through `backends/` (device handles, timing events, graph capture, telemetry, process queries). Adding a hardware vendor means adding one module under `backends/`.
4. **JSONL contract (`schema/result.schema.json`)**: The sole interface between measurement and reporting. Records are self-contained with versions, environment snapshots, and file hashes.
5. **Reporting (`roofline.py`, `report/`)**: Has no PyTorch dependency. Computes roofline bottlenecks/efficiencies, renders single-card and comparison HTML reports, and enforces `--public` publish checks.

## Multi-GPU Parallel Dispatch

`etude compare` and `etude bench` accept multiple operators and use all idle cards by default. A single operator on a single card runs directly in the current process; otherwise work is dispatched across worker subprocesses:

![Parallel dispatch for compare and bench](../assets/dispatch.drawio.svg)

1. **Card discovery**: The parent probes available cards in a separate child process and skips any card with active compute processes (`--devices` or `--device` overrides selection).
2. **Splitting**: If `len(operators) >= len(cards)`, each operator forms one share. If there are fewer operators than cards, each operator's cases are dealt round-robin into `ceil(cards / operators)` shares.
3. **Scheduling**: Idle cards sit in a queue, running up to `min(cards, shares)` worker subprocesses concurrently.
4. **Execution**: Each worker runs a full measurement session on one card, writing to a shard file. CPU thread counts are split across concurrent workers (since fp64 golden references run on CPU), and console output is prefixed with the card index.
5. **Merging**: Completed shard files are merged into `--out` in operator order. For `bench`, launch floors across cards are compared at the end and flagged if they diverge beyond the spread limit (`10%`).

### Design Notes

- **Process isolation per share**: Device faults (e.g., illegal memory access) poison a CUDA context until process exit. Isolating each share in a subprocess ensures one crash only loses its own shard.
- **Parent never initializes a device**: Probing runs in a child process so the parent never shows up in a worker's pre-measurement device process list.
- **Inherited import path**: Workers inherit the parent's `sys.path`, loading the exact same `etude` checkout and packages.
- **Graceful interruption**: On `SIGINT`, no new shares are started, active workers terminate, and already finished shards are still merged into `--out`.
- **Card variance**: Shares are assigned dynamically to whichever card is free (every record logs its card). Because microsecond-scale kernels are sensitive to per-card variance, results intended for tight comparison are best measured on the same card.
