"""`etude doctor`: can etude measure here, and which implementations load here.

The checks a measurement relies on, run once on their own through the same code the
measurement uses, so a new machine or image is diagnosed before anything is measured:
the device and the backend that recognizes it, timing events, graph capture that follows
its inputs, the process list behind the exclusivity evidence, telemetry, and whether each
implementation imports.

It writes nothing. Exit status 1 when etude cannot measure here (no backend recognizes the
device, or a check the measurement depends on fails); implementations that do not load are
reported but do not fail it, since one machine need not run every vendor's. By default
only impls/portable/ and the detected backend's own are tried.
"""

from __future__ import annotations

import os
import pathlib
import platform
import sys
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch

from maestro_etude import EtudeError, __version__, repo_root
from maestro_etude.backends import detect_backend
from maestro_etude.backends.base import Backend
from maestro_etude.impls import load_impl, platform_impls
from maestro_etude.recipes import choose_recipe
from maestro_etude.session import check_device_indexes

OK, FAIL, NOTE = "ok  ", "FAIL", "--  "


def run(
    device_index: int = 0,
    impl_paths: Sequence[str | pathlib.Path] | None = None,
    *,
    candidates: Sequence[Backend] | None = None,
    out: Callable[[str], Any] = print,
) -> int:
    failed = False

    def row(mark: str, item: str, detail: str) -> None:
        nonlocal failed
        failed |= mark == FAIL
        out(f"{mark} {item:<16} {detail}")

    row(NOTE, "etude", f"{__version__} at {repo_root()}")
    row(NOTE, "python", f"{platform.python_version()} ({sys.executable})")
    build = ", ".join(
        f"{k} {v}" for k, v in (("cuda", torch.version.cuda), ("hip", torch.version.hip)) if v
    )
    row(NOTE, "torch", f"{torch.__version__}" + (f" ({build})" if build else ""))

    try:
        be = detect_backend(candidates)
    except EtudeError as e:
        row(FAIL, "backend", str(e))
        be = None
    if be is not None:
        row(OK, "backend", be.name)
        _device_checks(be, device_index, row)

    # by default the implementations meant for this hardware; named ones are checked as
    # compare and bench would check them
    paths = (
        list(impl_paths)
        if impl_paths is not None
        else platform_impls(be.name if be is not None else None)
    )
    for p in paths:
        name = _display(p)
        try:
            impl = load_impl(p, backend=be.name if be is not None else None)
        except EtudeError as e:
            row(NOTE, "implementation", f"{name}: {str(e).split(': ', 1)[-1]}")
            continue
        row(OK, "implementation", f"{name}: {impl.name} ({impl.state})")
    return 1 if failed or be is None else 0


def _device_checks(be: Backend, index: int, row: Callable[[str, str, str], None]) -> None:
    try:
        check_device_indexes(be, index, ())
    except EtudeError as e:
        row(FAIL, "device", str(e))
        return
    dev = be.device(index)
    # The measurement reads the exclusivity evidence at this point, before this process
    # holds the device: recognizing the backend must not have opened a context.
    before = be.compute_processes(dev)
    if before is None:
        row(NOTE, "early context", "cannot tell: no process list")
    elif any(p.get("pid") == os.getpid() for p in before):
        row(FAIL, "early context", "recognizing the backend opened a device context")
    else:
        row(OK, "early context", "none: recognizing the backend opened no device context")

    be.set_device(dev)
    info = be.info(dev)
    mem = info.get("memory_bytes")
    row(
        OK,
        "device",
        f"{info.get('name')} (index {index}), driver {info.get('driver_version', 'unknown')}"
        + (f", {mem / 2**30:.0f} GiB" if mem else ""),
    )

    try:
        x = torch.ones(1 << 20, device=dev)
        x.mul_(1)  # the first kernel pays one-time setup; time a warm one
        be.synchronize(dev)
        e0, e1 = be.event(), be.event()
        e0.record()
        x.mul_(2)
        e1.record()
        be.synchronize(dev)
        ms = e0.elapsed_time(e1)
        if not ms >= 0:
            raise RuntimeError(f"elapsed time {ms} ms")
        row(OK, "timing events", f"{ms * 1e3:.1f} us for a 4 MiB multiply")
    except Exception as e:  # noqa: BLE001 - reported, not raised
        row(FAIL, "timing events", f"{type(e).__name__}: {e}")

    try:
        recipe = choose_recipe(be, dev, "auto")
        row(OK, "timing recipe", recipe)
    except Exception as e:  # noqa: BLE001
        row(FAIL, "timing recipe", f"{type(e).__name__}: {e}")
        recipe = None
    if recipe == "graph":
        try:
            src = torch.ones(256, device=dev)
            graph, out = be.capture_graph(lambda: src * 2, dev)
            src.fill_(3)
            graph.replay()
            be.synchronize(dev)
            if not bool((out == 6).all()):
                raise RuntimeError("replay did not follow the changed input")
            row(OK, "graph capture", "replays and follows its inputs")
        except Exception as e:  # noqa: BLE001
            row(FAIL, "graph capture", f"{type(e).__name__}: {e}")

    procs = be.compute_processes(dev)
    if procs is None:
        row(NOTE, "process list", "unavailable: results will carry no exclusivity evidence")
    elif not any(p.get("pid") == os.getpid() for p in procs):
        row(
            NOTE,
            "process list",
            "does not show this process, so it cannot show others either: results will "
            "carry no exclusivity evidence (in a container, share the host PID namespace)",
        )
    else:
        others = [p for p in procs if p.get("pid") != os.getpid()]
        row(OK, "process list", f"{len(others)} other process(es) on this device")

    tel = be.telemetry(dev)
    tel.start()
    t0 = tel.mark()
    time.sleep(1.2)
    t1 = tel.mark()
    tel.stop()
    s = tel.summary(t0, t1)
    if s.get("available"):
        row(OK, "telemetry", f"{s.get('source', 'sampled')}, {s.get('n_samples')} samples in 1.2 s")
    else:
        row(NOTE, "telemetry", f"none: {s.get('reason', 'unavailable')}")


def _display(p: str | pathlib.Path) -> str:
    try:
        return str(pathlib.Path(p).resolve().relative_to(repo_root()))
    except ValueError:
        return str(p)
