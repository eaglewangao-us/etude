"""etude command line. Parses arguments and hands off to one layer per command:

    check / list   operators, checklist      operator definitions, no device
    doctor         doctor.run                can etude measure here, which impls load
    spec           spec.run                  what the device delivers (JSONL only)
    compare        precision.run             is it correct
    baseline       baseline.build            the ruler of a matrix-unit operator, no torch
    bench          perf.run                  how fast
    report         report.html               the fixed-format report, no torch needed

Measurement commands run inside a Session (session.py), which owns the device, the
exclusivity evidence, telemetry, provenance and the JSONL output.

Which operators `compare` and `bench` run is the user's choice: `--op` takes one or more,
and any argument can come from a file (`--op @ops.txt`, or `@run.args` for a whole run;
one or more arguments per line, `#` starts a comment).

`compare` and `bench` use every card: all those this process sees that have no other compute
process on them, or the ones `--devices` names (`--device N` for one card). The work is
split so each card has some: with more cards than operators an operator's cases are shared
out among several cards; otherwise an operator takes a card and the next one starts when a
card is free. Each share runs in a process of its own (_spread).
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

from maestro_etude import EtudeError

# ---------------------------------------------------------------- check / list


def cmd_check(args) -> int:
    from maestro_etude.checklist import check_operator

    rows = check_operator(args.op)
    width = max(len(r["item"]) for r in rows)
    bad = 0
    for r in rows:
        mark = {True: "ok  ", False: "FAIL", None: "--  "}[r["ok"]]
        bad += r["ok"] is False
        print(f"{mark} {r['item']:<{width}}  {r['detail']}")
    print(
        f"\n{sum(r['ok'] is True for r in rows)} passed, {bad} failed, "
        f"{sum(r['ok'] is None for r in rows)} need manual review or a device"
    )
    return 1 if bad else 0


def cmd_list(args) -> int:
    from maestro_etude.operators import list_operators

    for op in list_operators():
        m = op.meta
        if args.cls and m.get("precision_class") != args.cls:
            continue
        if args.resource and m.get("dominant_resource") != args.resource:
            continue
        if args.model and args.model not in m.get("models", []):
            continue
        slot = m.get("model_slot") or "-"
        print(
            f"{op.id:<38} {m.get('precision_class'):<10} {m.get('dominant_resource'):<12} "
            f"{slot:<22} {len(op.shapes.cases):>4} shapes  {','.join(m.get('models', []))}"
        )
    return 0


def cmd_doctor(args) -> int:
    from maestro_etude import doctor

    return doctor.run(args.device, args.impl)


# ---------------------------------------------------------------- measurement


def _session(args, peers: list[int] | None = None):
    from maestro_etude.backends import detect_backend
    from maestro_etude.session import Session

    return Session(detect_backend(), args.device, peers or [])


def _operator(args, op_id: str):
    from maestro_etude.operators import load_operator

    try:
        return load_operator(
            op_id, shape_set=pathlib.Path(args.shape_set) if args.shape_set else None
        )
    except (FileNotFoundError, RuntimeError) as e:  # not found, or defined twice
        raise EtudeError(str(e)) from None


def _impl_files(args) -> dict[str, pathlib.Path | None]:
    """Each chosen operator with the file implementing it, checked before anything runs."""
    from maestro_etude.impls import impl_files

    ops = list(dict.fromkeys(args.op))  # in the order given, once each
    if len(ops) > 1 and args.shape_set:
        raise EtudeError("--shape-set is one operator's shape set: give it with one --op")
    files = impl_files(args.impl, ops)
    if len(ops) > 1:
        for op in ops:  # every name, before the first one runs
            _operator(args, op)
    return files


# A child of _spread: the parent's import path, then one share of the work.
_CHILD = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]); "
    "from maestro_etude.cli import run_child; raise SystemExit(run_child(json.loads(sys.argv[2])))"
)
_PROBE = (
    "import json, sys; sys.path[:] = json.loads(sys.argv[1]); "
    "from maestro_etude.cli import probe_cards; print(json.dumps(probe_cards()))"
)


def probe_cards() -> list[dict]:
    """Every card this process sees and how many other compute processes are on it (None
    when the list cannot be read). Run in a process of its own (_visible_cards): the parent
    of a measurement never opens a device."""
    from maestro_etude.backends import detect_backend

    be = detect_backend()
    cards = []
    for i in range(be.device_count()):
        procs = be.compute_processes(be.device(i))
        others = None if procs is None else sum(p.get("pid") != os.getpid() for p in procs)
        cards.append({"index": i, "busy": others})
    return cards


def _visible_cards() -> list[dict]:
    r = subprocess.run(
        [sys.executable, "-c", _PROBE, json.dumps(sys.path)], capture_output=True, text=True
    )
    if r.returncode:
        why = (r.stderr.strip().splitlines() or ["no output"])[-1]
        raise EtudeError(f"cannot list the devices: {why}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def _parse_cards(text: str) -> list[int]:
    """`0,2,5`, `0-3` or a mix: the indexes, once each, in the order given."""
    cards: list[int] = []
    try:
        for part in filter(None, (p.strip() for p in text.split(","))):
            lo, dash, hi = part.partition("-")
            cards += range(int(lo), int(hi if dash else lo) + 1)
    except ValueError:
        cards = []
    if not cards or min(cards) < 0:
        raise EtudeError(f"--devices takes all, or indexes such as 0,2,5 or 0-3; got {text!r}")
    return list(dict.fromkeys(cards))


def _cards(args) -> list[int]:
    """The cards of this run: the one `--device` names, those `--devices` names, or every
    visible card with no other compute process on it. Cards whose process list cannot be
    read are used, and said so: their records will carry no exclusivity evidence."""
    if args.device is not None and args.devices:
        raise EtudeError("give --device (one card) or --devices (several), not both")
    if args.device is not None:
        return [args.device]  # checked by the session, before anything runs
    named = _parse_cards(args.devices) if args.devices and args.devices != "all" else None
    seen = {c["index"]: c["busy"] for c in _visible_cards()}
    if named is not None:
        beyond = [c for c in named if c not in seen]
        if beyond:
            raise EtudeError(
                f"--devices names {beyond}, but this process sees {len(seen)} card(s), "
                f"indexes 0 to {len(seen) - 1}"
            )
    unknown = [c for c in named or sorted(seen) if seen[c] is None]
    if unknown:
        print(
            f"cannot read the process list of cards {unknown}: using them, without "
            "exclusivity evidence",
            flush=True,
        )
    if named is not None:
        busy = [c for c in named if seen[c]]
        if busy:  # named: measured anyway, and the records say so
            print(f"cards {busy} have other compute processes on them", flush=True)
        return named
    busy = [c for c in sorted(seen) if seen[c]]
    idle = [c for c in sorted(seen) if not seen[c]]
    if busy:
        print(f"not using cards {busy}: other compute processes are on them", flush=True)
    if not idle:
        raise EtudeError(
            "no card to use: every visible card has other compute processes on it, or none is "
            "visible; to measure on busy cards anyway, name them with --devices"
        )
    return idle


def _jobs(args, files: dict[str, pathlib.Path | None], n_cards: int) -> list[dict]:
    """What each child measures. With at least as many operators as cards, an operator
    each. With fewer, each operator's cases are shared out so that every card has work:
    ceil(cards / operators) shares, the cases dealt round-robin."""
    from maestro_etude.operators import select_cases, select_precision_cases

    shares = -(-n_cards // len(files))
    jobs = []
    for op_id, f in files.items():
        job = {"op": [op_id], "impl": str(f) if f is not None else None}
        if shares == 1:
            jobs.append(job | {"label": op_id})
            continue
        op = _operator(args, op_id)
        cases = (
            select_precision_cases(op, args.cases, all_cases=args.all_cases)
            if args.cmd == "compare"
            else select_cases(op, args.cases)
        )
        ids = [glob.escape(c["id"]) for c in cases]
        n = max(1, min(shares, len(ids)))
        for i in range(n):
            share = {"cases": ids[i::n], "all_cases": False} if n > 1 else {}
            jobs.append(job | share | {"label": f"{op_id} {i + 1}/{n}" if n > 1 else op_id})
    return jobs


def _cpus() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:  # not on this platform
        return os.cpu_count() or 1


def _spread(args, files: dict[str, pathlib.Path | None], cards: list[int]) -> int:
    """Run the command over the cards: one child per share of the work (_jobs), each on one
    card, a new one starting whenever a card is free; their records go to --out in the order
    of the operators, whatever order they finished in.

    A process per share: a kernel that faults leaves the device context unusable for the
    rest of the process (every later case would report an error that is not its own), and a
    crash takes only its share with it. The CUDA Runtime API says so of an illegal address
    and the like: "To continue using CUDA, the process must be terminated and relaunched."
    Each child is a whole measurement session of its
    own: device, exclusivity evidence, telemetry, run id. The parent never opens the device,
    so the children's exclusivity evidence does not see it. Children get the parent's import
    path, so they load the same etude and the same packages, whatever started the parent.

    Cards are not assumed to be pinned to shares: which card measures what can differ from
    run to run. Every record names its card, and `bench` ends by comparing the cards'
    launch floors.
    """
    jobs = _jobs(args, files, len(cards))
    out = pathlib.Path(args.out)
    # named for this parent process: share files an earlier, interrupted run left behind
    # are never taken for this run's
    parts = [out.with_name(f"{out.name}.part.{os.getpid()}.{j:03d}") for j in range(len(jobs))]
    at_once = min(len(cards), len(jobs))
    free: queue.Queue[int] = queue.Queue()
    for c in cards:
        free.put(c)
    stop = threading.Event()  # interrupted: start no further share
    codes: list[int | None] = [None] * len(jobs)

    def run(j: int) -> None:
        card = free.get()
        try:
            if stop.is_set():  # checked with the card in hand: nothing starts after a stop
                return
            child = {k: v for k, v in vars(args).items() if k != "fn"}
            child |= {k: v for k, v in jobs[j].items() if k != "label"}
            child |= {"device": card, "devices": None, "out": str(parts[j])}
            if at_once > 1:  # share the CPU and tell the interleaved lines apart
                child |= {"threads": max(1, _cpus() // at_once), "tag": f"card {card}"}
            print(f"[{j + 1}/{len(jobs)}] {args.cmd} {jobs[j]['label']} on card {card}", flush=True)
            argv = [sys.executable, "-c", _CHILD, json.dumps(sys.path), json.dumps(child)]
            codes[j] = _child_process(argv)
        except BaseException:
            stop.set()
            raise
        finally:
            free.put(card)

    pool = ThreadPoolExecutor(max_workers=at_once)
    finished = False
    try:
        for f in [pool.submit(run, j) for j in range(len(jobs))]:
            f.result()
        finished = True
    finally:
        # on an interrupt: queued shares are dropped, running ones end with the interrupt,
        # and whatever the finished ones measured is kept
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        perf, dropped = _merge(parts, out)
        if not finished:
            print(f"interrupted: the finished runs' records are in {args.out}", file=sys.stderr)
    failed = [
        f"{job['label']} ({f'signal {-rc}' if rc < 0 else f'exit {rc}'})"
        for job, rc in zip(jobs, codes)
        if rc
    ]
    print(
        f"{len(jobs) - len(failed)} of {len(jobs)} runs done on {at_once} card(s), "
        f"records in {args.out}",
        flush=True,
    )
    if failed:
        print(f"failed: {', '.join(failed)}", file=sys.stderr)
    if dropped:
        print(f"dropped {dropped} incomplete line(s) from the runs' files", file=sys.stderr)
    if args.cmd == "bench" and at_once > 1:
        _report_cards(perf)
    return 1 if failed or dropped else 0


def _merge(parts: list[pathlib.Path], out: pathlib.Path) -> tuple[list[dict], int]:
    """Append the shares' records to out, in the order of the shares, and remove their
    files. Returns what _report_cards needs of this run's perf records, and how many lines
    were dropped because they were not whole records (a child ended while writing)."""
    out.parent.mkdir(parents=True, exist_ok=True)
    perf: list[dict] = []
    dropped = 0
    with out.open("a", encoding="utf-8") as f:
        for part in parts:
            if not part.exists():
                continue
            for line in part.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    dropped += 1
                    continue
                f.write(line + "\n")
                if rec.get("kind") == "perf":
                    floor = (rec.get("roofline") or {}).get("launch_floor_us")
                    perf.append(
                        {
                            "kind": "perf",
                            "device": rec.get("device"),
                            "roofline": {"launch_floor_us": floor},
                        }
                    )
            part.unlink()
    return perf, dropped


def _report_cards(records: list[dict]) -> None:
    """After a run over several cards: each card's launch floor, and a warning when they
    differ. The run assumes the cards are alike; this is where it shows when they are not.
    Only this run's records: --out may hold earlier runs too."""
    from maestro_etude.results import CARD_SPREAD_LIMIT, card_floors

    floors = card_floors(records)
    if len(floors) < 2:
        return
    print(
        "launch floor per card: " + ", ".join(f"{c['card']} {c['floor_us']:.3f} us" for c in floors)
    )
    lo, hi = min(c["floor_us"] for c in floors), max(c["floor_us"] for c in floors)
    if hi / lo - 1 > CARD_SPREAD_LIMIT:
        print(
            f"warning: the cards' launch floors differ by {100 * (hi / lo - 1):.0f}%: results of "
            "cases that take a few microseconds depend on the card they ran on",
            file=sys.stderr,
        )


def _child_process(argv: list[str]) -> int:
    """Run one child to its end: its exit code, negative for the signal that ended it."""
    return subprocess.run(argv).returncode


class _Tagged:
    """stdout with a tag before every line, for children whose lines interleave. A line is
    passed on whole, in one write, once its newline arrives: print() writes the text and
    the newline separately, and on an unbuffered stream another child's line could land in
    between. Everything else (isatty, encoding, fileno) is the stream's own."""

    def __init__(self, stream, tag: str) -> None:
        self.stream, self.tag, self.pending = stream, tag, ""

    def write(self, text: str) -> int:
        *lines, self.pending = (self.pending + text).split("\n")
        if lines:
            self.stream.write("".join(f"{self.tag}{line}\n" for line in lines))
        return len(text)

    def flush(self) -> None:  # a partial line waits for its end
        self.stream.flush()

    def close_line(self) -> None:
        """At the end: what is left of a last line without its newline."""
        if self.pending:
            self.stream.write(f"{self.tag}{self.pending}\n")
            self.pending = ""
        self.stream.flush()

    def __getattr__(self, name: str):
        return getattr(self.stream, name)


def run_child(d: dict) -> int:
    """One share of _spread, in its own process: the parent's parsed arguments, the card,
    and optionally how many CPU threads it may use and a tag for its output."""
    tag, threads = d.pop("tag", None), d.pop("threads", None)
    if threads:  # before PyTorch loads: the golden runs on the CPU, the shares side by side
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            try:
                have = int(os.environ.get(var, ""))
            except ValueError:
                have = 0
            # a smaller value someone set stays; a larger one, an image's say, is cut down
            os.environ[var] = str(min(have, threads) if have > 0 else threads)
    args = argparse.Namespace(**d)
    args.fn = {"compare": cmd_compare, "bench": cmd_bench}[args.cmd]
    if not tag:
        return _run(args)
    stdout = sys.stdout
    sys.stdout = tagged = _Tagged(stdout, f"[{tag}] ")
    try:
        return _run(args)
    finally:
        tagged.close_line()
        sys.stdout = stdout


def cmd_spec(args) -> int:
    from maestro_etude import spec

    with _session(args, [args.peer] if args.peer is not None else []) as s:
        spec.run(
            s,
            items=args.items,
            extended=args.extended,
            generic_kernels=args.generic_kernels,
            cooldown_s=args.cooldown,
        )
    print(f"wrote {s.write(args.out)} spec records to {args.out}")
    return 0


def _plans(args, files: dict[str, pathlib.Path | None]) -> dict[str, dict]:
    """What this command sets out to measure of each operator (results.plan_of), decided
    before the work is shared over cards and handed to every share: a share that never
    comes back is still counted in what was planned."""
    from maestro_etude.operators import DISTRIBUTIONS, select_cases, select_precision_cases
    from maestro_etude.results import plan_of

    plans = {}
    for op_id in files:
        op = _operator(args, op_id)
        if args.cmd == "compare":
            cases = select_precision_cases(op, args.cases, all_cases=args.all_cases)
            dists = DISTRIBUTIONS if args.dist == "all" else (args.dist,)
            plans[op_id] = plan_of((c["id"] for c in cases), dists)
        else:
            plans[op_id] = plan_of(c["id"] for c in select_cases(op, args.cases))
    return plans


def cmd_compare(args) -> int:
    from maestro_etude import precision
    from maestro_etude.impls import load_impl
    from maestro_etude.operators import DISTRIBUTIONS, select_precision_cases

    files = _impl_files(args)
    cards = _cards(args)
    if getattr(args, "plans", None) is None:  # a share gets its parent's
        args.plans = _plans(args, files)
    if len(files) > 1 or len(cards) > 1:
        return _spread(args, files, cards)
    args.device = cards[0]
    ((op_id, impl_file),) = files.items()
    with _session(args) as s:
        op = _operator(args, op_id)
        precision.run(
            s,
            op,
            load_impl(impl_file, backend=s.backend.name),
            select_precision_cases(op, args.cases, all_cases=args.all_cases),
            DISTRIBUTIONS if args.dist == "all" else (args.dist,),
            plan=args.plans.get(op_id),
        )
    print(f"wrote {s.write(args.out)} precision records to {args.out}")
    return 0


def cmd_bench(args) -> int:
    from maestro_etude import perf, roofline
    from maestro_etude.impls import load_impl, negative_control, reference_impl
    from maestro_etude.results import read_jsonl

    files = _impl_files(args)
    cards = _cards(args)
    if getattr(args, "plans", None) is None:  # a share gets its parent's
        args.plans = _plans(args, files)
    if len(files) > 1 or len(cards) > 1:
        return _spread(args, files, cards)
    args.device = cards[0]
    ((op_id, impl_file),) = files.items()
    with _session(args) as s:
        op = _operator(args, op_id)
        peaks, sources = (
            roofline.measured_peaks(read_jsonl([args.spec]), s.info["model"])
            if args.spec
            else ({}, {})
        )
        impls = [load_impl(impl_file, backend=s.backend.name)] if impl_file else []
        if args.controls:
            impls += [reference_impl(op), negative_control(op)]
        perf.run(
            s,
            op,
            impls,
            case_patterns=args.cases,
            peaks=peaks,
            peak_sources=sources,
            config=perf.BenchConfig(
                samples=args.samples,
                rounds=args.rounds,
                cooldown_s=args.cooldown,
                host_samples=args.host_samples,
                control_cases=args.control_cases,
                recipe=args.recipe,
            ),
            plan=args.plans.get(op_id),
        )
    print(f"wrote {s.write(args.out)} perf records to {args.out}")
    return 0


# ---------------------------------------------------------------- baseline ruler


def cmd_baseline(args) -> int:
    from maestro_etude import baseline as bl
    from maestro_etude.operators import DISTRIBUTIONS, case_seed, select_precision_cases
    from maestro_etude.results import read_jsonl

    try:
        ruler = bl.build(read_jsonl(args.records))
    except (ValueError, KeyError) as e:
        raise EtudeError(f"cannot build a baseline: {e}") from None
    op = _operator(args, ruler["operator"])
    probs = bl.header_problems(ruler, op)
    if probs:
        raise EtudeError(probs[0])
    missing = [
        bl.key(c["id"], d)
        for c in select_precision_cases(op, None)
        for d in DISTRIBUTIONS
        if bl.lookup(ruler, c, d, case_seed(op.id, c["id"], d))[0] is None
    ]
    out = pathlib.Path(args.out or op.path / bl.FILE)
    out.write_text(bl.dumps(ruler), encoding="utf-8")
    d = bl.describe(ruler)
    print(
        f"wrote {out}: {len(ruler['entries'])} entries, {d['impl']} on {d['device']} "
        f"(torch {d['torch']})"
    )
    if missing:
        print(f"warning: {len(missing)} default precision case(s) not covered, e.g. {missing[0]}")
    return 0


# ---------------------------------------------------------------- report


def cmd_report_html(args) -> int:
    from maestro_etude.report.html import build_report

    return _write_report(args, lambda: build_report(args.results, public=args.public))


def cmd_report_compare(args) -> int:
    from maestro_etude.report.compare import build_compare

    return _write_report(args, lambda: build_compare(args.ref, args.vs, public=args.public))


def _write_report(args, build) -> int:
    from maestro_etude.report.public import Unpublishable

    try:
        html, notes = build()
    except Unpublishable as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except ValueError as e:  # unreadable or ambiguous input
        print(f"cannot build the report: {e}", file=sys.stderr)
        return 2
    pathlib.Path(args.out).write_text(html, encoding="utf-8")
    for n in notes:
        print(n)
    print(f"wrote {args.out}")
    return 0


# ---------------------------------------------------------------- parser


def _arg_line(line: str) -> list[str]:
    """One line of an @file: its arguments, split at whitespace; # starts a comment."""
    return line.split("#", 1)[0].split()


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="etude", fromfile_prefix_chars="@")
    p.convert_arg_line_to_args = _arg_line  # type: ignore[method-assign]
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("check", help="operator self-check (acceptance checklist)")
    s.add_argument("op")
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("list", help="list operators")
    s.add_argument("--class", dest="cls")
    s.add_argument("--resource")
    s.add_argument("--model")
    s.set_defaults(fn=cmd_list)

    def device_args(s):
        s.add_argument(
            "--device", type=int, default=0, help="index among the devices this process sees"
        )

    def cards_args(s):
        s.add_argument(
            "--device", type=int, help="one card: its index among the devices this process sees"
        )
        s.add_argument(
            "--devices",
            help="cards to spread the work over: all (the default: every visible card with no "
            "other compute process on it), or indexes such as 0,2,5 or 0-3",
        )

    s = sub.add_parser("doctor", help="can etude measure here, and which implementations load")
    device_args(s)
    s.add_argument(
        "--impl",
        nargs="*",
        help="implementation files (default: impls/portable/ and the detected backend's own)",
    )
    s.set_defaults(fn=cmd_doctor)

    s = sub.add_parser("spec", help="hardware spec probes (pure PyTorch by default)")
    device_args(s)
    s.add_argument("--peer", type=int, help="second device for peer-to-peer copy")
    s.add_argument("--items", nargs="*")
    s.add_argument(
        "--extended",
        action="store_true",
        help="also run dedicated Triton hbm_read / l2_read kernels",
    )
    s.add_argument(
        "--generic-kernels",
        action="store_true",
        help="vendor-neutral Triton settings (with --extended)",
    )
    s.add_argument("--cooldown", type=float, default=1.0)
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_spec)

    s = sub.add_parser("compare", help="precision PASS/FAIL check of one implementation")
    cards_args(s)
    s.add_argument(
        "--op",
        nargs="+",
        required=True,
        help="one or more operator ids, or @file with one per line: the operators to run, "
        "each in its own process when there are several",
    )
    s.add_argument(
        "--impl",
        required=True,
        help="the implementation file, or a directory with one <operator>.py per operator "
        "(such as impls/nvidia/sglang)",
    )
    s.add_argument("--dist", default="all", choices=["all", "basic", "outlier", "boundary"])
    s.add_argument("--cases", nargs="*")
    s.add_argument(
        "--all-cases",
        action="store_true",
        help="run all shapes instead of the representative precision subset",
    )
    s.add_argument("--shape-set")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_compare)

    s = sub.add_parser(
        "baseline",
        help="build an operator's baseline ruler from etude compare records of the baseline "
        "implementation on the baseline card",
    )
    s.add_argument("records", nargs="+", help="precision JSONL of one etude compare run")
    s.add_argument("--out", help="where to write it (default operators/<op>/baseline.json)")
    s.add_argument("--shape-set")
    s.set_defaults(fn=cmd_baseline)

    s = sub.add_parser("bench", help="performance measurement of one implementation")
    cards_args(s)
    s.add_argument(
        "--op",
        nargs="+",
        required=True,
        help="one or more operator ids, or @file with one per line: the operators to run, "
        "each in its own process when there are several",
    )
    s.add_argument(
        "--impl",
        help="the implementation file, or a directory with one <operator>.py per operator "
        "(such as impls/nvidia/sglang)",
    )
    s.add_argument("--spec", help="spec JSONL of this device (optional; enables SOL attainment)")
    s.add_argument(
        "--controls",
        action="store_true",
        help="also run reference + cached-output negative control",
    )
    s.add_argument("--control-cases", type=int, default=3)
    s.add_argument("--cases", nargs="*")
    s.add_argument("--shape-set")
    s.add_argument("--samples", type=int, default=20, help="samples per round")
    s.add_argument("--rounds", type=int, default=3)
    s.add_argument("--cooldown", type=float, default=0.5)
    s.add_argument("--host-samples", type=int, default=30)
    s.add_argument("--recipe", choices=("auto", "graph", "profiler"), default="auto")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("report", help="generate the fixed-format HTML report")
    rs = s.add_subparsers(dest="fmt", required=True)
    h = rs.add_parser("html")
    h.add_argument("results", nargs="+", help="JSONL of one card running one code path")
    h.add_argument("--public", action="store_true")
    h.add_argument("--out", required=True)
    h.set_defaults(fn=cmd_report_html)
    c = rs.add_parser(
        "compare", help="set results side by side: every --vs result against the --ref one"
    )
    c.add_argument("--ref", nargs="+", required=True, help="JSONL of the reference result")
    c.add_argument(
        "--vs",
        nargs="+",
        action="append",
        required=True,
        help="JSONL of one result to compare with the reference; repeat for more",
    )
    c.add_argument("--public", action="store_true")
    c.add_argument("--out", required=True)
    c.set_defaults(fn=cmd_report_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    return _run(parser().parse_args(argv))


def _run(args) -> int:
    try:
        return int(args.fn(args) or 0)
    except EtudeError as e:
        raise SystemExit(str(e)) from None
