"""Which operators compare and bench run is the user's choice: one or more with --op, from
a file with @, an implementation file or a code-path directory with --impl. Several
operators run one per process, and the work is spread over the cards; here the child
processes run in-process on the CPU fake, one at a time."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading

import pytest

torch = pytest.importorskip("torch")

from fakes import CpuBackend  # noqa: E402
from maestro_etude import cli, repo_root  # noqa: E402
from maestro_etude.results import read_jsonl  # noqa: E402
from maestro_etude.session import Session  # noqa: E402

OPS = ("rms_norm_bf16", "rms_norm2_bf16")
PAYLOADS: list[dict] = []  # what each child of the current test was handed
FAST = ["--cases", "glm53flash-decode-t1"]


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout with two operators (rms_norm_bf16 and a copy of it), a directory with an
    implementation of each, and children that run in this process on the CPU fake."""
    root = tmp_path / "root"
    shutil.copytree(repo_root() / "schema", root / "schema")
    kernels = tmp_path / "kernels"
    kernels.mkdir()
    for op in OPS:
        shutil.copytree(
            repo_root() / "operators" / "rms_norm_bf16",
            root / "operators" / op,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copy(
            repo_root() / "impls" / "portable" / "pytorch" / "rms_norm_bf16.py",
            kernels / f"{op}.py",
        )
    monkeypatch.setenv("ETUDE_ROOT", str(root))
    monkeypatch.setattr(cli, "_session", lambda args, peers=None: Session(CpuBackend()))
    monkeypatch.setattr(cli, "_visible_cards", lambda: [{"index": 0, "busy": 0}])
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        monkeypatch.setenv(var, "1")  # children run in this process: their limits must not leak
    children = []
    one_at_a_time = threading.Lock()  # real children are processes; these share this one

    def child_in_process(argv):
        assert argv[:2] == [sys.executable, "-c"] and json.loads(argv[3]) == sys.path
        payload = json.loads(argv[4])
        with one_at_a_time:
            children.append(payload["op"])
            PAYLOADS.append(dict(payload))
            return cli.run_child(payload)

    monkeypatch.setattr(cli, "_child_process", child_in_process)
    PAYLOADS.clear()
    return tmp_path, kernels, children


def test_the_operators_chosen_in_a_file_run_one_process_each(checkout):
    tmp, kernels, children = checkout
    ops = tmp / "ops.txt"
    ops.write_text("# the operators of this run\nrms_norm2_bf16\n\nrms_norm_bf16  # and this\n")
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", f"@{ops}", "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, *FAST, "--out", str(out)]) == 0
    assert children == [["rms_norm2_bf16"], ["rms_norm_bf16"]]  # in the order chosen
    recs = read_jsonl([out])
    assert [r["operator"]["id"] for r in recs] == ["rms_norm2_bf16", "rms_norm_bf16"]
    assert {r["impl"]["stack"] for r in recs} == {"kernels"}
    assert len({r["run_id"] for r in recs}) == 2  # a session each


def test_bench_runs_the_chosen_operators_too(checkout):
    tmp, kernels, children = checkout
    out = tmp / "b.jsonl"
    argv = ["bench", "--op", *OPS, "--impl", str(kernels), "--samples", "2", "--rounds", "1"]
    assert (
        cli.main([*argv, "--cooldown", "0", "--host-samples", "2", *FAST, "--out", str(out)]) == 0
    )
    assert [r["operator"]["id"] for r in read_jsonl([out])] == list(OPS)


def test_one_operator_runs_in_this_process(checkout):
    tmp, kernels, children = checkout
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, *FAST, "--out", str(out)]) == 0
    assert children == [] and len(read_jsonl([out])) == 1


def test_a_failed_operator_does_not_stop_the_others(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    run = cli._child_process

    def first_crashes(argv):
        return -11 if json.loads(argv[4])["op"] == ["rms_norm_bf16"] else run(argv)

    monkeypatch.setattr(cli, "_child_process", first_crashes)
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", *OPS, "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, *FAST, "--out", str(out)]) == 1
    assert "failed: rms_norm_bf16 (signal 11)" in capsys.readouterr().err
    assert [r["operator"]["id"] for r in read_jsonl([out])] == ["rms_norm2_bf16"]


@pytest.mark.parametrize(
    "argv,needle",
    [
        (["--op", "rms_norm_bf16", "no_such_bf16"], "no implementation of no_such_bf16"),
        (["--op", *OPS, "--shape-set", "s.json"], "one operator's shape set"),
    ],
)
def test_what_cannot_run_is_refused_before_anything_runs(checkout, argv, needle):
    tmp, kernels, children = checkout
    with pytest.raises(SystemExit, match=needle):
        cli.main(["compare", *argv, "--impl", str(kernels), "--out", str(tmp / "p.jsonl")])
    assert children == []


def test_an_unknown_operator_and_one_file_for_several_are_refused(checkout):
    tmp, kernels, children = checkout
    (kernels / "no_such_bf16.py").write_text("")
    out = ["--out", str(tmp / "p.jsonl")]
    with pytest.raises(SystemExit, match="operator 'no_such_bf16' not found"):
        cli.main(["compare", "--op", "rms_norm_bf16", "no_such_bf16", "--impl", str(kernels), *out])
    with pytest.raises(SystemExit, match="one file, for one operator"):
        cli.main(["compare", "--op", *OPS, "--impl", str(kernels / "rms_norm_bf16.py"), *out])
    assert children == []


# ---------------------------------------------------------------- several cards


def _cards(n, busy=()):
    return lambda: [{"index": i, "busy": 2 if i in busy else 0} for i in range(n)]


def test_one_operators_cases_are_shared_out_over_the_cards(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(4))
    out = tmp / "b.jsonl"
    argv = ["bench", "--op", "rms_norm_bf16", "--impl", str(kernels), "--samples", "2"]
    argv += ["--rounds", "1", "--cooldown", "0", "--host-samples", "2"]
    cases = ["glm53flash-decode-t1", "glm53flash-decode-t4", "glm53flash-decode-t6"]
    assert cli.main([*argv, "--cases", *cases, "--out", str(out)]) == 0
    # three cases over four cards: a share per case, each on a card of its own
    assert len(PAYLOADS) == 3 and sorted(c for p in PAYLOADS for c in p["cases"]) == cases
    assert all(len(p["cases"]) == 1 and p["devices"] is None for p in PAYLOADS)
    assert len({p["device"] for p in PAYLOADS}) == 3 and {p["device"] for p in PAYLOADS} <= {
        0,
        1,
        2,
        3,
    }
    assert all(p["tag"] == f"card {p['device']}" and p["threads"] >= 1 for p in PAYLOADS)
    recs = read_jsonl([out])
    assert sorted(r["case"]["id"] for r in recs) == cases  # every case once
    assert len({r["run_id"] for r in recs}) == 3  # a session each
    assert not list(tmp.glob("b.jsonl.part*"))  # the shares are merged and gone
    stdout = capsys.readouterr().out
    assert "3 of 3 runs done on 3 card(s)" in stdout and "[card " in stdout  # 3 cases, 3 cards


@pytest.mark.parametrize(
    "ops,cards,shares",
    [
        (1, 8, [8]),  # one operator: a share per card
        (2, 8, [4, 4]),
        (3, 8, [3, 3, 3]),  # nine shares for eight cards: none idle at the start
        (2, 2, [1, 1]),  # as many operators as cards: an operator each, cases not split
        (2, 1, [1, 1]),
    ],
)
def test_every_card_gets_work_whatever_the_number_of_operators(checkout, ops, cards, shares):
    import argparse
    import pathlib

    names = (list(OPS) + ["rms_norm_bf16"])[:ops] if ops <= 2 else None
    files = (
        {n: pathlib.Path("x.py") for n in names}
        if names
        else {f"rms_norm_bf16#{i}": pathlib.Path("x.py") for i in range(ops)}
    )
    args = argparse.Namespace(cmd="bench", cases=None, all_cases=False, shape_set=None)
    if names is None:  # the same operator under three keys: only the split is under test
        real = cli._operator
        cli_operator = lambda a, op_id: real(a, op_id.split("#")[0])  # noqa: E731
        import unittest.mock as mock

        with mock.patch.object(cli, "_operator", cli_operator):
            jobs = cli._jobs(args, files, cards)
    else:
        jobs = cli._jobs(args, files, cards)
    per_op: dict[str, list[dict]] = {}
    for j in jobs:
        per_op.setdefault(j["op"][0], []).append(j)
    assert [len(v) for v in per_op.values()] == shares
    for op_jobs in per_op.values():
        if len(op_jobs) == 1:
            assert "cases" not in op_jobs[0]  # the operator's own case selection stands
        else:  # every case in exactly one share, the shares of even size
            got = [c for j in op_jobs for c in j["cases"]]
            assert len(got) == len(set(got)) == 128
            sizes = [len(j["cases"]) for j in op_jobs]
            assert max(sizes) - min(sizes) <= 1


def test_precision_shares_out_the_cases_it_would_check(checkout):
    import argparse
    import pathlib

    from maestro_etude.operators import load_operator, select_precision_cases

    args = argparse.Namespace(cmd="compare", cases=None, all_cases=False, shape_set=None)
    jobs = cli._jobs(args, {"rms_norm_bf16": pathlib.Path("x.py")}, 4)
    want = {c["id"] for c in select_precision_cases(load_operator("rms_norm_bf16"), None)}
    assert {c for j in jobs for c in j["cases"]} == want and len(jobs) == 4


def test_cards_whose_process_list_cannot_be_read_are_used_and_said_so(
    checkout, monkeypatch, capsys
):
    tmp, kernels, children = checkout
    monkeypatch.setattr(
        cli, "_visible_cards", lambda: [{"index": 0, "busy": None}, {"index": 1, "busy": 0}]
    )
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, "--all-cases", "--out", str(tmp / "p.jsonl")]) == 0
    assert {p["device"] for p in PAYLOADS} == {0, 1}
    out = capsys.readouterr().out
    assert "cannot read the process list of cards [0]: using them, without exclusivity" in out


def test_cards_with_other_compute_processes_are_left_alone(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(3, busy=(1,)))
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, "--all-cases", "--out", str(tmp / "p.jsonl")]) == 0
    assert {p["device"] for p in PAYLOADS} == {0, 2}
    assert "not using cards [1]" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_visible_cards", _cards(2, busy=(0, 1)))
    with pytest.raises(SystemExit, match="every visible card has other compute processes on it"):
        cli.main([*argv, *FAST, "--out", str(tmp / "q.jsonl")])


def test_the_cards_can_be_named(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(4, busy=(3,)))
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(kernels), "--dist", "basic"]
    assert cli.main([*argv, "--all-cases", "--devices", "1,3", "--out", str(tmp / "p.jsonl")]) == 0
    assert {p["device"] for p in PAYLOADS} == {1, 3}  # a busy card is used when named
    assert "cards [3] have other compute processes on them" in capsys.readouterr().out
    PAYLOADS.clear()
    # a card that is not there is refused before anything runs
    with pytest.raises(SystemExit, match=r"--devices names \[4, 9\], but this process sees 4"):
        cli.main([*argv, "--all-cases", "--devices", "0,4,9", "--out", str(tmp / "s.jsonl")])
    assert PAYLOADS == [] and not (tmp / "s.jsonl").exists()
    monkeypatch.setattr(cli, "_visible_cards", lambda: pytest.fail("one card is not probed"))
    assert cli.main([*argv, *FAST, "--device", "0", "--out", str(tmp / "q.jsonl")]) == 0
    assert PAYLOADS == []  # one card, one operator: in this process
    with pytest.raises(SystemExit, match="not both"):
        cli.main([*argv, "--device", "0", "--devices", "0,1", "--out", str(tmp / "r.jsonl")])
    assert cli._parse_cards("0,2,5") == [0, 2, 5] and cli._parse_cards("0-3,2,6") == [0, 1, 2, 3, 6]
    for bad in ("", "a", "3-", "-1", "1,,x"):
        with pytest.raises(cli.EtudeError):
            cli._parse_cards(bad)


def test_a_failed_share_keeps_the_others_records(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(2))
    run = cli._child_process

    def second_crashes(argv):
        return -11 if "glm53flash-decode-t6" in json.loads(argv[4])["cases"] else run(argv)

    monkeypatch.setattr(cli, "_child_process", second_crashes)
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(kernels), "--dist", "basic"]
    cases = ["glm53flash-decode-t1", "glm53flash-decode-t6"]
    assert cli.main([*argv, "--cases", *cases, "--out", str(out)]) == 1
    assert "failed: rms_norm_bf16 2/2 (signal 11)" in capsys.readouterr().err
    assert [r["case"]["id"] for r in read_jsonl([out])] == ["glm53flash-decode-t1"]


def test_cards_whose_launch_floors_differ_are_reported(tmp_path, capsys):
    from maestro_etude.results import card_floors, card_name

    def rec(index, uuid, floor):
        device = {"index": index, "uuid": uuid}
        return {"kind": "perf", "device": device, "roofline": {"launch_floor_us": floor}}

    recs = [rec(0, "GPU-aaaa1111bbbb2222", 1.75), rec(0, "GPU-aaaa1111bbbb2222", 1.77)]
    recs += [rec(1, "GPU-cccc3333dddd4444", 1.55), {"kind": "precision", "device": {"index": 5}}]
    assert card_floors(recs) == [
        {"card": "0 (bbbb2222)", "floor_us": 1.77, "records": 2},
        {"card": "1 (dddd4444)", "floor_us": 1.55, "records": 1},
    ]
    assert card_name({"index": 3}) == "3"
    cli._report_cards(recs)
    io = capsys.readouterr()
    assert "launch floor per card: 0 (bbbb2222) 1.770 us, 1 (dddd4444) 1.550 us" in io.out
    assert "differ by 14%" in io.err and "depend on the card" in io.err
    cli._report_cards([rec(0, "a", 1.60), rec(1, "b", 1.62)])
    assert capsys.readouterr().err == ""  # alike: nothing to warn about


def _bench_on_two_cards(tmp, kernels, out):
    argv = ["bench", "--op", "rms_norm_bf16", "--impl", str(kernels), "--samples", "2"]
    argv += ["--rounds", "1", "--cooldown", "0", "--host-samples", "2", "--control-cases", "0"]
    cases = ["glm53flash-decode-t1", "glm53flash-decode-t4"]
    return cli.main([*argv, "--cases", *cases, "--out", str(out)])


def test_a_run_takes_only_its_own_share_files_and_compares_only_its_own_cards(
    checkout, monkeypatch, capsys
):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(2))
    out = tmp / "b.jsonl"
    # an earlier run's record in --out, measured on a card far from these
    old = {
        "kind": "perf",
        "device": {"index": 7, "uuid": "GPU-old"},
        "roofline": {"launch_floor_us": 9.0},
    }
    out.write_text(json.dumps(old) + "\n")
    # and share files an interrupted run left behind, by the old name and by another parent's
    # (any pid but this one: in a container the test itself may be pid 1)
    other = f"b.jsonl.part.{os.getpid() + 1}.000"
    for stale in ("b.jsonl.part000", other):
        (tmp / stale).write_text(json.dumps({"kind": "perf", "stale": True}) + "\n")
    assert _bench_on_two_cards(tmp, kernels, out) == 0
    recs = read_jsonl([out])
    assert not any(r.get("stale") for r in recs) and len(recs) == 1 + 2
    assert sorted(p.name for p in tmp.glob("b.jsonl.part*")) == sorted([other, "b.jsonl.part000"])
    assert "7 (GPU-old)" not in capsys.readouterr().out  # the earlier run is not compared


def test_the_records_go_where_asked_even_when_every_share_fails(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(2))
    monkeypatch.setattr(cli, "_child_process", lambda argv: 1)
    out = tmp / "not" / "yet" / "b.jsonl"
    assert _bench_on_two_cards(tmp, kernels, out) == 1
    assert out.exists() and read_jsonl([out]) == []
    assert "failed:" in capsys.readouterr().err


def test_an_interrupt_starts_no_further_share_and_keeps_the_finished_ones(
    checkout, monkeypatch, capsys
):
    tmp, kernels, children = checkout
    # a third operator: --op names each operator once, so a repeated name would add no job
    third = "rms_norm3_bf16"
    shutil.copytree(
        tmp / "root" / "operators" / "rms_norm_bf16",
        tmp / "root" / "operators" / third,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy(kernels / "rms_norm_bf16.py", kernels / f"{third}.py")
    run = cli._child_process
    started = []

    def second_is_interrupted(argv):
        op = json.loads(argv[4])["op"][0]
        started.append(op)
        if len(started) == 2:
            raise KeyboardInterrupt
        return run(argv)

    monkeypatch.setattr(cli, "_child_process", second_is_interrupted)
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", *OPS, third, "--impl", str(kernels), "--dist", "basic"]
    with pytest.raises(KeyboardInterrupt):  # one card: the three operators one after another
        cli.main([*argv, *FAST, "--out", str(out)])
    io = capsys.readouterr()
    assert "[2/3] compare rms_norm2_bf16" in io.out  # three jobs: one was still queued
    assert started == ["rms_norm_bf16", "rms_norm2_bf16"]  # and it never started
    assert "[3/3]" not in io.out and "interrupted" in io.err
    assert [r["operator"]["id"] for r in read_jsonl([out])] == ["rms_norm_bf16"]
    assert not list(tmp.glob("p.jsonl.part*"))


def test_a_line_cut_short_is_dropped_not_merged(checkout, monkeypatch, capsys):
    tmp, kernels, children = checkout
    monkeypatch.setattr(cli, "_visible_cards", _cards(2))
    run = cli._child_process

    def cut_short(argv):
        child = json.loads(argv[4])
        rc = run(argv)
        if child["cases"] == ["glm53flash-decode-t4"]:
            with open(child["out"], "a") as f:
                f.write('{"kind": "perf", "half a rec')
        return rc

    monkeypatch.setattr(cli, "_child_process", cut_short)
    out = tmp / "b.jsonl"
    assert _bench_on_two_cards(tmp, kernels, out) == 1
    assert len(read_jsonl([out])) == 2
    assert "dropped 1 incomplete line(s)" in capsys.readouterr().err


def test_a_childs_output_is_tagged_line_by_line():
    import io

    class Stream(io.StringIO):
        writes: list[str] = []

        def write(self, s):
            self.writes.append(s)
            return super().write(s)

    buf = Stream()
    tagged = cli._Tagged(buf, "[card 3] ")
    tagged.write("one\ntw")
    tagged.write("o\n")
    print("three", file=tagged, flush=True)
    assert buf.getvalue() == "[card 3] one\n[card 3] two\n[card 3] three\n"
    # each line reaches the stream whole, in one write: print's two writes do not split it
    assert buf.writes == ["[card 3] one\n", "[card 3] two\n", "[card 3] three\n"]
    tagged.write("no newline at the end")
    assert buf.getvalue().endswith("three\n")
    tagged.close_line()
    assert buf.getvalue().endswith("[card 3] no newline at the end\n")
    # what libraries ask of stdout is the stream's own
    assert tagged.isatty() is False and tagged.closed is False


def test_a_child_cuts_the_images_thread_count_down_to_its_share(checkout, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "_run", lambda args: seen.update({v: os.environ.get(v) for v in VARS}))
    VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    monkeypatch.setenv("OMP_NUM_THREADS", "64")  # an image's default
    monkeypatch.setenv("MKL_NUM_THREADS", "2")  # smaller than the share: kept
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "")  # not a number: replaced
    cli.run_child({"cmd": "compare", "threads": 8})
    assert seen == {"OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "8"}


def test_rows_that_depend_on_their_position_within_the_standard_pass_and_are_recorded(checkout):
    tmp, kernels, _ = checkout
    by_row = kernels / "rms_norm_bf16.py"
    by_row.write_text(
        by_row.read_text().replace(
            "return F.rms_norm(x, (x.shape[-1],), weight, self.eps)",
            # a row's result depends on where it sits: a little above one ulp per row
            "pos = torch.arange(x.shape[0], dtype=torch.float32)[:, None]\n"
            "        y = F.rms_norm(x.float(), (x.shape[-1],), weight.float(), self.eps)\n"
            "        return (y * (1 + pos * 2**-9)).to(x.dtype)",
        )
    )
    out = tmp / "p.jsonl"
    argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(by_row), "--dist", "basic"]
    assert cli.main([*argv, "--cases", "dsv41flash-decode-t4", "--out", str(out)]) == 0
    (r,) = read_jsonl([out])
    ti = r["result"]["token_independence"]
    assert r["result"]["verdict"] == "pass"
    assert ti["passed"] and not ti["bitwise"] and ti["judged"]["verdict"] == "pass"
    assert ti["max_diff"] > 0
