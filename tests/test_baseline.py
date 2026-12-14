"""The baseline ruler: an operator that declares `same_precision = "baseline"` is
judged in step 3 against the statistics the baseline card's own run showed. The run that
records it, `etude baseline`, judging against it, and refusing a ruler that no longer fits."""

from __future__ import annotations

import json
import shutil

import pytest

torch = pytest.importorskip("torch")

from fakes import CpuBackend  # noqa: E402
from maestro_etude import EtudeError, baseline, cli, repo_root  # noqa: E402
from maestro_etude.checklist import check_operator  # noqa: E402
from maestro_etude.results import read_jsonl  # noqa: E402
from maestro_etude.session import Session  # noqa: E402

CASE = "glm53flash-decode-t1"
RULER_ROW = "baseline ruler matches"


@pytest.fixture
def ruled(tmp_path, monkeypatch):
    """rms_norm_bf16 in a checkout of its own, declared to be judged against a baseline ruler,
    with the portable implementation (the baseline) and a deliberately worse one."""
    root = tmp_path / "root"
    shutil.copytree(repo_root() / "schema", root / "schema")
    op = root / "operators" / "rms_norm_bf16"
    shutil.copytree(
        repo_root() / "operators" / "rms_norm_bf16",
        op,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copy(repo_root() / "operators" / "deployments.toml", root / "operators")
    toml = op / "operator.toml"
    toml.write_text(
        toml.read_text().replace(
            "[precision]\n",
            '[precision]\nsame_precision = "baseline"\n'
            'same_precision_reason = "a test of the baseline ruler"\n',
        )
    )
    good = tmp_path / "good.py"
    shutil.copy(repo_root() / "impls" / "portable" / "pytorch" / "rms_norm_bf16.py", good)
    worse = tmp_path / "worse.py"
    worse.write_text(
        good.read_text().replace(
            "return F.rms_norm(", "return 1.02 * F.rms_norm("
        )  # 2% off everywhere
    )
    assert "1.02 *" in worse.read_text()
    monkeypatch.setenv("ETUDE_ROOT", str(root))
    monkeypatch.setattr(cli, "_session", lambda args, peers=None: Session(CpuBackend()))
    monkeypatch.setattr(cli, "_visible_cards", lambda: [{"index": 0, "busy": 0}])

    def compare(impl, out):
        argv = ["compare", "--op", "rms_norm_bf16", "--impl", str(impl), "--cases", CASE]
        assert cli.main([*argv, "--out", str(out)]) == 0
        return read_jsonl([out])

    return tmp_path, op, good, worse, compare


def test_record_the_ruler_on_the_baseline_and_judge_against_it(ruled):
    tmp, op, good, worse, compare = ruled
    # no ruler yet: no verdict, not even for a case that passes outright (nothing checks its
    # dtype and shape), but every record carries its own statistics
    first = compare(good, tmp / "first.jsonl")
    assert len(first) == 3  # one case, three distributions
    assert any(r["result"]["outputs"][0]["basis"] == "overall" for r in first)
    for r in first:
        assert r["same_precision_device"] == "baseline"
        assert r["result"]["verdict"] == "error"
        assert "no baseline to judge against" in r["result"]["reason"]
        assert r["result"]["outputs"][0]["own"]["normal_total"] > 0

    assert cli.main(["baseline", str(tmp / "first.jsonl")]) == 0
    ruler = json.loads((op / "baseline.json").read_text())
    assert ruler["impl"]["name"] == "pytorch/F.rms_norm" and len(ruler["entries"]) == 3
    assert ruler["files_sha256"].keys() == {"reference.py", "inputs.py"}

    again = compare(good, tmp / "again.jsonl")
    assert {r["result"]["verdict"] for r in again} == {"pass"}
    assert again[0]["baseline"]["impl"] == "pytorch/F.rms_norm"
    off = compare(worse, tmp / "worse.jsonl")
    assert {r["result"]["verdict"] for r in off} == {"fail"}
    assert "against the baseline" in off[0]["result"]["reason"]

    # the ruler covers one case, not every default precision case: etude check says so
    row = next(r for r in check_operator("rms_norm_bf16") if r["item"].startswith(RULER_ROW))
    assert row["ok"] is False and "no entry for" in row["detail"]

    # the inputs change: the ruler no longer fits, and nothing is judged against it
    (op / "inputs.py").write_text((op / "inputs.py").read_text() + "\n# changed\n")
    stale = compare(good, tmp / "stale.jsonl")
    reasons = {r["result"].get("reason", "") for r in stale if r["result"]["verdict"] != "pass"}
    assert reasons and all("another inputs.py" in why for why in reasons)


def test_a_ruler_comes_from_one_run_of_one_implementation(ruled):
    tmp, _, good, worse, compare = ruled
    recs = compare(good, tmp / "good.jsonl")
    other = compare(worse, tmp / "worse.jsonl")
    with pytest.raises(EtudeError, match="a baseline comes from one run"):
        baseline.build(recs + other)
    # one run spread over several cards of the model: its shares make one ruler
    spread = json.loads(json.dumps(recs))
    spread[1]["device"] |= {"index": 1, "uuid": "another card"}
    assert len(baseline.build(spread)["entries"]) == 3
    spread[2]["device"]["model"] = "another model"
    with pytest.raises(EtudeError, match="a baseline comes from one run"):
        baseline.build(spread)
    with pytest.raises(EtudeError, match="appears twice"):
        baseline.build(recs + recs)
    broken = json.loads(json.dumps(recs))
    del broken[1]["result"]["outputs"][0]["own"]
    with pytest.raises(EtudeError, match="no error statistics of its own"):
        baseline.build(broken)
    broken = json.loads(json.dumps(recs))
    broken[2]["result"]["outputs"][0]["own"]["normal_mare"] = float("inf")
    with pytest.raises(EtudeError, match="non-finite"):
        baseline.build(broken)
    broken = json.loads(json.dumps(recs))
    broken[0]["result"]["outputs"][0]["inf_saturated"] = 3
    with pytest.raises(EtudeError, match="saturated"):
        baseline.build(broken)
    with pytest.raises(EtudeError, match="no precision records"):
        baseline.build([])


def test_an_entry_recorded_with_another_seed_or_dims_is_not_used(ruled):
    tmp, _, good, _, compare = ruled
    ruler = baseline.build(compare(good, tmp / "good.jsonl"))
    case = {"id": CASE, "dims": ruler["entries"][f"{CASE}/basic"]["dims"], "init": {}}
    case["init"] = ruler["entries"][f"{CASE}/basic"]["init"]
    seed = ruler["entries"][f"{CASE}/basic"]["seed"]
    assert baseline.lookup(ruler, case, "basic", seed)[0] is not None
    assert "other dims, init or seed" in baseline.lookup(ruler, case, "basic", seed + 1)[1]
    assert "no entry" in baseline.lookup(ruler, case | {"id": "elsewhere"}, "basic", seed)[1]
