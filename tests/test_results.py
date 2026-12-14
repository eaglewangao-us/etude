from maestro_etude.results import check_record


def test_perf_record_rejects_pass_fail_keys():
    rec = {"kind": "perf", "derived": {"verdict": "pass"}}
    assert any("pass/fail" in p for p in check_record(rec))


def test_received_against_the_plan():
    from maestro_etude.results import plan_of, received

    def r(case, plan):
        return {
            "kind": "perf",
            "impl": {"role": "under_test"},
            "operator": {"id": "op"},
            "case": {"id": case},
            "plan": plan,
        }

    plan = plan_of(["a", "b", "c"])
    assert plan["cases"] == 3 and plan == plan_of(["c", "a", "b", "a"])
    assert received([r("a", plan), r("b", plan)], "op", "perf") == (2, 3)
    assert received([r("a", plan), r("b", None)], "op", "perf") == (2, None)  # two runs
    assert received([r("a", None)], "op", "perf") == (1, None)  # before plans
    assert plan_of(["a"], ("basic",))["distributions"] == ["basic"]
