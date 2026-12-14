"""Kernel attribution of the profiler recipe (recipes.attribute), on synthetic timelines."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from maestro_etude.recipes import SEP_LABEL, attribute

SIG = ["Memset (Device)", "reduce_kernel"]


def ev(name, start, end):
    return SimpleNamespace(name=name, time_range=SimpleNamespace(start=start, end=end))


def timeline(*calls):
    """calls: per sample, a list of (name, start, end) relative to a separator ending at 10."""
    seps, acts = [], []
    for i, kernels in enumerate(calls):
        t = 100.0 * i
        seps.append(ev(SEP_LABEL, t, t + 10))
        acts += [ev(SIG[0], t, t + 1), ev(SIG[1], t + 2, t + 10)]
        acts += [ev(k, t + a, t + b) for k, a, b in kernels]
    return seps, acts


def test_sums_kernels_between_separators_without_gaps():
    seps, acts = timeline([("k1", 15, 17), ("k2", 40, 43)], [("k1", 12, 14)])
    times, counts = attribute(seps, acts, SIG, 2)
    assert times == [5.0, 2.0] and counts == [2, 1]


def test_early_start_under_pdl_counts_from_the_separator_end():
    # The kernel starts 0.5 before the separator's last kernel ends (programmatic dependent launch).
    seps, acts = timeline([("k1", 9.5, 30)])
    times, counts = attribute(seps, acts, SIG, 1)
    assert times == [20.0] and counts == [1]


def test_no_kernels_means_zero():
    seps, acts = timeline([], [])
    assert attribute(seps, acts, SIG, 2) == ([0.0, 0.0], [0, 0])


def test_refuses_when_the_window_does_not_open_with_the_separator():
    seps, acts = timeline([("k1", 15, 17)])
    acts[0] = ev("something_else", 0, 1)
    with pytest.raises(RuntimeError, match="does not open with"):
        attribute(seps, acts, SIG, 1)


def test_refuses_on_missing_separator_spans():
    seps, acts = timeline([("k1", 15, 17)], [("k1", 15, 17)])
    with pytest.raises(RuntimeError, match="separator spans"):
        attribute(seps[:1], acts, SIG, 2)
