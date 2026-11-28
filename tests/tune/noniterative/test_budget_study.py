"""Global budget enforcement for non-iterative studies."""

from typing import Any, Dict, Iterable

import pytest
from fugue import FugueWorkflow

from tune import Space, Grid
from tune.concepts.budget import BudgetManager, StopCategory
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import BudgetedJudge, NoOpTrailJudge
from tune.noniterative.convert import to_noniterative_objective
from tune.noniterative.objective import NonIterativeObjectiveLocalOptimizer
from tune.noniterative.stopper import n_samples
from tune.noniterative.study import NonIterativeStudy


def _objective(a: float) -> float:
    return a * a


def _sink(df: Iterable[Dict[str, Any]]) -> None:
    _sink.rows = list(df)  # type: ignore[attr-defined]


def _build(dag, tmpdir):
    space = Space(a=Grid(0, 1, 2, 3, 4))
    return TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)


def _study():
    return NonIterativeStudy(
        to_noniterative_objective(_objective),
        NonIterativeObjectiveLocalOptimizer(),
    )


def test_noniterative_budget_caps_admissions(tmpdir):
    bm = BudgetManager(2.0)  # only two trials can be admitted
    dag = FugueWorkflow()
    dataset = _build(dag, tmpdir)
    judge = BudgetedJudge(NoOpTrailJudge(None), bm)
    _study().optimize(dataset, judge=judge).result().output(_sink)
    dag.run()

    # only two trials ran; the rest were refused admission
    assert len(_sink.rows) == 2
    assert bm.spent == pytest.approx(2.0)
    assert bm.committed == 0.0
    not_admitted = [
        tid
        for tid in bm.stopped_trial_ids
        if bm.stop_category_of(tid) == StopCategory.NOT_ADMITTED
    ]
    assert len(not_admitted) == 3


def test_noniterative_generous_budget_runs_all(tmpdir):
    bm = BudgetManager(100.0)
    dag = FugueWorkflow()
    dataset = _build(dag, tmpdir)
    judge = BudgetedJudge(NoOpTrailJudge(None), bm)
    _study().optimize(dataset, judge=judge).result().output(_sink)
    dag.run()

    assert len(_sink.rows) == 5
    assert not any(bm.was_budget_stopped(t) for t in bm.stopped_trial_ids)
    assert bm.spent == pytest.approx(5.0)  # one unit per trial, cost 1.0 each
    assert bm.committed == 0.0


def test_noniterative_actual_cost_settles_below_reservation(tmpdir):
    # reserve assumes 2.0/unit but each trial only costs 1.0. The released
    # difference funds an extra admission (this is the whole point of
    # settling on actual cost rather than on the reservation estimate).
    bm = BudgetManager(4.0, default_unit_cost=2.0)
    dag = FugueWorkflow()
    dataset = _build(dag, tmpdir)
    judge = BudgetedJudge(NoOpTrailJudge(None), bm)
    _study().optimize(dataset, judge=judge).result().output(_sink)
    dag.run()

    # admissions: 2 initial (4.0 committed) -> each settles at 1.0, freeing
    # 2.0 -> a 3rd trial is admitted; a 4th reservation (2.0) no longer fits
    assert len(_sink.rows) == 3
    assert bm.spent == pytest.approx(3.0)
    assert bm.committed == 0.0
    # the 4th and 5th trials were turned away at admission
    not_admitted = [
        tid
        for tid in bm.stopped_trial_ids
        if bm.stop_category_of(tid) == StopCategory.NOT_ADMITTED
    ]
    assert len(not_admitted) == 2


def test_budget_combines_with_stopper(tmpdir):
    # budget allows up to 4 units; the stopper independently halts after 2
    # reports. The two mechanisms must coexist through one wrapped judge.
    bm = BudgetManager(4.0)
    dag = FugueWorkflow()
    dataset = _build(dag, tmpdir)
    func = to_noniterative_objective(_objective)
    study = NonIterativeStudy(func, NonIterativeObjectiveLocalOptimizer())
    stopper = n_samples(2)
    judge = BudgetedJudge(stopper, bm)
    study.optimize(
        dataset, stopper=stopper, stop_check_interval="1sec", judge=judge
    ).result().output(_sink)
    dag.run()

    # the stopper (not the budget) ended the study after two trials
    assert len(_sink.rows) == 2
    assert bm.spent == pytest.approx(2.0)
    assert bm.committed == 0.0
    # no trial was stopped for budget reasons here
    assert not any(bm.was_budget_stopped(t) for t in bm.stopped_trial_ids)
