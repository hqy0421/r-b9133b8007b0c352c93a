"""Budget enforcement through the public optimize_* API and monitor wiring."""

from typing import Any, Dict, Iterable

from fugue import FugueWorkflow

from tune import optimize_by_continuous_asha, Space, Grid
from tune.concepts.budget import BudgetManager
from tune.concepts.flow import Monitor, TrialReport
from tune.concepts.dataset import TuneDatasetBuilder
from tune.iterative.objective import IterativeObjectiveFunc
from tune.iterative.study import IterativeStudy
from tune.concepts.flow.budget_judge import BudgetedJudge
from tune.iterative.asha import ASHAJudge


class _F(IterativeObjectiveFunc):
    def __init__(self):
        super().__init__()
        self._it = 0

    def copy(self):
        return _F()

    def run_single_iteration(self):
        trial = self.current_trial
        self._it += 1
        return TrialReport(trial, metric=trial.params.simple_value["a"])


class _CountingMonitor(Monitor):
    def __init__(self):
        super().__init__()
        self.reports = 0
        self.judgments = 0
        self.budgets = 0

    def on_report(self, report):
        self.reports += 1

    def on_judge(self, decision):
        self.judgments += 1

    def on_get_budget(self, trial, rung, budget):
        self.budgets += 1


def _sink(df: Iterable[Dict[str, Any]]) -> None:
    _sink.rows = list(df)  # type: ignore[attr-defined]


def test_public_api_budget_parameter(tmpdir):
    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    result = optimize_by_continuous_asha(
        _F(),
        dataset,
        plan=[(1.0, 4), (1.0, 2)],
        checkpoint_path=str(tmpdir),
        budget=3.0,
    )
    result.result().output(_sink)
    dag.run()
    # the study produced comparable retained results despite the early stop
    assert len(_sink.rows) >= 1
    assert all("__tune_metric__" in r for r in _sink.rows)


def test_public_api_explicit_budget_manager(tmpdir):
    bm = BudgetManager(2.0)
    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    result = optimize_by_continuous_asha(
        _F(),
        dataset,
        plan=[(1.0, 4), (1.0, 2)],
        checkpoint_path=str(tmpdir),
        budget_manager=bm,
    )
    result.result().output(_sink)
    dag.run()
    assert bm.spent <= 2.0 + 1e-9
    assert bm.committed == 0.0
    assert any(
        bm.was_budget_stopped(tid) or tid in bm.trial_costs
        for tid in bm.stopped_trial_ids
    )


def test_monitor_fired_once_per_event(tmpdir):
    monitor = _CountingMonitor()
    bm = BudgetManager(5.0)
    space = Space(a=Grid(0, 1))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    inner = ASHAJudge(schedule=[(1.0, 2), (1.0, 1)])
    judge = BudgetedJudge(inner, bm, monitor=monitor)
    study = IterativeStudy(_F(), str(tmpdir))
    study.optimize(dataset, judge=judge).result().output(_sink)
    dag.run()

    # 2 trials x 2 rungs = 4 judge events; the wrapper fires each monitor
    # callback exactly once (the inner judge's monitor was detached).
    assert monitor.reports == 4
    assert monitor.judgments == 4
    assert monitor.budgets >= 1
    # StudyResult keeps one best row per trial, fewer than rung reports
    assert len(_sink.rows) == 2


def test_no_budget_means_no_wrapper(tmpdir):
    # passing no budget must preserve the original, unwrapped code path
    from tune.api.optimize import _wrap_budget

    assert _wrap_budget(None, None, None, None, None) is None
