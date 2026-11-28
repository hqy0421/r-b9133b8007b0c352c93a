"""End-to-end budget enforcement through the real study / ASHA stack."""

from typing import Any, Dict, Iterable

import fsspec
from fugue import FugueWorkflow

from tune.concepts.budget import BudgetManager, StopCategory
from tune.concepts.dataset import TuneDatasetBuilder
from tune.concepts.flow import (
    BudgetedJudge,
    TrialReport,
)
from tune.constants import TUNE_REPORT_METRIC
from tune.iterative.asha import ASHAJudge
from tune.iterative.objective import IterativeObjectiveFunc
from tune.iterative.study import IterativeStudy
from tune.concepts.space import Grid, Space


class _F(IterativeObjectiveFunc):
    """Each iteration costs 1.0 and reports the value of ``a`` + iteration."""

    def __init__(self):
        super().__init__()
        self._it = 0

    def copy(self):
        return _F()

    def save_checkpoint(self, fs):
        with fs.open("x", "w") as f:
            f.write(str(self._it))

    def load_checkpoint(self, fs):
        with fs.open("x", "r") as f:
            self._it = int(f.read())

    def run_single_iteration(self):
        trial = self.current_trial
        report = TrialReport(trial, metric=trial.params.simple_value["a"])
        self._it += 1
        return report


def _collect(df: Iterable[Dict[str, Any]]) -> None:
    _collect.rows = list(df)  # type: ignore[attr-defined]


def test_budget_caps_total_work_and_keeps_results(tmpdir):
    # 4 trials x up to 2 rungs. Budget only pays for ~3 units, so the study
    # must stop early yet still emit comparable reports for the units it ran.
    bm = BudgetManager(3.0)
    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    inner = ASHAJudge(schedule=[(1.0, 4), (1.0, 2)])
    judge = BudgetedJudge(inner, bm)
    study = IterativeStudy(_F(), str(tmpdir))
    result = study.optimize(dataset, judge=judge)

    result.result().output(_collect)
    dag.run()
    rows = _collect.rows

    # budget was never breached
    assert bm.spent <= 3.0 + 1e-9
    assert bm.committed == 0.0
    # at least one unit ran and produced a comparable, retained result
    assert len(rows) >= 1
    assert all(TUNE_REPORT_METRIC in row for row in rows)
    # some trial was stopped by the budget and is distinguishable from
    # normal ASHA elimination
    budget_stopped = [
        tid for tid in bm.stopped_trial_ids if bm.was_budget_stopped(tid)
    ]
    assert len(budget_stopped) >= 1


def test_checkpoint_retained_on_budget_stop(tmpdir):
    bm = BudgetManager(1.0)  # only one unit fits
    space = Space(a=Grid(0, 1))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    inner = ASHAJudge(schedule=[(1.0, 2), (1.0, 1)], always_checkpoint=True)
    judge = BudgetedJudge(inner, bm)
    study = IterativeStudy(_F(), str(tmpdir))
    study.optimize(dataset, judge=judge)
    dag.run()

    fs, uri = fsspec.core.url_to_fs(str(tmpdir))
    # checkpoint files were written even though the study stopped on budget
    ckpt_files = [
        p for p in fs.find(uri) if p.endswith("x") or "__RUNG__" in p
    ]
    assert len(ckpt_files) >= 1
    assert any(
        bm.stop_category_of(tid) == StopCategory.BUDGET_EXHAUSTED
        or bm.stop_category_of(tid) == StopCategory.NOT_ADMITTED
        for tid in bm.stopped_trial_ids
    )


def test_generous_budget_behaves_like_plain_asha(tmpdir):
    # With a huge budget nothing should be stopped for budget reasons and
    # every admitted trial settles its real cost.
    bm = BudgetManager(1000.0)
    space = Space(a=Grid(0, 1, 2, 3))
    dag = FugueWorkflow()
    dataset = TuneDatasetBuilder(space, str(tmpdir)).build(dag, shuffle=False)
    inner = ASHAJudge(schedule=[(1.0, 2), (1.0, 1)])
    judge = BudgetedJudge(inner, bm)
    study = IterativeStudy(_F(), str(tmpdir))
    result = study.optimize(dataset, judge=judge)
    result.result().output(_collect)
    dag.run()

    assert len(_collect.rows) >= 1
    assert not any(bm.was_budget_stopped(tid) for tid in bm.stopped_trial_ids)
    assert bm.spent > 0
    assert bm.committed == 0.0
