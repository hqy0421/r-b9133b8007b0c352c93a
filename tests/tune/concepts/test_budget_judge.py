import pytest

from tune.concepts.budget import BudgetManager, StopCategory
from tune.concepts.flow import (
    BudgetedJudge,
    Trial,
    TrialDecision,
    TrialJudge,
    TrialReport,
)
from tune.iterative.asha import ASHAJudge


def rp(tid, metric, rung=0, cost=1.0, keys=None):
    t = Trial(tid, {}, keys=keys or [])
    return TrialReport(t, metric=metric, rung=rung, cost=cost)


class _FixedJudge(TrialJudge):
    """A judge that grants every rung up to ``n_rungs``, never eliminates."""

    def __init__(self, n_rungs=3, unit_budget=1.0, unit_cost=1.0):
        super().__init__()
        self.n_rungs = n_rungs
        self.unit_budget = unit_budget
        self.unit_cost = unit_cost

    def can_accept(self, trial):
        return True

    def get_budget(self, trial, rung):
        return self.unit_budget if rung < self.n_rungs else 0.0

    def judge(self, report):
        self.monitor.on_report(report)
        nxt = report.rung + 1
        budget = self.get_budget(report.trial, nxt)
        decision = TrialDecision(
            report,
            budget=budget,
            should_checkpoint=budget <= 0,
            reason="last" if budget <= 0 else "",
        )
        self.monitor.on_judge(decision)
        return decision


def test_happy_path_runs_full_schedule():
    bm = BudgetManager(10.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    assert judge.can_accept(trial)
    for rung in range(3):
        assert judge.get_budget(trial, rung) == 1.0
        d = judge.judge(rp("a", 0.5, rung=rung))
        if rung < 2:
            assert not d.should_stop
            assert d.stop_category == StopCategory.COMPLETED
    assert d.should_stop
    assert d.stop_category == StopCategory.COMPLETED
    assert not d.budget_exhausted
    assert bm.spent == pytest.approx(3.0)
    assert bm.committed == 0.0
    assert bm.trial_costs["a"] == pytest.approx(3.0)


def test_budget_exhaustion_stops_promotion_and_keeps_checkpoint():
    # Two units of money but the schedule wants three.
    bm = BudgetManager(2.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    assert judge.can_accept(trial)
    judge.get_budget(trial, 0)
    d0 = judge.judge(rp("a", 0.5, rung=0))
    assert not d0.should_stop  # rung 1 reserved
    judge.get_budget(trial, 1)
    d1 = judge.judge(rp("a", 0.4, rung=1))
    # underlying judge would promote to rung 2, but no budget left
    assert d1.should_stop
    assert d1.budget_exhausted
    assert d1.stop_category == StopCategory.BUDGET_EXHAUSTED
    assert d1.should_checkpoint  # checkpoint retained
    assert "budget exhausted" in d1.reason
    assert bm.was_budget_stopped("a")
    assert bm.stop_category_of("a") == StopCategory.BUDGET_EXHAUSTED
    # no dangling reservation
    assert bm.committed == 0.0
    assert bm.spent == pytest.approx(2.0)


def test_get_budget_zero_for_unpaid_rung():
    bm = BudgetManager(1.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    # without can_accept there is no reservation for rung 0
    assert judge.get_budget(trial, 0) == 0.0
    assert judge.can_accept(trial)
    assert judge.get_budget(trial, 0) == 1.0


def test_admission_denied_when_budget_empty():
    bm = BudgetManager(1.0)
    judge = BudgetedJudge(_FixedJudge(), bm)
    t1 = Trial("a", {})
    t2 = Trial("b", {})
    assert judge.can_accept(t1)
    assert not judge.can_accept(t2)
    assert bm.stop_category_of("b") == StopCategory.NOT_ADMITTED
    assert bm.was_budget_stopped("b")
    # already admitted trial keeps access even after exhaustion
    assert judge.can_accept(t1)


def test_underlying_elimination_is_not_budget_stop():
    # ASHA judge eliminates the weaker trial; budget is plentiful.
    bm = BudgetManager(100.0)
    inner = ASHAJudge(schedule=[(1.0, 1), (2.0, 1)])
    judge = BudgetedJudge(inner, bm)

    t_a, t_b = Trial("a", {}), Trial("b", {})
    assert judge.can_accept(t_a)
    assert judge.can_accept(t_b)
    judge.get_budget(t_a, 0)
    judge.get_budget(t_b, 0)
    d_a = judge.judge(rp("a", 0.5, rung=0))
    d_b = judge.judge(rp("b", 0.9, rung=0))  # worse, eliminated
    assert d_a.stop_category == StopCategory.COMPLETED
    assert d_b.should_stop
    assert d_b.stop_category == StopCategory.ELIMINATED
    assert not d_b.budget_exhausted
    assert not bm.was_budget_stopped("b")
    # the eliminated trial's next-rung was never reserved, so nothing dangles
    assert bm.spent == pytest.approx(2.0)


def test_actual_cost_settlement_with_estimate_gap():
    # reservation assumes 2.0 per unit, actual cost is 1.0 -> difference released
    bm = BudgetManager(4.0, default_unit_cost=2.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    assert judge.can_accept(trial)
    for rung in range(3):
        judge.get_budget(trial, rung)
        judge.judge(rp("a", 0.5, rung=rung, cost=1.0))
    # only 3.0 actually spent despite 2.0/unit estimates
    assert bm.spent == pytest.approx(3.0)
    assert bm.committed == 0.0


def test_failure_releases_unexecuted_keeps_consumed():
    bm = BudgetManager(10.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    judge.can_accept(trial)
    judge.get_budget(trial, 0)
    judge.judge(rp("a", 0.5, rung=0, cost=3.0))
    # rung 1 got reserved during judge(); simulate crash before it runs
    assert bm.committed == pytest.approx(1.0)
    judge.on_trial_failure(trial)
    assert bm.spent == 3.0  # consumed cost stays
    assert bm.committed == 0.0  # un-executed reservation released
    assert bm.remaining == pytest.approx(7.0)


def test_released_budget_admits_later_trial():
    bm = BudgetManager(2.0)
    j2 = BudgetedJudge(_FixedJudge(n_rungs=2), bm)
    t1, t2 = Trial("a", {}), Trial("b", {})
    assert j2.can_accept(t1)
    j2.get_budget(t1, 0)
    # first unit only cost 1.0 -> 1.0 released back after settle
    j2.judge(rp("a", 0.5, rung=0, cost=1.0))
    # rung 1 was reserved; trial dies before running it -> reservation released
    j2.on_trial_failure(t1)
    assert bm.spent == 1.0
    assert bm.remaining == pytest.approx(1.0)
    assert j2.can_accept(t2)  # later candidate gets the released budget


def test_custom_estimated_unit_cost():
    bm = BudgetManager(5.0, default_unit_cost=10.0)
    judge = BudgetedJudge(
        _FixedJudge(), bm, estimated_unit_cost=lambda trial, rung: 2.5
    )
    t = Trial("a", {})
    assert judge.can_accept(t)  # reserves 2.5, not 10
    assert bm.committed == pytest.approx(2.5)


def test_decision_carries_stop_category_through_serialization():
    import cloudpickle

    # enough for 2 units, not the full 3-rung schedule -> budget stop
    bm = BudgetManager(2.0)
    judge = BudgetedJudge(_FixedJudge(n_rungs=3), bm)
    trial = Trial("a", {})
    judge.can_accept(trial)
    judge.get_budget(trial, 0)
    judge.judge(rp("a", 0.5, rung=0))
    judge.get_budget(trial, 1)
    d = judge.judge(rp("a", 0.4, rung=1))
    assert d.stop_category == StopCategory.BUDGET_EXHAUSTED
    d2 = cloudpickle.loads(cloudpickle.dumps(d))
    assert d2.stop_category == StopCategory.BUDGET_EXHAUSTED
    assert d2.budget_exhausted
