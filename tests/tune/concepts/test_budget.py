import pytest

from tune.concepts.budget import (
    BUDGET_EXHAUSTED_REASON,
    BudgetExceededError,
    BudgetManager,
    StopCategory,
)


def test_empty_budget():
    bm = BudgetManager(0.0)
    assert bm.is_exhausted
    assert bm.remaining == 0
    assert bm.reserve("t1", 0) == 0.0
    assert bm.was_budget_stopped("t1") is False
    assert bm.ledger[-1]["action"] == "reserve_denied"


def test_invalid_construction():
    with pytest.raises(BudgetExceededError):
        BudgetManager(-1.0)
    with pytest.raises(BudgetExceededError):
        BudgetManager(10.0, default_unit_cost=0.0)


def test_reserve_and_commitment_cap():
    bm = BudgetManager(10.0)
    assert bm.reserve("a", 0, 4.0) == 4.0
    assert bm.spent == 0
    assert bm.committed == 4.0
    assert bm.used == 4.0
    assert bm.remaining == 6.0
    # concurrent request that would breach the cap is denied
    assert bm.reserve("b", 0, 7.0) == 0.0
    assert bm.committed == 4.0  # nothing booked for b
    # a request that fits the remaining pool is accepted
    assert bm.reserve("b", 0, 6.0) == 6.0
    assert bm.remaining == pytest.approx(0.0)
    assert bm.is_exhausted
    # idempotent: same unit reserved twice does not double count
    assert bm.reserve("a", 0, 4.0) == 4.0
    assert bm.committed == 10.0


def _report(tid, cost, rung=0):
    from tune.concepts.flow import Trial, TrialReport

    return TrialReport(Trial(tid, {}), metric=1.0, cost=cost, rung=rung)


def test_settle_actual_cost_releases_unused_commitment():
    bm = BudgetManager(10.0)
    bm.reserve("a", 0, 5.0)
    # unit cost less than reservation: difference goes back to the pool
    released = bm.settle(_report("a", 3.0, 0))
    assert released == pytest.approx(2.0)
    assert bm.spent == 3.0
    assert bm.committed == 0.0
    assert bm.remaining == pytest.approx(7.0)
    assert bm.trial_costs == {"a": 3.0}


def test_settle_overrun_keeps_cap_semantics():
    bm = BudgetManager(10.0)
    bm.reserve("a", 0, 4.0)
    # unit cost more than reservation: real cost is booked
    released = bm.settle(_report("a", 6.0, 0))
    assert released == 0.0
    assert bm.spent == 6.0
    assert bm.remaining == pytest.approx(4.0)


def test_settle_over_total_budget_blocks_everything_after():
    bm = BudgetManager(5.0)
    bm.reserve("a", 0, 3.0)
    # the unit really costs 6.0, overrunning the 5.0 total
    bm.settle(_report("a", 6.0, 0))
    assert bm.spent == 6.0  # consumed money is not refunded
    assert bm.remaining < 0
    assert bm.is_exhausted
    # no later candidate can reserve anything
    assert bm.reserve("b", 0, 0.5) == 0.0
    assert not bm.can_cover(0.5)


def test_settle_is_idempotent_per_unit():
    bm = BudgetManager(10.0)
    bm.reserve("a", 0, 5.0)
    bm.settle(_report("a", 3.0, 0))
    bm.settle(_report("a", 3.0, 0))  # no reservation left -> not double booked
    assert bm.spent == 6.0  # second booking still records cost, no crash
    assert bm.trial_costs["a"] == 6.0


def test_release_unexecuted_unit():
    bm = BudgetManager(10.0)
    bm.reserve("a", 1, 4.0)
    assert bm.release("a", 1) == 4.0
    assert bm.committed == 0.0
    assert bm.remaining == 10.0
    # releasing again is a no-op
    assert bm.release("a", 1) == 0.0


def test_failure_keeps_consumed_cost_releases_commitments():
    bm = BudgetManager(10.0)
    bm.reserve("a", 0, 3.0)
    bm.settle(_report("a", 3.0, 0))  # rung 0 fully consumed
    bm.reserve("a", 1, 4.0)  # rung 1 reserved but never runs
    bm.reserve("a", 2, 2.0)  # rung 2 reserved but never runs
    released = bm.on_trial_failed("a")
    assert released == pytest.approx(6.0)
    # consumed cost is NOT refunded
    assert bm.spent == 3.0
    assert bm.committed == 0.0
    assert bm.remaining == pytest.approx(7.0)
    assert bm.trial_costs["a"] == 3.0
    assert bm.ledger[-1]["action"] == "trial_failed"
    assert bm.ledger[-1]["consumed"] == 3.0


def test_released_budget_funds_later_candidate():
    bm = BudgetManager(5.0)
    bm.reserve("a", 0, 5.0)
    bm.settle(_report("a", 2.0, 0))  # 3 released back
    assert bm.reserve("b", 0, 3.0) == 3.0
    assert bm.remaining == pytest.approx(0.0)


def test_stop_tracking_distinguishes_budget_from_elimination():
    bm = BudgetManager(5.0)
    bm.mark_stopped("a", StopCategory.ELIMINATED)
    bm.mark_stopped("b", StopCategory.BUDGET_EXHAUSTED)
    bm.mark_stopped("c", StopCategory.NOT_ADMITTED)
    assert not bm.was_budget_stopped("a")
    assert bm.was_budget_stopped("b")
    assert bm.was_budget_stopped("c")
    assert bm.stop_category_of("a") == StopCategory.ELIMINATED
    assert bm.stop_category_of("missing") is None


def test_summary_and_ledger():
    bm = BudgetManager(8.0)
    bm.reserve("a", 0, 3.0)
    bm.settle(_report("a", 2.0, 0))
    s = bm.summary()
    assert s["total_budget"] == 8.0
    assert s["spent"] == 2.0
    assert s["remaining"] == pytest.approx(6.0)
    assert s["exhausted"] is False
    actions = [r["action"] for r in bm.ledger]
    assert actions == ["reserve", "settle"]


def test_concurrent_reservations_respect_cap():
    import concurrent.futures

    bm = BudgetManager(100.0, default_unit_cost=1.0)

    def work(i):
        return bm.reserve(f"t{i}", 0, 1.0)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(work, range(150)))
    granted = [r for r in results if r > 0]
    assert len(granted) == 100
    assert bm.committed == pytest.approx(100.0)
    assert bm.is_exhausted


def test_budget_exhausted_reason_constant():
    assert BUDGET_EXHAUSTED_REASON == "budget exhausted"


def test_budget_reason_is_authoritative_over_later_records():
    bm = BudgetManager(5.0)
    bm.mark_stopped("a", StopCategory.BUDGET_EXHAUSTED)
    # a later ordinary elimination record must not overwrite the budget reason
    bm.mark_stopped("a", StopCategory.ELIMINATED)
    assert bm.stop_category_of("a") == StopCategory.BUDGET_EXHAUSTED
    assert bm.was_budget_stopped("a")
    # completed can still be upgraded to a budget reason
    bm.mark_stopped("b", StopCategory.COMPLETED)
    bm.mark_stopped("b", StopCategory.NOT_ADMITTED)
    assert bm.stop_category_of("b") == StopCategory.NOT_ADMITTED
