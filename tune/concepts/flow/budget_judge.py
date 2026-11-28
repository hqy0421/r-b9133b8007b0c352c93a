"""A judge decorator that enforces a global training budget.

:class:`BudgetedJudge` wraps any :class:`~tune.concepts.flow.TrialJudge`
(for example :class:`~tune.iterative.asha.ASHAJudge`) without changing its
promotion / elimination logic. All global-budget accounting is delegated to
:class:`~tune.concepts.budget.BudgetManager`.

Reservation lifecycle (one reservation per training unit / rung):

* :meth:`~tune.concepts.flow.TrialJudge.can_accept` reserves rung 0 of a new
  trial. If the remaining budget can not cover it, the trial is not admitted.
* :meth:`~tune.concepts.flow.TrialJudge.judge` settles the *actual* cost of
  the rung that just finished, then — if the underlying judge promotes the
  trial — reserves the next rung. A promotion that can not be reserved is
  converted into a budget-driven stop (checkpoint is kept).
* :meth:`~tune.concepts.flow.TrialJudge.get_budget` returns the duration
  granted by the underlying judge for a rung whose reservation already
  exists; it is 0 for an unreserved rung, so the objective never starts a
  unit that was not paid for.

Decisions produced by this judge always carry a
:class:`~tune.concepts.budget.StopCategory` so callers can tell budget-driven
stops apart from normal performance-based elimination.
"""

from typing import Callable, Optional

from tune.concepts.budget import (
    BUDGET_EXHAUSTED_REASON,
    BudgetManager,
    StopCategory,
)
from tune.concepts.flow.judge import (
    Monitor,
    TrialDecision,
    TrialJudge,
)
from tune.concepts.flow.report import TrialReport
from tune.concepts.flow.trial import Trial


class BudgetedJudge(TrialJudge):
    """Enforce a :class:`BudgetManager` on top of another judge.

    :param judge: the underlying judge deciding promotion / elimination
    :param budget_manager: the global budget bookkeeper
    :param estimated_unit_cost: optional callable
      ``(trial, rung) -> estimated cost`` used to reserve a unit. If None,
      the manager's ``default_unit_cost`` is used. The estimate only
      controls admission; settlement always uses the real ``report.cost``.
    :param monitor: optional monitor, forwarded to the base class
    """

    def __init__(
        self,
        judge: TrialJudge,
        budget_manager: BudgetManager,
        estimated_unit_cost: Optional[Callable[[Trial, int], float]] = None,
        monitor: Optional[Monitor] = None,
    ):
        super().__init__(monitor=monitor)
        self._judge = judge
        self._budget = budget_manager
        self._estimated_unit_cost = estimated_unit_cost
        # trial ids whose rung 0 reservation has been made
        self._admitted: set = set()

    @property
    def underlying(self) -> TrialJudge:
        """The wrapped judge."""
        return self._judge

    @property
    def budget_manager(self) -> BudgetManager:
        """The global budget manager."""
        return self._budget

    # ----------------------------------------------------------- admission
    def can_accept(self, trial: Trial) -> bool:
        """Admit a new trial only if the judge accepts it AND the budget can
        reserve the first training unit. Already admitted trials are always
        let through so they can keep settling their reserved work.
        """
        if not self._judge.can_accept(trial):
            return False
        if trial.trial_id in self._admitted:
            return True
        reserved = self._reserve(trial, rung=0)
        if reserved <= 0:
            self._budget.mark_stopped(trial.trial_id, StopCategory.NOT_ADMITTED)
            return False
        self._admitted.add(trial.trial_id)
        return True

    # ------------------------------------------------------------- planning
    def get_budget(self, trial: Trial, rung: int) -> float:
        """Return the training duration granted for an already reserved rung.

        Returns 0.0 when the rung has no reservation (for example a
        budget-driven stop), so the objective never runs an unpaid unit.
        """
        budget = self._judge.get_budget(trial, rung)
        self.monitor.on_get_budget(trial, rung, budget)
        if budget <= 0:
            return 0.0
        if not self._has_reservation(trial.trial_id, rung):
            return 0.0
        return budget

    # ------------------------------------------------------------ judging
    def judge(self, report: TrialReport) -> TrialDecision:
        self.monitor.on_report(report)
        # Book the real cost of the unit that just finished and free the
        # remainder of its reservation.
        self._budget.settle(report)
        decision = self._judge.judge(report)
        category, next_budget = self._plan_next(report, decision)
        if decision.should_stop or category != StopCategory.COMPLETED:
            self._budget.mark_stopped(report.trial_id, category)
        should_checkpoint = decision.should_checkpoint or (
            category == StopCategory.BUDGET_EXHAUSTED
        )
        reason = decision.reason
        if category == StopCategory.BUDGET_EXHAUSTED:
            reason = BUDGET_EXHAUSTED_REASON
        wrapped = TrialDecision(
            report=decision.report,
            budget=next_budget,
            should_checkpoint=should_checkpoint,
            reason=reason,
            metadata=dict(decision.metadata),
            budget_exhausted=category == StopCategory.BUDGET_EXHAUSTED,
            stop_category=category,
        )
        self.monitor.on_judge(wrapped)
        return wrapped

    def on_trial_failure(self, trial: Trial) -> None:
        """Release the un-executed commitments of a failed trial.

        Already consumed cost is kept (no full refund); only outstanding
        reservations go back to the pool for later candidates.
        """
        self._budget.on_trial_failed(trial.trial_id)

    # ------------------------------------------------------------- helpers
    def _plan_next(
        self, report: TrialReport, decision: TrialDecision
    ) -> tuple:
        """Given the underlying decision, reserve the next rung (if promoted)
        and derive the stop category and the budget to return.
        """
        if decision.should_stop:
            # The underlying judge itself ends the trial: last rung
            # (completed) or performance elimination.
            category = (
                StopCategory.COMPLETED
                if decision.reason == "last"
                else StopCategory.ELIMINATED
            )
            return category, 0.0
        next_rung = report.rung + 1
        reserved = self._reserve(report.trial, next_rung)
        if reserved <= 0:
            # The trial earned a promotion but the budget can not cover the
            # next training unit. Stop and keep the checkpoint / results.
            return StopCategory.BUDGET_EXHAUSTED, 0.0
        return StopCategory.COMPLETED, decision.budget

    def _reserve(self, trial: Trial, rung: int) -> float:
        return self._budget.reserve(
            trial.trial_id,
            rung,
            estimated_cost=self._estimate(trial, rung),
        )

    def _has_reservation(self, trial_id: str, rung: int) -> bool:
        return self._budget.has_reservation(trial_id, rung)

    def _estimate(self, trial: Trial, rung: int) -> float:
        if self._estimated_unit_cost is None:
            return self._budget.default_unit_cost  # type: ignore
        return float(self._estimated_unit_cost(trial, rung))
