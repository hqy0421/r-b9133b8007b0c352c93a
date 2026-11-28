"""Training budget management for tuning studies.

This module adds a global budget on top of the per-rung ``budget`` concept
handled by :class:`~tune.concepts.flow.TrialJudge`. A study may run many
trials concurrently and each trial may request several training units
(rungs). The :class:`BudgetManager` makes sure that at any time

    ``spent (already settled cost) + committed (outstanding reservations)
    <= total budget``

A training unit is *reserved* before it starts (an outstanding commitment),
*settled* when the unit finishes successfully (the reservation is converted
into the actual cost, any unused part of the reservation is released) and
*released* when a reserved unit is never executed. Cost already consumed by a
failed task is not refunded; only the un-executed commitment is given back to
later candidates.
"""

from enum import Enum
from typing import Any, Dict, List, Optional

from triad import SerializableRLock

from tune.exceptions import TuneRuntimeError

# Reason written into TrialDecision when a trial is stopped because the
# remaining budget can not cover the next training unit.
BUDGET_EXHAUSTED_REASON = "budget exhausted"
# Reason written into TrialDecision when a new trial can not be admitted
# because no budget is available.
BUDGET_NOT_ADMITTED_REASON = "budget not admitted"

_EPSILON = 1e-9


class StopCategory(str, Enum):
    """Why a trial was stopped.

    This is how callers distinguish *the trial was not good enough* from
    *the study ran out of training budget*.
    """

    #: The trial was eliminated by the underlying judge (for example it was
    #: not among the best reports of an ASHA rung).
    ELIMINATED = "eliminated"
    #: The trial finished its complete schedule (the last rung).
    COMPLETED = "completed"
    #: The remaining budget could not cover the next training unit.
    BUDGET_EXHAUSTED = "budget_exhausted"
    #: A new trial could not be admitted because no budget was available.
    NOT_ADMITTED = "not_admitted"


class BudgetExceededError(TuneRuntimeError):
    """Raised when an operation would violate the budget cap."""


class BudgetManager:
    """Thread-safe bookkeeper for a single global training budget.

    :param total_budget: the total budget of the study, must be >= 0
    :param default_unit_cost: cost assumed for a training unit when the
      caller does not provide an explicit estimate, defaults to 1.0. It is
      only a reservation; settlement always uses the *actual* cost.

    .. admonition:: Reservation lifecycle

        .. code-block:: text

            reserve(trial, rung, estimate)   -> outstanding commitment
                unit runs ...
            settle(report, rung)            -> actual cost booked,
                                               estimate - actual released
            release(trial, rung)            -> reservation never executed,
                                               fully released
            on_trial_failed(trial)          -> consumed cost stays,
                                               outstanding reservations released

    The manager is safe to share between threads (which is how a local
    multi-worker study uses it). All amounts are tracked with a small
    epsilon tolerance for floating point comparisons.
    """

    def __init__(self, total_budget: float, default_unit_cost: float = 1.0):
        assert_or_budget_error(
            total_budget >= 0, f"total_budget must be >= 0, got {total_budget}"
        )
        assert_or_budget_error(
            default_unit_cost > 0,
            f"default_unit_cost must be > 0, got {default_unit_cost}",
        )
        self._total = float(total_budget)
        self._default_unit_cost = float(default_unit_cost)
        self._lock = SerializableRLock()
        self._spent = 0.0
        self._committed = 0.0
        # (trial_id, rung) -> reserved amount
        self._reservations: Dict[Any, float] = {}
        # trial_id -> total settled cost
        self._trial_costs: Dict[str, float] = {}
        # trial_id -> latest stop category
        self._stopped: Dict[str, StopCategory] = {}
        # append-only accounting records
        self._ledger: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ state
    @property
    def total_budget(self) -> float:
        """The configured total budget."""
        return self._total

    @property
    def default_unit_cost(self) -> float:
        """Cost assumed for a unit without an explicit estimate."""
        return self._default_unit_cost

    @property
    def spent(self) -> float:
        """Cost already settled from completed training units."""
        with self._lock:
            return self._spent

    @property
    def committed(self) -> float:
        """Sum of outstanding (not yet settled) reservations."""
        with self._lock:
            return self._committed

    @property
    def used(self) -> float:
        """``spent + committed``: everything no longer available."""
        with self._lock:
            return self._spent + self._committed

    @property
    def remaining(self) -> float:
        """Still allocable budget: ``total_budget - spent - committed``."""
        with self._lock:
            return self._total - self._spent - self._committed

    @property
    def is_exhausted(self) -> bool:
        """Whether no positive amount of budget is left."""
        with self._lock:
            return self.remaining <= _EPSILON

    @property
    def ledger(self) -> List[Dict[str, Any]]:
        """A copy of the append-only accounting records."""
        with self._lock:
            return list(self._ledger)

    @property
    def trial_costs(self) -> Dict[str, float]:
        """Settled cost per trial id (a copy)."""
        with self._lock:
            return dict(self._trial_costs)

    @property
    def stopped_trial_ids(self) -> List[str]:
        """Trial ids that were stopped, with their :class:`StopCategory`."""
        with self._lock:
            return list(self._stopped.keys())

    def stop_category_of(self, trial_id: str) -> Optional[StopCategory]:
        """The stop category recorded for ``trial_id`` if any."""
        with self._lock:
            return self._stopped.get(trial_id)

    def was_budget_stopped(self, trial_id: str) -> bool:
        """Whether ``trial_id`` was stopped due to budget (not performance)."""
        with self._lock:
            category = self._stopped.get(trial_id)
            return category in (
                StopCategory.BUDGET_EXHAUSTED,
                StopCategory.NOT_ADMITTED,
            )

    def summary(self) -> Dict[str, Any]:
        """A snapshot dictionary useful for logging and assertions."""
        with self._lock:
            return {
                "total_budget": self._total,
                "spent": self._spent,
                "committed": self._committed,
                "used": self._spent + self._committed,
                "remaining": self._total - self._spent - self._committed,
                "exhausted": self._total - self._spent - self._committed
                <= _EPSILON,
                "stopped": dict(self._stopped),
            }

    # ------------------------------------------------------------- operations
    def can_cover(self, amount: float) -> bool:
        """Whether ``amount`` can be reserved right now."""
        with self._lock:
            return amount <= self._remaining_locked() + _EPSILON

    def has_reservation(self, trial_id: str, rung: int) -> bool:
        """Whether an outstanding reservation exists for the unit."""
        with self._lock:
            return (trial_id, rung) in self._reservations

    def reserve(
        self,
        trial_id: str,
        rung: int,
        estimated_cost: Optional[float] = None,
    ) -> float:
        """Reserve budget for one training unit of a trial.

        :param trial_id: the id of the requesting trial
        :param rung: the rung (training unit index) the reservation is for
        :param estimated_cost: expected cost of the unit. If None,
          :attr:`default_unit_cost` is used.
        :return: the actually reserved amount (0.0 means the budget could
          not cover the unit and the trial must stop)

        The reservation is idempotent per ``(trial_id, rung)``: reserving the
        same unit twice returns the existing reservation and does not consume
        more budget.
        """
        estimate = (
            self._default_unit_cost
            if estimated_cost is None
            else float(estimated_cost)
        )
        assert_or_budget_error(
            estimate > 0, f"estimated_cost must be > 0, got {estimate}"
        )
        key = (trial_id, rung)
        with self._lock:
            if key in self._reservations:
                return self._reservations[key]
            available = self._remaining_locked()
            if estimate > available + _EPSILON:
                self._append_locked(
                    "reserve_denied",
                    trial_id=trial_id,
                    rung=rung,
                    amount=estimate,
                    remaining=available,
                )
                return 0.0
            self._reservations[key] = estimate
            self._committed += estimate
            self._append_locked(
                "reserve",
                trial_id=trial_id,
                rung=rung,
                amount=estimate,
                remaining=self._remaining_locked(),
            )
            return estimate

    def settle(self, report: Any, rung: Optional[int] = None) -> float:
        """Book the actual cost of a completed training unit.

        :param report: a :class:`~tune.concepts.flow.TrialReport`. Its
          ``cost`` is the actual cost of the unit and its ``trial_id`` /
          ``rung`` identify the reservation.
        :param rung: override the rung taken from the report
        :return: the amount released back because the unit cost less than
          the reservation (0.0 if it cost at least the reservation)

        The actual cost is always what gets booked; a unit costing more than
          its reservation consumes additional available budget but never
          breaks the cap because the reservation already guaranteed the
          admission. When the real cost overruns the total budget,
          :attr:`spent` (and thus :attr:`remaining`, which goes negative)
          reflects the money actually consumed — it is not refunded — and
          every later reservation is denied. Already settled units are not
          booked twice.
        """
        trial_id = report.trial_id
        actual_rung = report.rung if rung is None else rung
        actual_cost = float(report.cost)
        assert_or_budget_error(
            actual_cost >= 0, f"report cost must be >= 0, got {actual_cost}"
        )
        key = (trial_id, actual_rung)
        with self._lock:
            reserved = self._reservations.pop(key, 0.0)
            self._committed = max(0.0, self._committed - reserved)
            # The spent amount is the real cost. The reservation only
            # controlled admission, it is not the price.
            self._spent += actual_cost
            self._trial_costs[trial_id] = (
                self._trial_costs.get(trial_id, 0.0) + actual_cost
            )
            released = max(0.0, reserved - actual_cost)
            self._append_locked(
                "settle",
                trial_id=trial_id,
                rung=actual_rung,
                reserved=reserved,
                cost=actual_cost,
                released=released,
                remaining=self._remaining_locked(),
            )
            return released

    def release(self, trial_id: str, rung: int) -> float:
        """Release a reservation that will never be executed.

        :return: the released amount (0.0 if there was no reservation)
        """
        key = (trial_id, rung)
        with self._lock:
            reserved = self._reservations.pop(key, 0.0)
            if reserved > 0:
                self._committed = max(0.0, self._committed - reserved)
                self._append_locked(
                    "release",
                    trial_id=trial_id,
                    rung=rung,
                    amount=reserved,
                    remaining=self._remaining_locked(),
                )
            return reserved

    def on_trial_failed(self, trial_id: str) -> float:
        """Handle a trial that terminates with an exception.

        Cost already settled from units that ran is **not** refunded. Only
        the outstanding reservations of the trial are released so later
        candidates can use them.

        :return: the total released amount
        """
        with self._lock:
            released = 0.0
            for key in [k for k in self._reservations if k[0] == trial_id]:
                released += self.release(trial_id, key[1])
            self._append_locked(
                "trial_failed",
                trial_id=trial_id,
                released=released,
                consumed=self._trial_costs.get(trial_id, 0.0),
                remaining=self._remaining_locked(),
            )
            return released

    def mark_stopped(self, trial_id: str, category: StopCategory) -> None:
        """Record why a trial was stopped (budget vs. normal elimination).

        A budget-driven reason is never overwritten by a later ordinary
        elimination/completion record, so the first terminal budget verdict
        stays authoritative.
        """
        with self._lock:
            previous = self._stopped.get(trial_id)
            if previous in (
                StopCategory.BUDGET_EXHAUSTED,
                StopCategory.NOT_ADMITTED,
            ):
                category = previous
            self._stopped[trial_id] = category
            self._append_locked(
                "stop", trial_id=trial_id, category=category.value
            )

    # ---------------------------------------------------------------- helpers
    def _remaining_locked(self) -> float:
        return self._total - self._spent - self._committed

    def _append_locked(self, action: str, **data: Any) -> None:
        record = {"action": action}
        record.update(data)
        self._ledger.append(record)


def assert_or_budget_error(condition: bool, message: str) -> None:
    if not condition:
        raise BudgetExceededError(message)
