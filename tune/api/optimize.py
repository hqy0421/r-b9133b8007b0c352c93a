import os
from typing import Any, Callable, List, Optional, Tuple
from uuid import uuid4

import fsspec

from tune.api.factory import (
    TUNE_OBJECT_FACTORY,
    parse_iterative_objective,
    parse_monitor,
    parse_noniterative_local_optimizer,
    parse_noniterative_objective,
    parse_noniterative_stopper,
)
from tune.concepts.budget import BudgetManager
from tune.concepts.dataset import StudyResult, TuneDataset
from tune.concepts.flow import BudgetedJudge, TrialReport
from tune.concepts.flow.judge import NoOpTrailJudge
from tune.iterative.asha import ASHAJudge, RungHeap
from tune.iterative.sha import _NonIterativeObjectiveWrapper
from tune.iterative.study import IterativeStudy
from tune.noniterative.study import NonIterativeStudy


def optimize_noniterative(
    objective: Any,
    dataset: TuneDataset,
    optimizer: Any = None,
    distributed: Optional[bool] = None,
    logger: Any = None,
    monitor: Any = None,
    stopper: Any = None,
    stop_check_interval: Any = None,
    budget: Optional[float] = None,
    budget_manager: Optional[BudgetManager] = None,
    estimated_unit_cost: Optional[Callable] = None,
) -> StudyResult:
    _objective = parse_noniterative_objective(objective)
    _optimizer = parse_noniterative_local_optimizer(optimizer)
    _stopper = parse_noniterative_stopper(stopper)
    _monitor = parse_monitor(monitor)
    judge = _wrap_budget(
        _make_noniterative_judge(_monitor, _stopper),
        budget=budget,
        budget_manager=budget_manager,
        estimated_unit_cost=estimated_unit_cost,
        monitor=_monitor,
    )
    study = NonIterativeStudy(_objective, _optimizer)
    return study.optimize(
        dataset,
        distributed=distributed,
        # When the budget wrapper owns the monitor, the study must not also
        # fire it. The stopper is still forwarded so its check interval keeps
        # working; the wrapper delegates admission to it as the inner judge.
        monitor=_monitor if judge is None else None,
        stopper=_stopper,
        stop_check_interval=stop_check_interval,
        logger=logger,
        judge=judge,
    )


def _make_noniterative_judge(monitor, stopper):
    if monitor is None and stopper is None:
        return None
    if stopper is None and monitor is not None:
        return NoOpTrailJudge(monitor)
    if stopper is not None and monitor is None:
        return stopper
    if stopper is not None and monitor is not None:
        stopper.reset_monitor(monitor)
        return stopper
    raise NotImplementedError  # pragma: no cover


def _wrap_budget(
    judge: Any,
    budget: Optional[float],
    budget_manager: Optional[BudgetManager],
    estimated_unit_cost: Optional[Callable],
    monitor: Any,
) -> Optional[BudgetedJudge]:
    if budget is None and budget_manager is None:
        return None
    if budget_manager is None:
        budget_manager = BudgetManager(float(budget))
    if judge is None:
        # The wrapper owns the monitor, so the inner judge does not need one.
        judge = NoOpTrailJudge(None)
    else:
        # Avoid double monitor callbacks: only the wrapper invokes the monitor.
        judge.reset_monitor(None)
    return BudgetedJudge(
        judge,
        budget_manager=budget_manager,
        estimated_unit_cost=estimated_unit_cost,
        monitor=monitor,
    )


def optimize_by_sha(
    objective: Any,
    dataset: TuneDataset,
    plan: List[Tuple[float, int]],
    checkpoint_path: str = "",
    distributed: Optional[bool] = None,
    monitor: Any = None,
) -> StudyResult:
    _objective = parse_iterative_objective(objective)
    _monitor = parse_monitor(monitor)
    checkpoint_path = TUNE_OBJECT_FACTORY.get_path_or_temp(checkpoint_path)
    path = os.path.join(checkpoint_path, str(uuid4()))
    for budget, keep in plan:
        obj = _NonIterativeObjectiveWrapper(
            _objective, checkpoint_path=path, budget=budget
        )
        result = optimize_noniterative(
            obj, dataset, distributed=distributed, monitor=_monitor
        )
        dataset = result.next_tune_dataset(keep)
    return result


def optimize_by_hyperband(
    objective: Any,
    dataset: TuneDataset,
    plans: List[List[Tuple[float, int]]],
    checkpoint_path: str = "",
    distributed: Optional[bool] = None,
    monitor: Any = None,
) -> StudyResult:
    _monitor = parse_monitor(monitor)
    weights = [float(p[0][1]) for p in plans]
    datasets = dataset.split(weights, seed=0)
    result: Any = None
    for d, plan in zip(datasets, plans):
        r = optimize_by_sha(
            objective=objective,
            dataset=d,
            plan=plan,
            checkpoint_path=checkpoint_path,
            distributed=distributed,
            monitor=_monitor,
        )
        if result is None:
            result = r
        else:
            result.union_with(r)
    return result


def optimize_by_continuous_asha(
    objective: Any,
    dataset: TuneDataset,
    plan: List[Tuple[float, int]],
    checkpoint_path: str = "",
    always_checkpoint: bool = False,
    study_early_stop: Optional[Callable[[List[Any], List[RungHeap]], bool]] = None,
    trial_early_stop: Optional[
        Callable[[TrialReport, List[TrialReport], List[RungHeap]], bool]
    ] = None,
    monitor: Any = None,
    budget: Optional[float] = None,
    budget_manager: Optional[BudgetManager] = None,
    estimated_unit_cost: Optional[Callable] = None,
) -> StudyResult:
    _objective = parse_iterative_objective(objective)
    _monitor = parse_monitor(monitor)
    checkpoint_path = TUNE_OBJECT_FACTORY.get_path_or_temp(checkpoint_path)
    judge = ASHAJudge(
        schedule=plan,
        always_checkpoint=always_checkpoint,
        study_early_stop=study_early_stop,
        trial_early_stop=trial_early_stop,
        monitor=_monitor,
    )
    wrapped = _wrap_budget(
        judge,
        budget=budget,
        budget_manager=budget_manager,
        estimated_unit_cost=estimated_unit_cost,
        monitor=_monitor,
    )
    final_judge = wrapped if wrapped is not None else judge
    path = os.path.join(checkpoint_path, str(uuid4()))
    fs, uri = fsspec.core.url_to_fs(path)
    fs.makedirs(uri, exist_ok=True)
    study = IterativeStudy(_objective, checkpoint_path=path)
    return study.optimize(dataset, judge=final_judge)
