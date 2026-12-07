"""Purpose-based publication workflow registry."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType


@dataclass(frozen=True)
class TaskSpec:
    name: str
    description: str
    module_name: str

    def load(self) -> ModuleType:
        return import_module(self.module_name)


TASKS = (
    TaskSpec(
        "calibrate",
        "Fit the CCSD(T) minus M06-2X single-point-energy residual",
        "tasks.calibrate",
    ),
    TaskSpec(
        "geometry",
        "Fit the CC-B minus CC-M single-point-energy residual",
        "tasks.geometry",
    ),
    TaskSpec(
        "transfer",
        "Evaluate M06-2X-to-CCSD(T) TAE-residual transfer",
        "tasks.transfer",
    ),
    TaskSpec(
        "holdout",
        "Evaluate matched conformers excluded from TAE-residual training",
        "tasks.holdout",
    ),
    TaskSpec(
        "labels",
        "Generate W1-F12 labels from predicted TAE residuals",
        "tasks.labels",
    ),
)

TASK_BY_NAME = {task.name: task for task in TASKS}
RUN_ORDER = tuple(task.name for task in TASKS)
