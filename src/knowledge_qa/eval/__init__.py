"""评测模块：标准评测集、引用准确率指标与评测执行器。"""

from .dataset import EvalCase, EvalDataset
from .metrics import CaseResult, EvalSummary, evaluate_case, summarize
from .runner import run_evaluation, write_report

__all__ = [
    "EvalCase",
    "EvalDataset",
    "CaseResult",
    "EvalSummary",
    "evaluate_case",
    "summarize",
    "run_evaluation",
    "write_report",
]
