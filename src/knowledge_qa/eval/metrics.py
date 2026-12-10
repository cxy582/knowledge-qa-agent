"""评测指标：全部为纯函数，便于单元测试（不依赖 LLM / 知识库）。

指标定义：

- **拒答准确率**：库外问题（``should_refuse``）中真正被拒答的比例。
- **误拒率**：库内问题被错误拒答的比例。
- **引用命中率**：库内问题中，答案引用命中期望来源的比例（拒答视为未命中）。
- **引用精确率**：非拒答答案的引用里，属于期望来源的引用占比，衡量「有没有乱标引用」。
- **关键词命中率**：库内问题答案中出现期望关键词的比例，衡量内容是否切题。
- **通过率**：逐条综合判定通过的用例占比。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class CaseResult:
    """单条用例的评测结果。"""

    question: str
    should_refuse: bool
    actual_status: str
    cited_sources: list[str] = field(default_factory=list)
    expect_sources: list[str] = field(default_factory=list)
    citation_hit: bool | None = None
    keyword_hit: bool | None = None
    passed: bool = False
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "question": self.question,
            "should_refuse": self.should_refuse,
            "actual_status": self.actual_status,
            "cited_sources": self.cited_sources,
            "expect_sources": self.expect_sources,
            "citation_hit": self.citation_hit,
            "keyword_hit": self.keyword_hit,
            "passed": self.passed,
            **({"note": self.note} if self.note else {}),
        }


@dataclass
class EvalSummary:
    """汇总指标。"""

    total: int
    pass_rate: float
    refusal_accuracy: float | None
    false_refusal_rate: float | None
    citation_hit_rate: float | None
    citation_precision: float | None
    keyword_hit_rate: float | None
    results: list[CaseResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total": self.total,
            "pass_rate": round(self.pass_rate, 4),
            "refusal_accuracy": None if self.refusal_accuracy is None else round(self.refusal_accuracy, 4),
            "false_refusal_rate": None if self.false_refusal_rate is None else round(self.false_refusal_rate, 4),
            "citation_hit_rate": None if self.citation_hit_rate is None else round(self.citation_hit_rate, 4),
            "citation_precision": None if self.citation_precision is None else round(self.citation_precision, 4),
            "keyword_hit_rate": None if self.keyword_hit_rate is None else round(self.keyword_hit_rate, 4),
            "cases": [r.to_dict() for r in self.results],
        }

    def render_text(self) -> str:
        """人类可读的指标表格。"""
        def pct(v: float | None) -> str:
            return "—" if v is None else f"{v * 100:.1f}%"

        lines = [
            f"评测集用例数：{self.total}",
            f"综合通过率：{pct(self.pass_rate)}",
            f"拒答准确率：{pct(self.refusal_accuracy)}",
            f"误拒率：{pct(self.false_refusal_rate)}",
            f"引用命中率：{pct(self.citation_hit_rate)}",
            f"引用精确率：{pct(self.citation_precision)}",
            f"关键词命中率：{pct(self.keyword_hit_rate)}",
        ]
        return "\n".join(lines)


def _ratio(num: int, den: int) -> float | None:
    """安全除法：分母为 0 时返回 None（该指标不适用）。"""
    return num / den if den else None


def _source_hit(cited: list[str], expected: list[str]) -> bool:
    """引用来源命中判定：来源名大小写不敏感，支持子串匹配（便于文件名带后缀）。"""
    if not expected:
        return True  # 没有指定期望来源时，不考核引用
    cited_l = [s.lower() for s in cited]
    return any(
        any(exp.lower() in c or c in exp.lower() for c in cited_l)
        for exp in expected
    )


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    """关键词命中：不区分大小写，命中任意一个即算通过。"""
    if not keywords:
        return True
    answer_l = answer.lower()
    return any(k.lower() in answer_l for k in keywords)


def evaluate_case(case: Any, answer_result: Any) -> CaseResult:
    """评测单条用例。

    ``case`` 为 :class:`EvalCase`，``answer_result`` 为 :class:`AnswerResult`
    （鸭子类型：需要 ``status`` / ``answer`` / ``citations`` 属性）。
    """
    status = str(getattr(answer_result, "status", "refused"))
    answer = str(getattr(answer_result, "answer", "") or "")
    citations = getattr(answer_result, "citations", []) or []
    cited_sources = [
        str(c.get("source_name", "")) for c in citations if isinstance(c, dict)
    ]

    refused = status == "refused"

    if case.should_refuse:
        passed = refused
        return CaseResult(
            question=case.question,
            should_refuse=True,
            actual_status=status,
            cited_sources=cited_sources,
            passed=passed,
        )

    # 库内问题：拒答即不通过
    citation_hit = _source_hit(cited_sources, case.expect_sources) if not refused else False
    keyword_hit = _keyword_hit(answer, case.expect_keywords) if not refused else False
    if case.expect_sources and not case.expect_keywords:
        passed = not refused and citation_hit
    elif case.expect_keywords and not case.expect_sources:
        passed = not refused and keyword_hit
    else:
        passed = not refused and citation_hit and keyword_hit

    return CaseResult(
        question=case.question,
        should_refuse=False,
        actual_status=status,
        cited_sources=cited_sources,
        expect_sources=list(case.expect_sources),
        citation_hit=citation_hit if case.expect_sources else None,
        keyword_hit=keyword_hit if case.expect_keywords else None,
        passed=passed,
        note=case.note,
    )


def summarize(results: list[CaseResult]) -> EvalSummary:
    """把逐条结果汇总成指标。"""
    total = len(results)
    passed = sum(1 for r in results if r.passed)

    refuse_cases = [r for r in results if r.should_refuse]
    answer_cases = [r for r in results if not r.should_refuse]

    refusal_accuracy = _ratio(
        sum(1 for r in refuse_cases if r.actual_status == "refused"),
        len(refuse_cases),
    )
    false_refusal_rate = _ratio(
        sum(1 for r in answer_cases if r.actual_status == "refused"),
        len(answer_cases),
    )

    citation_cases = [r for r in answer_cases if r.citation_hit is not None]
    citation_hit_rate = _ratio(
        sum(1 for r in citation_cases if r.citation_hit),
        len(citation_cases),
    )

    precision_cases = [r for r in answer_cases if r.actual_status != "refused" and r.expect_sources]
    total_citations = sum(len(r.cited_sources) for r in precision_cases)
    hit_citations = sum(
        sum(
            1 for c in r.cited_sources
            if any(exp.lower() in c.lower() or c.lower() in exp.lower() for exp in r.expect_sources)
        )
        for r in precision_cases
    )
    citation_precision = _ratio(hit_citations, total_citations)

    keyword_cases = [r for r in answer_cases if r.keyword_hit is not None]
    keyword_hit_rate = _ratio(
        sum(1 for r in keyword_cases if r.keyword_hit),
        len(keyword_cases),
    )

    return EvalSummary(
        total=total,
        pass_rate=_ratio(passed, total) or 0.0,
        refusal_accuracy=refusal_accuracy,
        false_refusal_rate=false_refusal_rate,
        citation_hit_rate=citation_hit_rate,
        citation_precision=citation_precision,
        keyword_hit_rate=keyword_hit_rate,
        results=results,
    )
