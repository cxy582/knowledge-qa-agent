"""评测模块单元测试：指标计算全部为纯函数，无需 LLM / 知识库。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from knowledge_qa.eval.dataset import EvalCase, EvalDataset
from knowledge_qa.eval.metrics import evaluate_case, summarize
from knowledge_qa.eval.runner import write_report


@dataclass
class FakeAnswer:
    """模拟 AnswerResult。"""

    status: str
    answer: str = ""
    citations: list[dict] = field(default_factory=list)


def _cite(name: str) -> dict:
    return {"index": 1, "source_name": name, "quote": "..."}


def test_evaluate_answer_case_hit() -> None:
    case = EvalCase(
        question="RAG 是什么？",
        expect_sources=["RAG技术笔记.md"],
        expect_keywords=["检索增强"],
    )
    answer = FakeAnswer(
        status="ok",
        answer="RAG 是检索增强生成技术。",
        citations=[_cite("RAG技术笔记.md")],
    )
    result = evaluate_case(case, answer)
    assert result.passed is True
    assert result.citation_hit is True
    assert result.keyword_hit is True


def test_evaluate_answer_case_wrong_source_fails() -> None:
    """引用了错误来源时不能通过。"""
    case = EvalCase(question="RAG 是什么？", expect_sources=["RAG技术笔记.md"])
    answer = FakeAnswer(status="ok", answer="随便", citations=[_cite("项目管理入门.md")])
    result = evaluate_case(case, answer)
    assert result.passed is False
    assert result.citation_hit is False


def test_evaluate_refusal_case() -> None:
    case = EvalCase(question="库外问题？", should_refuse=True)
    assert evaluate_case(case, FakeAnswer(status="refused")).passed is True
    assert evaluate_case(case, FakeAnswer(status="ok", answer="编造")).passed is False


def test_evaluate_answer_case_refused_is_failure() -> None:
    case = EvalCase(question="库内问题？", expect_keywords=["检索"])
    assert evaluate_case(case, FakeAnswer(status="refused")).passed is False


def test_summarize_metrics() -> None:
    results = [
        evaluate_case(
            EvalCase(question="q1", expect_sources=["A.md"], expect_keywords=["x"]),
            FakeAnswer(status="ok", answer="x", citations=[{"source_name": "A.md"}, {"source_name": "B.md"}]),
        ),
        evaluate_case(EvalCase(question="q2", should_refuse=True), FakeAnswer(status="refused")),
        evaluate_case(EvalCase(question="q3", should_refuse=True), FakeAnswer(status="ok", answer="编")),
    ]
    s = summarize(results)
    assert s.total == 3
    assert s.refusal_accuracy == 0.5
    assert s.citation_hit_rate == 1.0
    # 两条引用中只有一条命中期望来源 A.md
    assert s.citation_precision == 0.5
    assert s.keyword_hit_rate == 1.0
    assert abs(s.pass_rate - 2 / 3) < 1e-9


def test_dataset_load_and_report(tmp_path: Path) -> None:
    dataset_file = tmp_path / "set.json"
    dataset_file.write_text(
        '{"name":"T","cases":[{"question":"q","expect_sources":["A.md"]}]}',
        encoding="utf-8",
    )
    ds = EvalDataset.load(dataset_file)
    assert ds.name == "T"
    assert len(ds.cases) == 1

    summary = summarize([evaluate_case(ds.cases[0], FakeAnswer(status="refused"))])
    json_path, md_path = write_report(summary, ds, tmp_path / "reports")
    assert json_path.is_file() and md_path.is_file()
    assert "综合通过率" in md_path.read_text(encoding="utf-8")
