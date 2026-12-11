"""库外联网兜底测试：状态、来源标注与开关，全部 mock 掉网络与 LLM。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from knowledge_qa.service import KnowledgeService
from knowledge_qa.websearch import SearchOutcome, WebEvidence

EVIDENCES = [
    WebEvidence(index=1, title="LangGraph 入门", url="https://a.example.com/x", snippet="编排框架"),
    WebEvidence(index=2, title="LangGraph 文档", url="https://b.example.com/y", snippet="状态机"),
]
ANSWER = "以下信息来自联网搜索，不在你的知识库中。LangGraph 是编排框架 [1]，支持状态机 [2]。"


def _service(refused: bool = True) -> KnowledgeService:
    svc = KnowledgeService.__new__(KnowledgeService)
    svc._index = SimpleNamespace(docstore=SimpleNamespace(docs={}))
    svc.index_manager = SimpleNamespace(load=lambda: svc._index)
    svc._graph = SimpleNamespace(
        invoke=lambda _: {
            "status": "refused" if refused else "ok",
            "answer": "" if refused else "知识库答案 [1]",
            "citations": [],
            "message": "知识库中没有足够信息回答这个问题",
            "hits": [],
            "retries": 0,
            "debug": {"best_vector_score": 0.1},
        }
    )
    return svc


def _fake_search(*_args, **_kwargs):
    return SearchOutcome(evidences=EVIDENCES, query="问题", engine="cn.bing")


def _llm():
    return SimpleNamespace(complete=lambda _prompt: SimpleNamespace(text=ANSWER))


def test_refused_triggers_web_answer_with_source_marking() -> None:
    svc = _service(refused=True)
    with (
        patch("knowledge_qa.websearch.WebSearcher.search", side_effect=_fake_search),
        patch("knowledge_qa.service.Settings", SimpleNamespace(llm=_llm())),
    ):
        result = svc.ask("LangGraph 是什么？", web_fallback=True)
    assert result.status == "ok"
    assert result.source == "web"
    assert "不在你的知识库中" in result.answer
    assert [c["origin"] for c in result.citations] == ["web", "web"]
    assert result.citations[0]["url"] == "https://a.example.com/x"
    assert result.debug["web_search"]["engine"] == "cn.bing"
    assert result.debug["origin"] == "web"
    assert result.debug["hits"][0]["origin"] == "web"


def test_web_fallback_disabled_keeps_refusal() -> None:
    svc = _service(refused=True)
    with patch("knowledge_qa.websearch.WebSearcher.search", side_effect=_fake_search) as mocked:
        result = svc.ask("库外问题", web_fallback=False)
    assert result.status == "refused"
    assert result.source == "none"
    mocked.assert_not_called()


def test_knowledge_base_answer_is_marked_as_local() -> None:
    svc = _service(refused=False)
    with patch("knowledge_qa.websearch.WebSearcher.search", side_effect=_fake_search) as mocked:
        result = svc.ask("库内问题", web_fallback=True)
    assert result.status == "ok"
    assert result.source == "knowledge_base"
    mocked.assert_not_called()


def test_no_search_results_returns_clear_refusal() -> None:
    svc = _service(refused=True)
    empty = SearchOutcome(query="问题", error="未找到搜索结果")
    with patch("knowledge_qa.websearch.WebSearcher.search", return_value=empty):
        result = svc.ask("冷门问题", web_fallback=True)
    assert result.status == "refused"
    assert result.source == "none"
    assert "联网搜索" in result.message
    assert result.debug["web_search"]["result_count"] == 0
