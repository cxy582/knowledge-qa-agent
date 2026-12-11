"""联网取证模块测试：解析、去重、降级，不触碰真实网络。"""

from __future__ import annotations

from unittest.mock import patch

from knowledge_qa.websearch import WebEvidence, WebSearcher

SAMPLE_HTML = """
<ol id="b_results">
  <li class="b_algo"><h2><a href="https://a.example.com/x">标题 A</a></h2><p>摘要 A 内容</p></li>
  <li class="b_algo"><h2><a href="https://b.example.com/y">标题 B</a></h2><p>摘要 B 内容</p></li>
  <li class="b_algo"><h2><a href="https://a.example.com/x">重复链接</a></h2><p>重复</p></li>
  <li class="b_algo"><h2><a href="https://c.example.com/z">标题 C</a></h2><p>摘要 C 内容</p></li>
</ol>
"""
SAMPLE_RSS = """
<rss><channel>
  <item><title>RSS 标题</title><link>https://rss.example.com/p</link><description>RSS 摘要</description></item>
</channel></rss>
"""


def test_parse_html_results_and_dedupe() -> None:
    s = WebSearcher(top_k=3, fetch_pages=False)
    with patch.object(s, "_get", return_value=SAMPLE_HTML):
        out = s.search("测试问题")
    assert out.ok
    assert out.engine == "cn.bing"
    assert out.query == "测试问题"
    assert [e.url for e in out.evidences] == [
        "https://a.example.com/x", "https://b.example.com/y", "https://c.example.com/z"
    ]
    assert out.evidences[0].title == "标题 A"
    assert out.evidences[0].snippet == "摘要 A 内容"


def test_top_k_limits_results() -> None:
    s = WebSearcher(top_k=2, fetch_pages=False)
    with patch.object(s, "_get", return_value=SAMPLE_HTML):
        out = s.search("测试")
    assert len(out.evidences) == 2


def test_rss_fallback_when_html_fails() -> None:
    s = WebSearcher(top_k=3, fetch_pages=False)
    calls = []

    def fake_get(url):
        calls.append(url)
        if "format=rss" in url:
            return SAMPLE_RSS
        raise OSError("HTML 引擎不可达")

    with patch.object(s, "_get", side_effect=fake_get):
        out = s.search("测试")
    assert out.ok
    assert out.engine == "bing-rss"
    assert out.evidences[0].url == "https://rss.example.com/p"


def test_no_results_reports_error_without_raising() -> None:
    s = WebSearcher(top_k=3, fetch_pages=False)
    with patch.object(s, "_get", side_effect=OSError("网络不通")):
        out = s.search("测试")
    assert not out.ok
    assert out.evidences == []
    assert "网络不通" in out.error


def test_evidence_origin_is_web() -> None:
    d = WebEvidence(index=1, title="标题", url="https://x.example.com", snippet="摘要").to_dict()
    assert d["origin"] == "web"
    assert d["url"] == "https://x.example.com"
    assert d["text"] == "摘要"


def test_build_maps_parallel_page_content_to_right_evidence() -> None:
    s = WebSearcher(top_k=3, fetch_pages=True)
    with patch.object(s, "fetch_page_text", side_effect=lambda url: "正文:" + url) as mocked:
        evs = s._build([("A", "https://a.example.com", "s1"), ("B", "https://b.example.com", "s2")])
    assert [e.content for e in evs] == ["正文:https://a.example.com", "正文:https://b.example.com"]
    assert mocked.call_count == 2


def test_fetch_page_text_failure_is_quiet() -> None:
    s = WebSearcher(top_k=1, fetch_pages=True)
    with patch.object(s, "_get", side_effect=OSError("页面被拦")):
        assert s.fetch_page_text("https://x.example.com") == ""
