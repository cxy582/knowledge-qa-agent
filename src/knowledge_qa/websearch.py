"""零依赖联网搜索：知识库无答案时的外部取证。

设计取舍：
- **零新增依赖**：标准库 urllib + 正则解析搜索结果页，不引入搜索 SDK / 浏览器。
- **国内可达**：默认走 cn.bing.com 的 HTML 结果页（实测可稳定返回中文结果），
  解析失败时再尝试 Bing 的 RSS 结果接口；两者都失败则安静返回空列表。
- **证据可用**：除标题 / 链接 / 摘要外，可选抓取前几条页面正文，
  让 LLM 有足够材料生成带引用的答案；单页失败不影响其它证据。
- **来源清晰**：每条证据都带 URL 与标题，服务层统一标记 ``origin="web"``，
  与知识库引用区分。

网络访问会自动使用进程环境中的 http_proxy / https_proxy。
"""

from __future__ import annotations

import html as html_lib
import re
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_BING_HTML = "https://cn.bing.com/search?q={q}"
_BING_RSS = "https://www.bing.com/search?format=rss&q={q}"

_TAG = re.compile(r"<[^>]+>")
_SCRIPT = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.S | re.I)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_B_ALGO = re.compile(r'<li class="b_algo".*?(?=<li class="b_algo"|</ol>)', re.S)
_H2_A = re.compile(r'<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>', re.S)
_P = re.compile(r"<p[^>]*>(.*?)</p>", re.S)
_RSS_ITEM = re.compile(r"<item>(.*?)</item>", re.S)
_RSS_FIELD = lambda name: re.compile(rf"<{name}>(.*?)</{name}>", re.S)  # noqa: E731


def _clean(raw: str) -> str:
    """去标签、反转义、压缩空白。"""
    text = html_lib.unescape(_TAG.sub(" ", raw or ""))
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class WebEvidence:
    """一条外部证据。"""

    index: int
    title: str
    url: str
    snippet: str = ""
    content: str = ""
    origin: str = "web"

    def to_dict(self) -> dict:
        return {
            "index": self.index,
            "source_name": self.title or self.url,
            "title": self.title,
            "url": self.url,
            "text": self.content or self.snippet,
            "snippet": self.snippet,
            "origin": self.origin,
        }


@dataclass
class SearchOutcome:
    """一次联网取证的完整结果，便于上层区分「无结果」与「出错」。"""

    evidences: list[WebEvidence] = field(default_factory=list)
    query: str = ""
    engine: str = ""
    error: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.evidences)


class WebSearcher:
    """联网搜索取证器。"""

    def __init__(self, top_k: int = 3, timeout: float = 8.0, fetch_pages: bool = True) -> None:
        self.top_k = max(1, min(top_k, 8))
        self.timeout = timeout
        self.fetch_pages = fetch_pages

    def _get(self, url: str) -> str:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": _UA,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.7",
            },
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read(1_200_000)
        charset = "utf-8"
        head = raw[:2048].decode("ascii", errors="ignore").lower()
        m = re.search(r'charset=["\']?([\w-]+)', head)
        if m:
            charset = m.group(1)
        return raw.decode(charset, errors="replace")

    def _parse_html(self, page: str) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for block in _B_ALGO.findall(page):
            m = _H2_A.search(block)
            if not m:
                continue
            url = html_lib.unescape(m.group(1)).strip()
            if not url.startswith(("http://", "https://")):
                continue
            title = _clean(m.group(2))
            p = _P.search(block)
            snippet = _clean(p.group(1)) if p else ""
            if title:
                out.append((title, url, snippet))
        return out

    def _parse_rss(self, page: str) -> list[tuple[str, str, str]]:
        out: list[tuple[str, str, str]] = []
        for item in _RSS_ITEM.findall(page):
            def pick(name: str) -> str:
                m = _RSS_FIELD(name).search(item)
                return _clean(m.group(1)) if m else ""

            title, url, desc = pick("title"), pick("link"), pick("description")
            if title and url.startswith(("http://", "https://")):
                out.append((title, url, desc))
        return out

    def search(self, query: str) -> SearchOutcome:
        """搜索并返回去重后的前 top_k 条证据（不会抛异常）。"""
        q = (query or "").strip()
        if not q:
            return SearchOutcome(query=q, error="空查询")
        encoded = urllib.parse.quote_plus(q)
        errors: list[str] = []
        for engine, url_tpl, parser in (
            ("cn.bing", _BING_HTML, self._parse_html),
            ("bing-rss", _BING_RSS, self._parse_rss),
        ):
            try:
                page = self._get(url_tpl.format(q=encoded))
                hits = parser(page)
            except Exception as exc:  # noqa: BLE001 - 网络失败时安静降级
                errors.append(f"{engine}: {exc}")
                continue
            seen: set[str] = set()
            results: list[tuple[str, str, str]] = []
            for title, url, snippet in hits:
                if url in seen:
                    continue
                seen.add(url)
                results.append((title, url, snippet))
                if len(results) >= self.top_k:
                    break
            if results:
                return SearchOutcome(
                    evidences=self._build(results), query=q, engine=engine
                )
        return SearchOutcome(query=q, error="; ".join(errors[-2:]) or "未找到搜索结果")

    def _build(self, results: list[tuple[str, str, str]]) -> list[WebEvidence]:
        # 并行抓正文：串行时每个站点都可能吃满超时，联网兜底会明显变慢
        contents = [""] * len(results)
        if self.fetch_pages and results:
            with ThreadPoolExecutor(max_workers=min(4, len(results))) as pool:
                futures = [pool.submit(self.fetch_page_text, item[1]) for item in results]
                for i, future in enumerate(futures):
                    try:
                        contents[i] = future.result(timeout=self.timeout + 3)
                    except Exception:  # noqa: BLE001 - 单页失败不影响其它证据
                        contents[i] = ""
        return [
            WebEvidence(
                index=i, title=title, url=url, snippet=snippet, content=contents[i - 1]
            )
            for i, (title, url, snippet) in enumerate(results, start=1)
        ]

    def fetch_page_text(self, url: str, limit: int = 3000) -> str:
        """抓取页面纯文本；失败返回空串（摘要仍可用）。"""
        try:
            page = self._get(url)
        except Exception:  # noqa: BLE001
            return ""
        page = _COMMENT.sub(" ", page)
        page = _SCRIPT.sub(" ", page)
        return _clean(page)[:limit]
