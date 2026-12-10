"""导入层测试：验证三类来源产出的 Document 都带统一来源元数据。"""

from pathlib import Path

from knowledge_qa.ingestion import NotesSource
from knowledge_qa.ingestion.media import normalize_url


def test_notes_source_metadata(tmp_path: Path) -> None:
    """笔记导入应保留 source_type=note 与文件名。"""
    note = tmp_path / "测试笔记.md"
    note.write_text("# 标题\n\n这是一段测试内容。", encoding="utf-8")

    docs = NotesSource(tmp_path).load_normalized()

    assert len(docs) >= 1
    assert all(d.metadata["source_type"] == "note" for d in docs)
    assert any(d.metadata["source_name"] == "测试笔记.md" for d in docs)
    assert all(d.doc_id for d in docs)


def test_normalize_url_accepts_common_paste_formats() -> None:
    """用户粘贴 B 站链接时可能省略协议、带引号或用 BV 号/短链。"""
    assert normalize_url("www.bilibili.com/video/BV1xx411c7mD") == (
        "https://www.bilibili.com/video/BV1xx411c7mD"
    )
    assert normalize_url("b23.tv/AbCdEf") == "https://b23.tv/AbCdEf"
    assert normalize_url("BV1xx411c7mD") == "https://www.bilibili.com/video/BV1xx411c7mD"
    assert normalize_url('  "https://example.com/a.mp4"  ') == "https://example.com/a.mp4"
    assert normalize_url("https://example.com/a.mp4") == "https://example.com/a.mp4"


def test_normalize_url_rejects_non_url_text() -> None:
    """非链接文本应报错，而不是被误补成 URL 送去下载。"""
    import pytest

    with pytest.raises(ValueError, match="无法识别的链接"):
        normalize_url("随便粘贴的一段文字")
