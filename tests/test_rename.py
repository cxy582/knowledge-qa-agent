"""文档重命名测试：验证 source_name 修改能持久化到索引。"""

from __future__ import annotations

import dataclasses
import shutil
from pathlib import Path

import pytest

from knowledge_qa import config as config_mod


@pytest.fixture()
def isolated_service(tmp_path: Path):
    """把 storage 复制到临时目录，避免测试污染真实知识库。"""
    import knowledge_qa.service as svc

    storage = tmp_path / "storage"
    shutil.copytree(config_mod.settings.storage_dir, storage)
    fake = dataclasses.replace(
        config_mod.settings,
        storage_dir=storage,
        raw_dir=tmp_path / "raw",
        data_dir=tmp_path,
    )
    saved = svc.settings
    svc.settings = fake
    try:
        yield svc.KnowledgeService()
    finally:
        svc.settings = saved


def test_rename_persists_and_updates_stats(isolated_service) -> None:
    svc = isolated_service
    before = [s["name"] for s in svc.stats()["sources"]]
    assert "项目管理入门.md" in before

    result = svc.rename_source("项目管理入门.md", "项目管理-重命名测试.md")
    assert result["renamed"] == 1
    assert "项目管理-重命名测试.md" in [s["name"] for s in svc.stats()["sources"]]

    # 新实例从磁盘重读，确认真的持久化了
    import knowledge_qa.service as svc_mod

    reloaded = svc_mod.KnowledgeService()
    names = [s["name"] for s in reloaded.stats()["sources"]]
    assert "项目管理入门.md" not in names
    assert "项目管理-重命名测试.md" in names
    assert reloaded.document("项目管理-重命名测试.md")["found"] is True


def test_rename_rejects_duplicate_and_empty(isolated_service) -> None:
    with pytest.raises(ValueError, match="已存在同名文档"):
        isolated_service.rename_source("RAG技术笔记.md", "项目管理入门.md")
    with pytest.raises(ValueError, match="新文档名不能为空"):
        isolated_service.rename_source("RAG技术笔记.md", "   ")
    with pytest.raises(FileNotFoundError, match="没有文档"):
        isolated_service.rename_source("不存在的文档.md", "新名字.md")
