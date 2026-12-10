"""端到端冒烟测试：用 MockLLM + MockEmbedding 跑通导入→索引→检索→Agent 全流程，无需 API Key。

运行：python tests/smoke_test.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

# 允许直接运行脚本时导入包
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llama_index.core import Settings, VectorStoreIndex  # noqa: E402
from llama_index.core.embeddings import MockEmbedding  # noqa: E402
from llama_index.core.llms import MockLLM  # noqa: E402

from knowledge_qa.agent import build_agent  # noqa: E402
from knowledge_qa.config import Settings as AppSettings  # noqa: E402
from knowledge_qa.indexing import KnowledgeIndex  # noqa: E402
from knowledge_qa.ingestion import NotesSource  # noqa: E402


def main() -> None:
    print("=== 1. 配置 Mock 模型 ===")
    Settings.llm = MockLLM(max_tokens=64)
    Settings.embed_model = MockEmbedding(embed_dim=8)
    print("✓ MockLLM + MockEmbedding 就绪")

    print("\n=== 2. 导入示例笔记 ===")
    notes_dir = Path(__file__).resolve().parents[1] / "examples" / "sample_notes"
    docs = NotesSource(notes_dir).load_normalized()
    assert docs, "没有导入任何文档"
    print(f"✓ 导入 {len(docs)} 篇文档，来源类型: {docs[0].metadata['source_type']}")

    print("\n=== 3. 构建索引 ===")
    with tempfile.TemporaryDirectory() as tmp:
        app_settings = AppSettings(
            storage_dir=Path(tmp),
            similarity_top_k=6,
            similarity_threshold=0.0,  # Mock 分数低，放低阈值
        )
        index_manager = KnowledgeIndex(app_settings)
        index = index_manager.build(docs)
        assert isinstance(index, VectorStoreIndex)
        assert index_manager.exists()
        print(f"✓ 索引构建并持久化完成：{tmp}")

        print("\n=== 4. 加载索引 ===")
        loaded = KnowledgeIndex(app_settings).load()
        assert loaded is not None
        print("✓ 索引可从磁盘重新加载")

        print("\n=== 5. 构建 LangGraph Agent ===")
        graph = build_agent(loaded, Settings.llm, app_settings)
        print("✓ Agent 图编译成功")

        print("\n=== 6. 执行问答 ===")
        result = graph.invoke(
            {
                "question": "项目生命周期有几个阶段？",
                "hits": [],
                "relevant": False,
                "answer": "",
                "citations": [],
                "citation_valid": False,
                "retries": 0,
            }
        )
        print(f"✓ 流程执行完成，状态: {result.get('status')}")
        print(f"  检索命中: {len(result.get('hits', []))} 条")
        print(f"  回答: {result.get('answer', '')[:80]}")

    print("\n=== 全部通过 ✓ ===")


if __name__ == "__main__":
    main()
