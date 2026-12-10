"""Streamlit Web 界面：导入资料 + 问答 + 来源引用展示。

启动：streamlit run src/knowledge_qa/app.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import streamlit as st

from .config import settings
from .service import KnowledgeService

st.set_page_config(page_title="知识库问答 Agent", page_icon="📚", layout="wide")
st.title("📚 知识库问答 Agent")
st.caption("导入文档 / 网页 / 笔记，提问时给出页码与原文引用")


@st.cache_resource(show_spinner="正在加载知识库…")
def get_service() -> KnowledgeService:
    return KnowledgeService()


service = get_service()

# ---- 侧边栏：导入资料 ----
with st.sidebar:
    st.header("导入资料")
    source_type = st.radio("来源类型", ["本地文档", "网页链接", "笔记文件夹"])

    if source_type == "本地文档":
        uploads = st.file_uploader(
            "选择 PDF / Word / Markdown / TXT",
            type=["pdf", "docx", "md", "txt"],
            accept_multiple_files=True,
        )
        if st.button("导入") and uploads:
            paths = []
            for f in uploads:
                p = Path(tempfile.gettempdir()) / f.name
                p.write_bytes(f.getbuffer())
                paths.append(p)
            with st.spinner("正在解析并索引…"):
                count = service.import_sources(paths=paths, rebuild=not service.index)
            st.success(f"已导入 {count} 篇文档")

    elif source_type == "网页链接":
        url_text = st.text_area("每行一个 URL")
        if st.button("导入") and url_text.strip():
            urls = [u.strip() for u in url_text.splitlines() if u.strip()]
            with st.spinner("正在抓取并索引…"):
                count = service.import_sources(urls=urls, rebuild=not service.index)
            st.success(f"已导入 {count} 篇网页")

    else:
        folder = st.text_input("Markdown 文件夹路径", str(settings.raw_dir))
        if st.button("导入") and folder:
            with st.spinner("正在解析笔记…"):
                count = service.import_sources(
                    notes_folder=folder, rebuild=not service.index
                )
            st.success(f"已导入 {count} 篇笔记")

    st.divider()
    st.info("提示：首次导入会下载 BGE embedding 模型，请耐心等待。")

# ---- 主区：问答 ----
st.subheader("提问")
question = st.text_input("输入你的问题", placeholder="例如：这篇文章的核心方法是什么？")

if st.button("提问", type="primary") and question.strip():
    with st.spinner("正在检索与生成…"):
        result = service.ask(question.strip())

    if result.status == "refused":
        st.warning(result.message)
    else:
        st.markdown("### 回答")
        st.markdown(result.answer)

        if result.citations:
            st.markdown("### 引用来源")
            for c in result.citations:
                loc = f"，第 {c['page_label']} 页" if c.get("page_label") else ""
                with st.expander(f"[{c['index']}] {c['source_name']}{loc}"):
                    st.caption("原文片段")
                    st.write(c["quote"])
