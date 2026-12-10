"""模型配置：集中设置 LLM 与 Embedding，供全局复用。"""

from __future__ import annotations

from llama_index.core import Settings
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.llms import LLM
from llama_index.llms.deepseek import DeepSeek

from .config import Settings as AppSettings


def build_llm(settings: AppSettings) -> LLM:
    """构造 DeepSeek LLM（OpenAI 兼容协议）。"""
    return DeepSeek(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        api_base=settings.deepseek_base_url,
        temperature=0.1,
    )


def build_embed_model(settings: AppSettings) -> BaseEmbedding:
    """构造本地 BGE 中文 Embedding（首次运行下载模型）。

    延迟导入：避免未安装 huggingface 依赖时整个模块不可用。
    """
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    # 只读本地缓存，避免每次启动都去 HuggingFace 校验模型文件而触发 429 限流；
    # 模型缓存已随项目首次运行下载完成。ASR 模型仍保持联网，以便按需下载不同尺寸。
    return HuggingFaceEmbedding(
        model_name=settings.embed_model_name,
        local_files_only=True,
    )


def configure_models(settings: AppSettings) -> None:
    """将模型注入 LlamaIndex 全局 Settings。"""
    settings.validate()
    Settings.llm = build_llm(settings)
    Settings.embed_model = build_embed_model(settings)
    Settings.chunk_size = settings.chunk_size
    Settings.chunk_overlap = settings.chunk_overlap
