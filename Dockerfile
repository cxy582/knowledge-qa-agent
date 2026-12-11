# syntax=docker/dockerfile:1
# 知识库问答 Agent —— 零依赖可视化工作台容器镜像
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

# ffmpeg：视频 / 音频抽取音频用；ca-certificates：HTTPS 下载模型与网页导入
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 只复制安装所需内容，依赖不变时可复用构建缓存层
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[media]"

# 示例笔记与评测集（eval 默认读取 examples/eval_set.json）
COPY examples ./examples

# 数据与密钥一律通过 env_file / volume 注入，不打包进镜像
RUN mkdir -p /app/data/raw /app/data/storage /app/data/models/whisper

EXPOSE 8765

# 与 docker-compose.yml 中的 healthcheck 等价，供 docker run 直接使用
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/api/health', timeout=3)" || exit 1

CMD ["knowledge-qa", "dashboard", "--host", "0.0.0.0", "--port", "8765", "--no-browser"]
