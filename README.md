# 知识库问答 Agent

> 导入你自己的文档 / 网页 / 笔记 / 视频 / 音频，然后提问——每个答案都带来源引用（PDF 精确到页码，视频精确到时间并可跳转播放），找不到依据时明确拒答。

这是一个面向中文场景的**通用知识库问答 Agent**。它基于 LlamaIndex + LangGraph，把「检索增强生成（RAG）」和「Agent 编排」结合起来，重点解决传统问答系统两个痛点：**答案不可溯源**、**不知道时还在编**。

## ✨ 特性

- **多来源导入**：本地文档（PDF / Word / Markdown / TXT）、网页链接、Obsidian / Notion 笔记文件夹，以及**视频 / 音频**（自动抽音频并转写成带时间戳的文本）。
- **视频知识库**：回答带 `[1]` 角标与时间窗口，点「播放片段」直接跳到原视频对应秒数；也支持把外部转写稿注入同一套时间戳检索。
- **来源溯源**：回答中每个论断都标注 `[1] [2]`，可追溯到具体文件与页码 / 视频时间。
- **拒答 + 联网兜底**：库内没有依据或引用校验失败时，可自动联网搜索取证并作答，答案明确标注「知识库」还是「联网搜索」；也可一键关掉，退回严格拒答。
- **混合检索**：向量语义检索 + BM25 关键词检索，RRF 融合，命中率更高。
- **可控编排**：LangGraph 状态机管理「改写 → 检索 → 生成 → 引用校验 → 重试/拒答」全流程。
- **中文优化**：默认使用 DeepSeek 模型 + 本地 BGE 中文 Embedding。
- **可视化工作台**：零依赖 Web 界面，实时展示相关度阈值、检索证据与 Agent 流程；答案角标可点击定位到原文片段。
- **多任务会话**：顶部任务栏可新建 / 切换 / 重命名 / 关闭任务，每个任务独立保存问答与证据，刷新页面不丢失。
- **文档即时查阅**：左栏双击已导入的文档，弹出独立窗口查看原文，支持打印；每篇文档一个窗口，方便对照。
- **本机文件选择器**：点按钮打开系统文件对话框选文件 / 文件夹，无需手输路径，选完自动导入。
- **跨文档对比**：开启「对比模式」后强制从多篇文档取证，生成带来源引用的结构化对比答案。
- **知识图谱可视化**：自动抽取文档—概念关联并绘制关系图，点击节点高亮邻居。
- **可量化评测**：内置评测集与引用准确率指标，一条命令输出通过率、拒答准确率、引用命中率等报告。
- **一键容器部署**：Dockerfile + docker-compose，密钥 / 数据 / 模型缓存全部外挂，附带健康检查与零依赖文档站。
- **单文档思维导图**：每篇文档单独打开一张导图，概念左右分列、互不堆叠，可同时开多个窗口对照。
- **零依赖联网搜索**：标准库解析搜索结果页并抓取正文，不引入搜索 SDK；来源、链接与开关全程可控。

## 🏗️ 架构

```
用户提问
   ↓
[LangGraph 编排]
  查询改写 → 混合检索 → 相关性判定 → 生成答案 → 引用校验 → 重试/拒答
                          ↓
                   [LlamaIndex 知识层]
                  PDF 解析 · 分块 · 向量 + BM25 索引
                          ↓
                   DeepSeek LLM · 本地 BGE Embedding
```

## 🚀 快速开始

### 1. 安装

```bash
cd knowledge_qa_agent
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[media,dev]"   # media 提供视频/音频转写；不需要视频功能时用 ".[dev]"
```

### 2. 配置

```bash
cp .env.example .env
# 编辑 .env，填入 DeepSeek API Key
```

> **国内用户提示**：首次运行会下载 BGE 模型，如果 HuggingFace 访问失败，可设置镜像：
> ```bash
> # Linux / macOS
> export HF_ENDPOINT=https://hf-mirror.com
> # Windows PowerShell
> $env:HF_ENDPOINT="https://hf-mirror.com"
> ```
>
> 模型下载完成后可继续联网校验；**首次下载或缓存不完整时不要设 `HF_HUB_OFFLINE=1`**，否则会报「Cannot find an appropriate cached snapshot」。`.env` 里已预置 `HF_HUB_OFFLINE=0`，遇到旧配置残留时把它改回 0 并重启服务即可。

**国内 B 站视频导入实测**：若导入时报上述缓存错误，通常是 HuggingFace 直连 502 导致模型未下载成功。`.env` 预置 `HF_ENDPOINT=https://hf-mirror.com`，并把下载好的模型缓存到 `data/models/whisper`，重新启动服务后再次导入即可。

> **关于 `SIMILARITY_THRESHOLD`**：它比较的是 BGE 的**原始余弦相似度**（0~1），不是混合检索的 RRF 排名分（约 0.03）。默认 `0.30`；调高更严格、更容易拒答，调低则更容易作答但可能引入无关内容。中文笔记场景实测：相关问题约 `0.55~0.60`，无关问题约 `0.22~0.29`。

> **视频转写模型**：`.env` 中 `ASR_MODEL_SIZE=small`（中文较准，首次需下载约 500MB），赶时间可改 `tiny`；`ASR_LANGUAGE=zh` 可改 `en` 或留空自动检测。模型缓存在 `data/models/whisper/`，国内下载同样建议先设 `HF_ENDPOINT`。

### 3. 导入资料

**推荐用可视化界面**：左侧「导入资料」区点 **选择文件** 或 **选择文件夹**，会打开系统文件对话框，选完自动上传并导入，**不用手动输入路径**。

- 支持 PDF / Word / Markdown / TXT，可多选；选文件夹会保留子目录结构
- 单文件上限 20MB，单次最多 200 个；非文档文件自动跳过
- 上传内容保存在 `data/raw/uploads/`（已被 `.gitignore` 忽略，不会进仓库）
- 重复导入同一文件会新增片段，需要整体替换时勾选「重建索引」

命令行方式同样可用：

```bash
# 本地文档
knowledge-qa import --path ./我的资料.pdf

# 网页链接
knowledge-qa import --url https://example.com/article

# 笔记文件夹
knowledge-qa import --notes ./obsidian-vault

# 混合导入 + 重建索引
knowledge-qa import --path ./doc.pdf --url https://example.com --rebuild

# 视频 / 音频：本地文件
knowledge-qa media --path ./讲座.mp4 --model small --language zh

# 视频链接（直链或 B 站 / YouTube 等站点链接）
knowledge-qa media --url "https://www.bilibili.com/video/BVxxxxxx"

# 链接可省略 https://，也支持 b23.tv 短链和纯 BV 号，会自动补全：
knowledge-qa media --url "www.bilibili.com/video/BVxxxxxx"
knowledge-qa media --url "BV1xx411c7mD"
```

视频入库链路：`ffmpeg` 抽 16kHz 单声道音频 → faster-whisper 转写 → 按约 380 字 / 45 秒分组 → 每组带 `start_time` / `end_time` 元数据入索引。临时音频放在 `data/raw/media/_audio/`，上传的原视频放在 `data/raw/media/uploads/`，均不进 Git。

### 4. 提问

```bash
knowledge-qa ask "这个项目的技术路线是什么？"
```

> 若提示找不到 `knowledge-qa` 命令（某些 Windows 环境的 Scripts 目录未加入 PATH），用等价写法：
> `python -m knowledge_qa.cli ask "..."`，`import` / `serve` 同理。

真实运行示例（导入 `examples/sample_notes` 后）：

```text
$ knowledge-qa ask "混合检索相比单一检索有什么优势？为什么要求答案标注引用？"

混合检索的优势：向量检索擅长语义匹配，BM25 关键词检索擅长精确词项匹配，
把两者结合（混合检索），再用倒数排名融合（RRF）合并结果，通常比单一检索效果更好 [1]。

要求答案标注引用的原因：大语言模型会产生"幻觉"，即编造看似合理但实际错误的内容；
在 RAG 系统中要求模型为每个论断标注来源编号，可以显著降低幻觉风险 [1]。

--- 引用来源 ---
[1] RAG技术笔记.md
```

### 库外问题：自动联网取证并标注来源（v1.2）

默认开启：知识库拒答 / 引用校验失败时，系统自动联网搜索，抓取结果页正文，只依据这些材料生成带引用答案，并**明确标注来源**。

```text
$ knowledge-qa ask "LangGraph 是什么？"
[来源：网络搜索]
以下信息来自联网搜索，不在你的知识库中。

LangGraph 是由 LangChain 团队开发的低层级 Agent 编排框架……[2]

--- 引用来源 ---
[2] LangGraph 入门教程 | 菜鸟教程（网络）
    https://www.runoob.com/ai-agent/langgraph-quick-start.html
```

界面上：答案头部有「知识库 / 联网搜索」徽章，网络引用角标用琥珀色区分，右栏证据卡标「网络」并可点「打开原文 ↗」；输入框上方的 **库外联网** 开关可随时关闭（浏览器会记住）。API 返回 `source`（`knowledge_base` / `web` / `none`）与每条引用的 `origin`、`url`；`POST /api/ask` 可传 `web_fallback: false`。

关闭联网（CLI `--no-web`、界面关开关、或 `.env` 设 `WEB_FALLBACK=0`）后，仍是原来的严格拒答：

```text
$ knowledge-qa ask "秦始皇统一六国用了几年？" --no-web
[拒答] 知识库中没有足够信息回答这个问题，请尝试导入更多相关资料。
```

联网搜索失败或无结果时会明确说明「联网搜索也未取到可用资料」并拒答，不会退回模型编造。相关配置：`WEB_SEARCH_TOP_K`（默认 3）、`WEB_SEARCH_TIMEOUT`（默认 8 秒）、`WEB_FETCH_PAGES`（是否抓正文）。搜索走标准库，自动使用进程环境里的代理设置，无新增依赖。

### 5. 可视化界面（推荐）

```bash
knowledge-qa dashboard
# 或：python -m knowledge_qa.cli dashboard --port 8765
```

浏览器会自动打开 `http://127.0.0.1:8765`。界面基于 **Python 标准库 + 原生 HTML/CSS/JS**，不需要安装 Flask / FastAPI / Streamlit，也不依赖任何 CDN，离线可用。

![可视化界面](examples/dashboard_preview.png)

三栏分工：左侧是知识库概览与资料导入，中间是对话问答，右侧把「检索相关度 vs 拒答阈值」「命中的原文片段」「Agent 四步流程」全部可视化。答案里的 `[1]` 角标可以点击，右侧会高亮并展开对应证据。

**多任务**：顶部任务栏点 `+` 新建，单击切换、双击重命名、`×` 关闭。每个任务的问答记录、输入草稿和右侧检索面板彼此独立，并保存在浏览器本地，刷新后仍在——可以在不同任务里分别追问不同主题，互不干扰。

**看原文**：左栏「文档列表」双击任意文档，会弹出独立窗口显示全文。本地 Markdown / TXT 直接读取原文件，其他来源按索引片段还原并标注片段号与页码；窗口内可打印、按 `Esc` 关闭。若浏览器拦截弹窗，会自动降级为页面内阅读层。

**看导图**：文档行悬停后点导图图标，或右栏「思维导图」区点对应文档，会弹出该文档专属的独立窗口。中心是文档，概念左右分列、每个概念独占一行并完整显示；左侧「概念索引」可点击定位，点击节点高亮关联、虚线显示共现，支持缩放 / 复位与 `Esc` 关闭。每篇文档一个窗口、概念只来自这一篇，不会把所有文档堆到一张图里；重复打开同一篇会复用窗口，不同篇可并排对照。

**视频 / 音频**：左栏「视频 / 音频」区点「选择视频或音频」打开系统文件对话框，或粘贴链接点「从链接导入」。链接可以直接粘贴 `www.bilibili.com/video/BV...`、`b23.tv/短链` 或纯 `BV 号`，系统会自动补全协议，不必手动加 `https://`。转写完成后，右侧证据卡显示 `[00:12–00:20]` 时间窗与「▶ 播放片段」，点击会打开独立播放窗口并直接定位到那一秒；文档窗口里也能点任意时间戳跳转。

**在 WorkBuddy 里直接发视频**：也可以把视频文件或链接发给 WorkBuddy，由它调用内置转写能力处理；转写稿通过 `POST /api/transcript/import` 注入，可带 `segments`（`start`/`end`/`text`）或带 `[00:12]` 时间戳的纯 `text`，之后同样是带时间戳、可提问、可跳播的知识库条目。

> 另有 `knowledge-qa serve` 提供 Streamlit 界面，需先 `pip install -e ".[web]"`；功能较简，主推 `dashboard`。

### 6. 评测、跨文档对比与知识图谱（v0.4）

**评测集与引用准确率**——导入示例笔记后可复现：

```bash
knowledge-qa eval --dataset examples/eval_set.json --out reports
```

输出综合通过率、拒答准确率、误拒率、引用命中率、引用精确率、关键词命中率，并在 `reports/` 生成 JSON 与 Markdown 报告。评测集是 JSON，可自行添加用例：

```json
{
  "name": "我的评测集",
  "cases": [
    {
      "question": "RAG 为什么能减少幻觉？",
      "expect_sources": ["RAG技术笔记.md"],
      "expect_keywords": ["引用", "幻觉"],
      "should_refuse": false
    },
    { "question": "量子色动力学第八种衰变模式？", "should_refuse": true }
  ]
}
```

- `expect_sources`：期望命中的来源名（命中任意一个即算引用命中）
- `expect_keywords`：答案中期望出现的关键词
- `should_refuse: true`：库外问题，期望系统拒答

**跨文档对比**——命令行或界面输入框上方的「跨文档对比」开关：

```bash
knowledge-qa compare "两篇文档对项目管理的看法有什么差异？"
```

**知识图谱**：

```bash
knowledge-qa graph --out data/graph.json   # 导出 JSON
knowledge-qa graph                          # 终端打印摘要与数据
```

界面右栏「知识图谱」区块会随知识库变化自动刷新，点击概念节点可高亮其关联。

### 7. Docker 部署与文档站（v1.0）

一条命令起服务：

```bash
cp .env.example .env       # 填入 DEEPSEEK_API_KEY
docker compose up -d --build
# 访问 http://localhost:8765
```

镜像基于 `python:3.11-slim`，内置 ffmpeg；密钥通过 `env_file` 注入，`./data` 与 `hf-cache` 两个卷分别持久化用户数据 / 索引和 BGE 模型缓存，容器带 `/api/health` 健康检查与 `restart: unless-stopped`。

BGE 模型以 `local_files_only=True` 加载，首次部署需先把模型下载到缓存卷：

```bash
docker compose run --rm knowledge-qa python -c \
  "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-small-zh-v1.5')"
docker compose restart
```

常用运维：`docker compose logs -f knowledge-qa`、`docker compose exec knowledge-qa knowledge-qa eval --dataset examples/eval_set.json`、`docker compose down`（数据卷保留）。

**文档站**：[docs/index.html](docs/index.html) 是零依赖单页文档（侧栏导航、章节搜索、代码复制），可直接双击离线打开；也可在仓库 Settings → Pages 把 Source 设为 `main / docs` 托管。容器内启动用 `knowledge-qa dashboard --host 0.0.0.0 --no-browser`。

## 📁 项目结构

```
knowledge_qa_agent/
├── src/knowledge_qa/
│   ├── config.py          # 配置管理
│   ├── models.py          # LLM / Embedding 构造
│   ├── service.py         # 服务层（CLI 与 Web 共用）
│   ├── ingestion/         # 导入层：本地文档 / 网页 / 笔记 / 视频音频（media.py）
│   ├── indexing/          # 索引层：分块 + 向量索引 + 持久化
│   ├── retrieval/         # 检索层：混合检索 + RRF + 拒答
│   ├── agent/             # LangGraph 编排层
│   ├── prompts/           # 提示词模板
│   ├── eval/              # 评测模块：评测集 + 引用准确率指标
│   ├── graph/             # 知识图谱：概念抽取 + 共现关系
│   ├── compare.py         # 跨文档对比问答
│   ├── websearch.py       # 零依赖联网取证（搜索结果解析 + 正文抓取）
│   ├── web/               # 零依赖界面（server.py + index.html + document.html + mindmap.html）
│   ├── app.py             # Streamlit 界面（可选）
│   └── cli.py             # 命令行入口
├── data/                  # 用户数据（不入库）
│   ├── raw/               # 原始文件
│   └── storage/           # 持久化索引
├── examples/              # 示例笔记 + 界面展示图 + 评测集
├── tests/                 # 单元测试 + 回归测试
├── docs/                  # 零依赖静态文档站（可托管 GitHub Pages）
├── Dockerfile             # 容器镜像（含 ffmpeg / 健康检查）
├── docker-compose.yml     # 一键部署（卷 / env_file / restart）
├── .dockerignore          # 镜像构建排除清单
└── pyproject.toml
```

## 🗺️ 路线图

- [x] v0.1 多来源导入 + 带引用问答 + 拒答机制 + Streamlit 界面
- [x] v0.2 可视化工作台 + 多任务栏 + 系统文件选择器 + 文档重命名
- [x] v0.3 视频 / 音频转写入库 + B 站链接智能补全 + 时间戳引用与片段跳播 + 国内镜像适配
- [x] v0.4 评测集与引用准确率指标
- [x] v0.4 跨文档对比、知识图谱可视化
- [x] v1.0 Docker 部署（compose + 缓存卷 + 健康检查）+ 零依赖文档站
- [x] v1.1 界面精修 + 每篇文档独立思维导图
- [x] v1.2 库外问题自动联网取证 + 来源标注开关

当前稳定版本为 `1.2.0`，对应 `main` 分支与 `v1.2.0` tag。

> 各版本的具体变更见 [CHANGELOG.md](CHANGELOG.md)。

## 📄 License

MIT — 详见 [LICENSE](LICENSE)。
