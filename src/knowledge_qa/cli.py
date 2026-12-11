"""命令行入口：knowledge-qa import / media / ask / eval / compare / graph / serve / dashboard。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import PROJECT_ROOT
from .service import KnowledgeService


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knowledge-qa", description="带来源溯源的通用知识库问答 Agent"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    imp = sub.add_parser("import", help="导入资料并更新索引")
    imp.add_argument("--path", nargs="*", default=[], help="本地文件或文件夹路径")
    imp.add_argument("--url", nargs="*", default=[], help="网页 URL")
    imp.add_argument("--notes", help="Obsidian/Notion 导出的 Markdown 文件夹")
    imp.add_argument("--rebuild", action="store_true", help="重建索引（覆盖旧索引）")

    media = sub.add_parser("media", help="把视频/音频或视频链接转写后入库")
    media.add_argument("--path", nargs="*", default=[], help="本地视频或音频文件")
    media.add_argument("--url", nargs="*", default=[], help="视频链接（直链或视频站点）")
    media.add_argument("--model", help="ASR 模型， tiny/base/small/medium/large-v3")
    media.add_argument("--language", help="语言，如 zh / en / auto")
    media.add_argument("--rebuild", action="store_true", help="重建索引（覆盖旧索引）")

    ask = sub.add_parser("ask", help="向知识库提问（库外问题默认联网搜索并标注来源）")
    ask.add_argument("question", help="问题内容")
    ask.add_argument("--no-web", action="store_true", help="库外问题不联网搜索，直接拒答")

    ev = sub.add_parser("eval", help="运行评测集，输出引用准确率等指标")
    ev.add_argument("--dataset", default="examples/eval_set.json", help="评测集 JSON 路径")
    ev.add_argument("--out", default="reports", help="报告输出目录")

    cmp = sub.add_parser("compare", help="跨文档对比问答（强制多来源取证）")
    cmp.add_argument("question", help="要对比的问题")

    graph = sub.add_parser("graph", help="导出知识图谱 JSON")
    graph.add_argument("--out", help="输出文件路径；不指定则打印到终端")
    graph.add_argument("--max-concepts", type=int, default=60, help="最多保留的概念节点数")

    sub.add_parser("serve", help="启动 Streamlit Web 界面（需安装 [web] 可选依赖）")

    dash = sub.add_parser("dashboard", help="启动可视化 Web 界面（零依赖，推荐）")
    dash.add_argument("--host", default="127.0.0.1", help="监听地址，默认 127.0.0.1；容器内用 0.0.0.0")
    dash.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    dash.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.command == "dashboard":
        from .web.server import run_server

        # 绑定到 0.0.0.0 等外网地址时不自动打开浏览器（容器部署场景）
        open_browser = not args.no_browser and args.host in ("127.0.0.1", "localhost")
        run_server(host=args.host, port=args.port, open_browser=open_browser)
        return

    if args.command == "serve":
        from streamlit.web.cli import main as st_main

        sys.argv = [
            "streamlit",
            "run",
            str(PROJECT_ROOT / "src" / "knowledge_qa" / "app.py"),
        ]
        st_main()
        return

    service = KnowledgeService()

    if args.command == "import":
        count = service.import_sources(
            paths=args.path,
            urls=args.url,
            notes_folder=args.notes,
            rebuild=args.rebuild,
        )
        print(f"✓ 导入完成：{count} 篇文档已加入知识库。")
        return

    if args.command == "media":
        if not args.path and not args.url:
            print("请提供 --path 或 --url", file=sys.stderr)
            raise SystemExit(2)
        result = service.import_media(
            paths=args.path,
            urls=args.url,
            model_size=args.model,
            language=args.language,
            rebuild=args.rebuild,
        )
        print(
            f"✓ 转写入库：{result['imported']} 个片段 / "
            f"{result['segments']} 条转写 / 时长约 {result['duration']} 秒。"
        )
        return

    if args.command == "ask":
        result = service.ask(args.question, web_fallback=not args.no_web)
        if result.status == "refused":
            print(f"[拒答] {result.message}")
            return
        origin = "网络搜索" if result.source == "web" else "知识库"
        print(f"[来源：{origin}]")
        print(result.answer)
        if result.citations:
            print("\n--- 引用来源 ---")
            for c in result.citations:
                if c.get("origin") == "web":
                    print(f"[{c['index']}] {c['source_name']}（网络）\n    {c.get('url', '')}")
                    continue
                if c.get("timestamp"):
                    loc = f"，时间 {c['timestamp']}"
                elif c.get("page_label"):
                    loc = f"，第 {c['page_label']} 页"
                else:
                    loc = ""
                print(f"[{c['index']}] {c['source_name']}{loc}（知识库）")
        return

    if args.command == "compare":
        result = service.compare(args.question)
        if result["status"] == "refused":
            print(f"[拒答] {result['message']}")
            return
        print(f"对比来源：{'、'.join(result['sources'])}")
        print(result["answer"])
        if result["citations"]:
            print("\n--- 证据 ---")
            for c in result["citations"]:
                print(f"[{c['index']}] {c['source_name']}（相关度 {c['vector_score']:.2f}）")
        return

    if args.command == "graph":
        import json

        data = service.knowledge_graph(max_concepts=args.max_concepts)
        stats = data["stats"]
        summary = (
            f"知识图谱：{stats.get('doc_count', 0)} 篇文档 / "
            f"{stats.get('concept_count', 0)} 个概念 / {stats.get('edge_count', 0)} 条关系"
        )
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"✓ {summary}，已保存到 {out}")
        else:
            print(summary)
            print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    if args.command == "eval":
        from .eval import EvalDataset, run_evaluation, write_report

        dataset_path = Path(args.dataset)
        if not dataset_path.is_absolute():
            dataset_path = PROJECT_ROOT / dataset_path
        summary = run_evaluation(dataset_path, service=service)
        print("\n" + summary.render_text())
        dataset = EvalDataset.load(dataset_path)
        json_path, md_path = write_report(summary, dataset, args.out)
        print(f"\n报告已保存：\n  {json_path}\n  {md_path}")


if __name__ == "__main__":
    main()
