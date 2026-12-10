"""命令行入口：knowledge-qa import / ask / serve。"""

from __future__ import annotations

import argparse
import sys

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

    ask = sub.add_parser("ask", help="向知识库提问")
    ask.add_argument("question", help="问题内容")

    sub.add_parser("serve", help="启动 Streamlit Web 界面（需安装 [web] 可选依赖）")

    dash = sub.add_parser("dashboard", help="启动可视化 Web 界面（零依赖，推荐）")
    dash.add_argument("--port", type=int, default=8765, help="监听端口，默认 8765")
    dash.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    return parser


def main() -> None:
    args = _build_parser().parse_args()

    if args.command == "dashboard":
        from .web.server import run_server

        run_server(port=args.port, open_browser=not args.no_browser)
        return

    if args.command == "serve":
        from streamlit.web.cli import main as st_main

        from .config import PROJECT_ROOT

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
        result = service.ask(args.question)
        if result.status == "refused":
            print(f"[拒答] {result.message}")
            return
        print(result.answer)
        if result.citations:
            print("\n--- 引用来源 ---")
            for c in result.citations:
                if c.get("timestamp"):
                    loc = f"，时间 {c['timestamp']}"
                elif c.get("page_label"):
                    loc = f"，第 {c['page_label']} 页"
                else:
                    loc = ""
                print(f"[{c['index']}] {c['source_name']}{loc}")


if __name__ == "__main__":
    main()
