"""评测执行器：加载评测集 → 逐条问答 → 汇总指标 → 输出报告。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from .dataset import EvalDataset
from .metrics import EvalSummary, evaluate_case, summarize


def run_evaluation(
    dataset_path: str | Path,
    service: Any | None = None,
    verbose: bool = True,
) -> EvalSummary:
    """运行评测。

    Args:
        dataset_path: 评测集 JSON 路径。
        service: KnowledgeService 实例；为 None 时自动创建（便于测试时注入 mock）。
        verbose: 是否逐条打印进度。

    Returns:
        EvalSummary 汇总指标。
    """
    dataset = EvalDataset.load(dataset_path)
    if service is None:
        from ..service import KnowledgeService

        service = KnowledgeService()

    results = []
    total = len(dataset.cases)
    for i, case in enumerate(dataset.cases, start=1):
        answer = service.ask(case.question)
        result = evaluate_case(case, answer)
        results.append(result)
        if verbose:
            flag = "✓" if result.passed else "✗"
            print(f"[{i}/{total}] {flag} {case.question}")

    summary = summarize(results)
    return summary


def write_report(
    summary: EvalSummary,
    dataset: EvalDataset,
    output_dir: str | Path,
) -> tuple[Path, Path]:
    """输出 JSON 与 Markdown 两份报告，返回它们的路径。"""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    json_path = out / f"eval_{stamp}.json"
    md_path = out / f"eval_{stamp}.md"

    payload = {
        "dataset": dataset.name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "metrics": summary.to_dict(),
    }
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    def pct(v: float | None) -> str:
        return "—" if v is None else f"{v * 100:.1f}%"

    md_lines = [
        f"# 评测报告：{dataset.name}",
        "",
        f"生成时间：{payload['generated_at']}",
        "",
        "## 指标汇总",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 用例总数 | {summary.total} |",
        f"| 综合通过率 | {pct(summary.pass_rate)} |",
        f"| 拒答准确率 | {pct(summary.refusal_accuracy)} |",
        f"| 误拒率 | {pct(summary.false_refusal_rate)} |",
        f"| 引用命中率 | {pct(summary.citation_hit_rate)} |",
        f"| 引用精确率 | {pct(summary.citation_precision)} |",
        f"| 关键词命中率 | {pct(summary.keyword_hit_rate)} |",
        "",
        "## 逐条结果",
        "",
        "| 结果 | 问题 | 类型 | 期望来源 | 实际引用 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for r in summary.results:
        flag = "通过" if r.passed else "未通过"
        kind = "应拒答" if r.should_refuse else "应答"
        expect = "、".join(r.expect_sources) or "—"
        cited = "、".join(r.cited_sources) or "—"
        question = r.question.replace("|", "\\|")
        md_lines.append(f"| {flag} | {question} | {kind} | {expect} | {cited} |")

    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return json_path, md_path
