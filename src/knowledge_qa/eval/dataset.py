"""评测集的数据结构与加载。

评测集是一个 JSON 文件，包含若干测试用例：

```json
{
  "name": "示例评测集",
  "cases": [
    {
      "question": "RAG 为什么能减少幻觉？",
      "expect_sources": ["RAG技术笔记.md"],
      "expect_keywords": ["检索", "引用"],
      "should_refuse": false
    },
    {
      "question": "量子计算的第八种实现原理是什么？",
      "should_refuse": true
    }
  ]
}
```

字段说明：
- ``question``：要问的问题（必填）
- ``expect_sources``：期望命中的来源名列表；命中任意一个即算「引用命中」
- ``expect_keywords``：答案中期望出现的关键词；命中任意一个即算「内容命中」
- ``should_refuse``：为 true 表示这是库外问题，期望系统拒答
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class EvalCase:
    """单条评测用例。"""

    question: str
    expect_sources: list[str] = field(default_factory=list)
    expect_keywords: list[str] = field(default_factory=list)
    should_refuse: bool = False
    note: str = ""

    @classmethod
    def from_dict(cls, data: dict) -> "EvalCase":
        question = str(data.get("question", "")).strip()
        if not question:
            raise ValueError("评测用例缺少 question 字段")
        return cls(
            question=question,
            expect_sources=[str(s).strip() for s in data.get("expect_sources", []) if str(s).strip()],
            expect_keywords=[str(k).strip() for k in data.get("expect_keywords", []) if str(k).strip()],
            should_refuse=bool(data.get("should_refuse", False)),
            note=str(data.get("note", "")),
        )


@dataclass
class EvalDataset:
    """一个评测集。"""

    name: str
    cases: list[EvalCase] = field(default_factory=list)
    description: str = ""

    @classmethod
    def load(cls, path: str | Path) -> "EvalDataset":
        """从 JSON 文件加载评测集。"""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"评测集文件不存在：{p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        cases = [EvalCase.from_dict(c) for c in data.get("cases", [])]
        if not cases:
            raise ValueError(f"评测集没有任何用例：{p}")
        return cls(
            name=str(data.get("name", p.stem)),
            description=str(data.get("description", "")),
            cases=cases,
        )

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "cases": [
                {
                    "question": c.question,
                    "expect_sources": c.expect_sources,
                    "expect_keywords": c.expect_keywords,
                    "should_refuse": c.should_refuse,
                    **({"note": c.note} if c.note else {}),
                }
                for c in self.cases
            ],
        }
