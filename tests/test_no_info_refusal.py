"""回归测试：LLM 表达「无相关信息」时，最终状态必须是 refused 而非 ok。

此前 finish 节点无条件设 status=ok，导致答案说「不知道」但状态是 ok，
评测判失败、前端也当正常答案展示。此 bug 由评测集的拒答用例暴露。
"""

from __future__ import annotations

from knowledge_qa.agent.graph import is_no_info_answer


def test_is_no_info_answer_detects_markers() -> None:
    assert is_no_info_answer("知识库中没有足够信息回答这个问题。") is True
    assert is_no_info_answer("抱歉，我没有足够信息。") is True
    assert is_no_info_answer("无法回答这个问题。") is True
    assert is_no_info_answer("根据资料，项目分为五个阶段 [1]。") is False
    assert is_no_info_answer("RAG 是检索增强生成 [1]。") is False


def test_finish_refusal_semantics_via_metric() -> None:
    """验证评测侧：状态 refused 的库外用例才算通过，ok+空引用不算拒答。

    配合 test_eval.py 中的 evaluate_case 拒答测试，锁定「语义拒答必须
    反映到 status」这一约定，防止 finish 节点回归到无条件 ok。
    """
    from knowledge_qa.eval.dataset import EvalCase
    from knowledge_qa.eval.metrics import evaluate_case

    class FakeAnswer:
        status = "ok"  # 模拟旧 bug：答案说不知道，但状态是 ok
        answer = "知识库中没有足够信息回答这个问题。"
        citations: list = []

    case = EvalCase(question="库外问题", should_refuse=True)
    assert evaluate_case(case, FakeAnswer()).passed is False

    FakeAnswer.status = "refused"  # 修复后：状态正确反映拒答
    assert evaluate_case(case, FakeAnswer()).passed is True
