"""
意图识别 router（M5/十二）。

LCEL：router_chain = router_prompt | llm | JsonOutputParser
输出 11 类 route 及检索策略。解析失败时回退安全默认值。

另提供 routed_answer()：按 route 选择检索策略（含 table/figure 过滤、
query_rewrite、子问题），再走统一 answer 链 —— 体现 RunnableBranch 思路。
"""

from __future__ import annotations

from typing import Optional

from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda

from src.config import get_settings

ROUTE_TYPES = [
    "chat", "concept", "simple_fact", "comparison", "multi_doc_synthesis",
    "table_numeric", "figure_chart", "method_analysis", "metric_lookup",
    "citation_trace", "unknown_or_no_evidence",
]

ROUTER_SYSTEM = """你是 RAG 系统的意图路由器。判断用户 query 类型并决定检索策略。
只输出一个 JSON 对象，不要解释、不要多余文字。字段：
{{
  "route": 取值之一 [chat, concept, simple_fact, comparison, multi_doc_synthesis,
            table_numeric, figure_chart, method_analysis, metric_lookup,
            citation_trace, unknown_or_no_evidence],
  "difficulty": "easy|medium|hard",
  "need_retrieval": true/false,
  "need_bm25": true/false,
  "need_rerank": true/false,
  "need_table_tool": true/false,
  "need_figure_tool": true/false,
  "query_rewrite": "用于检索的规范化英文查询",
  "sub_questions": ["子问题1", "子问题2"],
  "expected_sources": "single_doc|multi_doc|table|figure|unknown"
}}
规则：闲聊/问候 -> chat 且 need_retrieval=false。
涉及表格/数值 -> table_numeric 且 need_table_tool=true。
涉及图/曲线 -> figure_chart 且 need_figure_tool=true。
多篇对比/综述 -> comparison 或 multi_doc_synthesis，给出 sub_questions。
知识库可能没有证据 -> unknown_or_no_evidence。"""

ROUTER_HUMAN = "用户 query：{question}\n输出 JSON："

_DEFAULT_ROUTE = {
    "route": "simple_fact", "difficulty": "medium", "need_retrieval": True,
    "need_bm25": True, "need_rerank": True, "need_table_tool": False,
    "need_figure_tool": False, "query_rewrite": "", "sub_questions": [],
    "expected_sources": "unknown",
}

_ROUTER_CHAIN = None


def _get_router_chain():
    global _ROUTER_CHAIN
    if _ROUTER_CHAIN is None:
        s = get_settings()
        llm = s.get_llm(temperature=s.router_temperature)
        prompt = ChatPromptTemplate.from_messages([
            ("system", ROUTER_SYSTEM), ("human", ROUTER_HUMAN)])
        _ROUTER_CHAIN = prompt | llm | JsonOutputParser()
    return _ROUTER_CHAIN


def route_query(question: str) -> dict:
    """返回 route 决策 dict；任何异常都回退默认值（带 query_rewrite=question）。"""
    try:
        out = _get_router_chain().invoke({"question": question})
        if not isinstance(out, dict) or "route" not in out:
            raise ValueError("bad route json")
        merged = {**_DEFAULT_ROUTE, **out}
        if merged.get("route") not in ROUTE_TYPES:
            merged["route"] = "simple_fact"
        if not merged.get("query_rewrite"):
            merged["query_rewrite"] = question
        return merged
    except Exception:
        return {**_DEFAULT_ROUTE, "query_rewrite": question}


def routed_answer(question: str, llm=None, verbose: bool = False) -> dict:
    """按 route 选择检索策略，再走统一 answer 链。"""
    from src.answer import answer_question
    from src.chains import REFUSAL_TEXT

    route = route_query(question)
    if verbose:
        print(f"[route] {route['route']} | rewrite={route['query_rewrite']!r}")

    # chat：不检索，直接回答
    if route["route"] == "chat" or not route.get("need_retrieval", True):
        s = get_settings()
        chat_llm = llm or s.get_llm(temperature=s.answer_temperature)
        from langchain_core.prompts import ChatPromptTemplate as CPT
        from langchain_core.output_parsers import StrOutputParser
        chain = (CPT.from_messages([
            ("system", "你是协助蛋白质模型质量评估知识库的助手，简洁回答闲聊。"),
            ("human", "{q}")]) | chat_llm | StrOutputParser())
        return {"question": question, "answer": chain.invoke({"q": question}),
                "refused": False, "route": route, "sources": [], "parents": []}

    # 检索策略
    filters = {}
    if route.get("need_table_tool") or route["route"] == "table_numeric":
        filters["content_type"] = ["table", "mixed"]
    if route.get("need_figure_tool") or route["route"] == "figure_chart":
        filters["content_type"] = ["figure", "image"]

    search_q = route.get("query_rewrite") or question
    # 多文档综合/对比：合并子问题检索
    if route["route"] in {"comparison", "multi_doc_synthesis"} and route.get("sub_questions"):
        search_q = search_q + " " + " ".join(route["sub_questions"])

    res = answer_question(
        search_q, filters=filters or None,
        use_hybrid=route.get("need_bm25", True),
        use_rerank=route.get("need_rerank", True), llm=llm, verbose=verbose,
    )
    res["question"] = question
    res["route"] = route
    return res


def build_routed_chain():
    """
    展示 RunnableBranch（AGENT.md 十四.2）：按 route 字段分流到不同处理分支。
    输入 dict 需含 'question' 与 'route'。
    """
    def _mk(strategy):
        return RunnableLambda(lambda x: routed_answer(x["question"]))

    branch = RunnableBranch(
        (lambda x: x["route"] == "chat", _mk("chat")),
        (lambda x: x["route"] == "table_numeric", _mk("table")),
        (lambda x: x["route"] == "figure_chart", _mk("figure")),
        (lambda x: x["route"] == "unknown_or_no_evidence", _mk("reject")),
        _mk("default"),
    )
    return RunnableLambda(lambda q: {"question": q, "route": route_query(q)["route"]}) | branch


if __name__ == "__main__":
    import json
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "DeepUMQA 和 DeepUMQA-X 的区别是什么？"
    print(json.dumps(route_query(q), ensure_ascii=False, indent=2))
