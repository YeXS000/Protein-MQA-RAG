"""
回答链（M3 基础链；M5 在 router.py 里用 RunnableBranch 扩展）。

核心遵循 AGENT.md 十四：全部用 LCEL `|` 构建。
- build_answer_chain(): answer_prompt | llm | StrOutputParser
- build_rag_chain(retrieve_fn): {question, contexts} | answer_prompt | llm | parser
  （AGENT.md 的 dict 检索内嵌写法；CLI 实际走 answer.py 以便单次检索同时拿到来源）
- format_contexts(): 把 parent chunks 渲染成带来源标签的上下文
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

from src.config import get_settings

ANSWER_SYSTEM = """你是一个严谨的学术知识库问答助手，知识库内容是关于蛋白质结构\
模型质量评估 (EMA/MQA/QA)、CASP、AlphaFold confidence、interface QA 等论文。

铁律：
1. 只能依据下面给出的【上下文】回答，不得使用上下文之外的知识。
2. 如果上下文不足以回答问题，必须明确说：“当前知识库中没有足够证据回答该问题。”，
   不要编造、不要猜测、不要给出无来源的结论。
3. 每个关键结论后必须给出来源。上下文里每段开头有一个方括号来源标签，例如
   [来源3: xxx.pdf | Methods > Scoring | pp.3-4 | doc_p0007]。
   引用时请直接照抄该标签里的真实信息（真实文件名、section、页码、以及真实的
   parent_id，如 doc_p0007），不要写占位符 "parent_id" 这个字面词。
4. 绝不编造 DOI、作者、年份、指标数值；数字与表格必须逐项引用来源。
5. 若多篇论文观点冲突，需指出冲突并分别标注来源。
6. 用与用户提问相同的语言作答（中文问题用中文回答），简洁、结构清晰。"""

ANSWER_HUMAN = """问题：{question}

【上下文】
{contexts}

请根据上述上下文回答，并在结论后标注来源。若证据不足，请按铁律第 2 条拒答。"""

REFUSAL_TEXT = "当前知识库中没有足够证据回答该问题。"


def format_contexts(parents: list[dict]) -> str:
    """把 parent chunks 渲染为带来源标签的上下文文本。"""
    if not parents:
        return "（无检索结果）"
    blocks = []
    for i, p in enumerate(parents, 1):
        pdf = Path(p.get("source_pdf", "")).name or p.get("doc_id", "")
        sec = " > ".join(p.get("section_path", [])) or "(no section)"
        tag = (f"[来源{i}: {pdf} | {sec} | "
               f"pp.{p.get('page_start')}-{p.get('page_end')} | {p.get('parent_id')}]")
        body = p.get("content", "") or ""
        if p.get("content_type") == "table" and p.get("html"):
            body = body + "\n[表格HTML]\n" + p["html"]
        if p.get("content_type") == "figure" and p.get("image_path"):
            body = body + f"\n[图片路径] {p['image_path']}"
        blocks.append(f"{tag}\n{body}")
    return "\n\n---\n\n".join(blocks)


def build_answer_chain(llm=None, temperature: Optional[float] = None):
    """answer_prompt | llm | StrOutputParser —— 纯 LCEL。"""
    s = get_settings()
    llm = llm or s.get_llm(temperature=s.answer_temperature if temperature is None else temperature)
    prompt = ChatPromptTemplate.from_messages([
        ("system", ANSWER_SYSTEM),
        ("human", ANSWER_HUMAN),
    ])
    return prompt | llm | StrOutputParser()


def build_rag_chain(retrieve_fn: Callable[[str], list[dict]], llm=None):
    """
    AGENT.md 十四.1 的内嵌检索写法（纯 LCEL）：
        {question, contexts} | answer_prompt | llm | parser
    retrieve_fn: 接收 question 字符串，返回 parent chunks 列表。
    """
    answer = build_answer_chain(llm)
    return (
        {
            "question": RunnablePassthrough(),
            "contexts": RunnableLambda(lambda q: format_contexts(retrieve_fn(q))),
        }
        | answer
    )


if __name__ == "__main__":
    # 不调用网络，仅验证链可构建 & 上下文渲染
    demo_parents = [{
        "source_pdf": "/x/2025_Zhang_DeepUMQA_X.pdf",
        "section_path": ["Methods", "Scoring"], "page_start": 3, "page_end": 4,
        "parent_id": "doc_p0001", "content": "The global score is ...", "content_type": "text",
    }]
    print(format_contexts(demo_parents))
    chain = build_rag_chain(lambda q: demo_parents)
    print("[OK] rag_chain built:", type(chain).__name__)
