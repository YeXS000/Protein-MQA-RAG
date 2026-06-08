"""
回答编排（M3 起；M4/M5 自动增强）。

answer_question():
  检索(hybrid 优先, 退回 dense) -> parent replacement -> rerank(可选) ->
  拒答阈值判断 -> LCEL answer_chain.invoke -> 返回 {answer, sources, ...}

单次检索同时拿到答案与来源，避免重复检索。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from src.chains import REFUSAL_TEXT, build_answer_chain, format_contexts
from src.config import get_settings
from src.retrievers import get_retrieval


def _sources_from_parents(parents: list[dict]) -> list[dict]:
    out = []
    for i, p in enumerate(parents, 1):
        out.append({
            "rank": i,
            "pdf": Path(p.get("source_pdf", "")).name or p.get("doc_id", ""),
            "section_path": " > ".join(p.get("section_path", [])),
            "pages": f"{p.get('page_start')}-{p.get('page_end')}",
            "parent_id": p.get("parent_id"),
            "content_type": p.get("content_type", "text"),
            "source_path": p.get("source_path", ""),
            "score": round(float(p.get("rerank_score", p.get("retrieval_score", 0.0))), 4),
        })
    return out


def retrieve_parents(question: str, filters: Optional[dict] = None,
                     use_hybrid: bool = True, use_rerank: bool = True,
                     verbose: bool = False) -> tuple[list[dict], str]:
    """返回 (parents, score_type)，score_type ∈ {'rerank','dense','rrf'}。"""
    s = get_settings()
    r = get_retrieval()

    # 1) 召回 child
    child_hits = []
    score_type = "dense"
    if use_hybrid:
        try:
            child_hits = r.hybrid_search(question, filters=filters)
            score_type = "rrf"
        except Exception as e:
            if verbose:
                print(f"[INFO] hybrid 不可用，回退 dense: {e}")
    if not child_hits:
        child_hits = r.dense_search(question, filters=filters)
        score_type = "dense"

    # 2) parent replacement
    parents = r.parent_replace(child_hits, max_parents=s.rerank_top_k)

    # 3) rerank（可选；不可用则按召回分取前 N）
    reranked = False
    if use_rerank and parents:
        try:
            from src.rerank import get_reranker
            parents = get_reranker().rerank(question, parents, top_n=s.final_context_top_k)
            reranked = True
            score_type = "rerank"
        except Exception as e:
            if verbose:
                print(f"[INFO] rerank 不可用，按召回分截断: {e}")
    if not reranked:
        parents = parents[: s.final_context_top_k]
    return parents, score_type


def _gate_score(parents: list[dict], score_type: str) -> float:
    """取最高分（按 score_type 选择对应字段）。"""
    if not parents:
        return 0.0
    if score_type == "rerank":
        return float(parents[0].get("rerank_score", 0.0))
    return float(parents[0].get("retrieval_score", 0.0))


def _should_refuse(parents: list[dict], score_type: str, threshold: float) -> bool:
    """
    拒答门控：无证据则拒答。仅当有可靠的归一化分数(rerank/dense cosine)时
    才按阈值判断；RRF 分数尺度很小(~1/61)，不适用绝对阈值，此时只要有召回就不按分数拒答。
    """
    if not parents:
        return True
    score = _gate_score(parents, score_type)
    if score_type == "rerank":
        return score < threshold
    if score_type == "dense":
        return score < threshold  # cosine similarity, 0~1
    # rrf：尺度不可比，交给 LLM 的"证据不足则拒答"兜底
    return False


def answer_question(question: str, filters: Optional[dict] = None,
                    use_hybrid: bool = True, use_rerank: bool = True,
                    llm=None, verbose: bool = False) -> dict:
    s = get_settings()
    parents, score_type = retrieve_parents(question, filters, use_hybrid, use_rerank, verbose)
    best = _gate_score(parents, score_type)

    # 拒答门控：无证据或（在可比分数下）最高分低于阈值
    if _should_refuse(parents, score_type, s.min_score_threshold):
        return {
            "question": question,
            "answer": REFUSAL_TEXT,
            "refused": True,
            "best_score": best,
            "score_type": score_type,
            "sources": [],
            "parents": parents,
        }

    contexts = format_contexts(parents)
    chain = build_answer_chain(llm)
    answer = chain.invoke({"question": question, "contexts": contexts})

    return {
        "question": question,
        "answer": answer,
        "refused": False,
        "best_score": best,
        "score_type": score_type,
        "sources": _sources_from_parents(parents),
        "parents": parents,
    }


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "What global metrics are used in CASP EMA/MQA?"
    res = answer_question(q, verbose=True)
    print("\n回答：\n", res["answer"])
    print("\n来源：")
    for src in res["sources"]:
        print(f"  {src['rank']}. {src['pdf']} | {src['section_path']} | pp.{src['pages']} "
              f"| {src['parent_id']} | score={src['score']}")
