"""
工具链（M5/十三）。

提供 6 个检索工具，既是普通函数，也包装成 langchain_core tools（供 tool calling）：
  vector_search_tool / hybrid_search_tool / rerank_tool /
  table_search_tool / figure_search_tool / citation_lookup_tool
"""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from src.retrievers import get_retrieval


def _slim(hit: dict) -> dict:
    m = hit.get("meta", hit)
    return {
        "child_id": hit.get("child_id"), "parent_id": hit.get("parent_id"),
        "doc_id": m.get("doc_id"), "title": m.get("title", ""),
        "section_path": m.get("section_path", ""),
        "pages": f"{m.get('page_start')}-{m.get('page_end')}",
        "content_type": m.get("content_type", "text"),
        "source_path": m.get("source_path", ""),
        "score": round(float(hit.get("rrf", hit.get("score", 0.0))), 4),
    }


@tool
def vector_search_tool(query: str, top_k: int = 20) -> list[dict]:
    """向量(dense)检索 child chunks，返回带来源 metadata 的列表。"""
    return [_slim(h) for h in get_retrieval().dense_search(query, k=top_k)]


@tool
def hybrid_search_tool(query: str, dense_top_k: int = 40, bm25_top_k: int = 40) -> list[dict]:
    """dense + BM25 的 RRF 融合检索，返回融合排序后的 child chunks。"""
    r = get_retrieval()
    return [_slim(h) for h in r.hybrid_search(query, dense_k=dense_top_k, bm25_k=bm25_top_k)]


@tool
def rerank_tool(query: str, candidate_parent_ids: list[str]) -> list[dict]:
    """对给定 parent_id 候选用 BGE reranker 重排，返回重排后的 parent。"""
    r = get_retrieval()
    parents = [p for p in (r.get_parent(pid) for pid in candidate_parent_ids) if p]
    from src.rerank import get_reranker
    ranked = get_reranker().rerank(query, parents)
    return [{"parent_id": p["parent_id"], "rerank_score": round(p.get("rerank_score", 0), 4),
             "source_path": p.get("source_path", ""), "content_type": p.get("content_type")}
            for p in ranked]


@tool
def table_search_tool(query: str, top_k: int = 20) -> list[dict]:
    """只检索表格 (content_type=table|mixed)。"""
    hits = get_retrieval().hybrid_search(query, filters={"content_type": ["table", "mixed"]})
    return [_slim(h) for h in hits[:top_k]]


@tool
def figure_search_tool(query: str, top_k: int = 20) -> list[dict]:
    """只检索图表/图片 (content_type=figure|image)。"""
    hits = get_retrieval().hybrid_search(query, filters={"content_type": ["figure", "image"]})
    return [_slim(h) for h in hits[:top_k]]


@tool
def citation_lookup_tool(parent_id: Optional[str] = None, doc_id: Optional[str] = None,
                         page: Optional[int] = None, section: Optional[str] = None) -> list[dict]:
    """按 parent_id 或 doc_id/page/section 回查原文 parent chunk。"""
    r = get_retrieval()
    if parent_id:
        p = r.get_parent(parent_id)
        return [p] if p else []
    sql = "SELECT * FROM parent_chunks WHERE 1=1"
    args: list = []
    if doc_id:
        sql += " AND doc_id=?"; args.append(doc_id)
    if page is not None:
        sql += " AND page_start<=? AND page_end>=?"; args += [page, page]
    rows = [dict(x) for x in r.query(sql, tuple(args))]
    if section:
        rows = [x for x in rows if section.lower() in (x.get("section_path", "") or "").lower()]
    return rows[:20]


TOOLS = [vector_search_tool, hybrid_search_tool, rerank_tool,
         table_search_tool, figure_search_tool, citation_lookup_tool]


if __name__ == "__main__":
    print("tools:", [t.name for t in TOOLS])
    print(vector_search_tool.invoke({"query": "global quality score", "top_k": 3}))
