"""
检索器（M3 dense + M4 bm25/hybrid/parent-replacement/filter）。

统一入口 Retrieval：
- dense_search   : Chroma 向量召回 child
- bm25_search    : rank-bm25 关键词召回 child
- hybrid_search  : RRF(k=60) 融合 dense + bm25
- parent_replace : child -> 去重 parent（从 docstore 取全文）
- metadata 过滤  : doc_id / content_type（Chroma where） + section / page_range（后过滤）

所有方法返回普通 dict，便于喂给 LCEL 链。
"""

from __future__ import annotations

import json
import pickle
import re
import sqlite3
import threading
from pathlib import Path
from typing import Any, Optional

from src.config import get_settings


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


class Retrieval:
    def __init__(self):
        self.s = get_settings()
        self._vs = None
        self._embedder = None
        self._bm25 = None
        self._bm25_ids: Optional[list[str]] = None
        self._child_map: Optional[dict[str, dict]] = None
        self._conn: Optional[sqlite3.Connection] = None
        self._db_lock = threading.Lock()

    # ---------- 懒加载 ----------
    def embedder(self):
        if self._embedder is None:
            from src.embedding import get_embedder
            self._embedder = get_embedder()
        return self._embedder

    def vs(self):
        if self._vs is None:
            from langchain_chroma import Chroma
            self._vs = Chroma(
                collection_name=self.s.chroma_collection,
                embedding_function=self.embedder(),
                persist_directory=str(self.s.chroma_dir),
            )
        return self._vs

    def bm25(self):
        if self._bm25 is None:
            with open(self.s.bm25_dir / "bm25.pkl", "rb") as f:
                self._bm25 = pickle.load(f)
            with open(self.s.bm25_dir / "child_ids.json", encoding="utf-8") as f:
                self._bm25_ids = json.load(f)
        return self._bm25, self._bm25_ids

    def child_map(self) -> dict[str, dict]:
        if self._child_map is None:
            self._child_map = {}
            path = self.s.chunks_dir / "children.jsonl"
            with open(path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        c = json.loads(line)
                        self._child_map[c["child_id"]] = c
        return self._child_map

    def conn(self) -> sqlite3.Connection:
        # check_same_thread=False：Streamlit 等多线程环境下，缓存的单例连接会被
        # 不同线程复用；docstore 只读，配合下方 _db_lock 串行化即可安全。
        if self._conn is None:
            self._conn = sqlite3.connect(
                str(self.s.docstore_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
        return self._conn

    def query(self, sql: str, args: tuple = ()):  # 线程安全的只读查询
        with self._db_lock:
            return self.conn().execute(sql, args).fetchall()

    # ---------- 过滤 ----------
    @staticmethod
    def build_where(filters: Optional[dict]) -> Optional[dict]:
        """把 doc_id / content_type 转成 Chroma where（其余字段做后过滤）。"""
        if not filters:
            return None
        clauses = []
        if filters.get("doc_id"):
            clauses.append({"doc_id": filters["doc_id"]})
        if filters.get("content_type"):
            ct = filters["content_type"]
            if isinstance(ct, (list, tuple)):
                clauses.append({"content_type": {"$in": list(ct)}})
            else:
                clauses.append({"content_type": ct})
        if not clauses:
            return None
        return clauses[0] if len(clauses) == 1 else {"$and": clauses}

    @staticmethod
    def _post_filter(meta: dict, filters: Optional[dict]) -> bool:
        if not filters:
            return True
        sec = filters.get("section")
        if sec and sec.lower() not in (meta.get("section_path", "") or "").lower():
            return False
        title = filters.get("paper_title") or filters.get("doc_title")
        if title and title.lower() not in (meta.get("title", "") or "").lower():
            return False
        pr = filters.get("page_range")
        if pr and isinstance(pr, (list, tuple)) and len(pr) == 2:
            if not (meta.get("page_end", 0) >= pr[0] and meta.get("page_start", 0) <= pr[1]):
                return False
        if filters.get("exclude_refs") and meta.get("section_type") == "references":
            return False
        return True

    # ---------- dense ----------
    def dense_search(self, query: str, k: Optional[int] = None,
                     filters: Optional[dict] = None) -> list[dict]:
        k = k or self.s.dense_top_k
        where = self.build_where(filters)
        # 多取一些以便后过滤
        fetch = k * 3 if filters else k
        try:
            pairs = self.vs().similarity_search_with_score(query, k=fetch, filter=where)
        except Exception:
            pairs = self.vs().similarity_search_with_score(query, k=fetch)
        out = []
        for rank, (doc, dist) in enumerate(pairs, 1):
            meta = doc.metadata or {}
            if not self._post_filter(meta, filters):
                continue
            out.append({
                "child_id": meta.get("child_id"),
                "parent_id": meta.get("parent_id"),
                "score": 1.0 - float(dist),  # cosine distance -> similarity
                "rank": rank,
                "content": doc.page_content,
                "meta": meta,
            })
            if len(out) >= k:
                break
        return out

    # ---------- bm25 ----------
    def bm25_search(self, query: str, k: Optional[int] = None,
                    filters: Optional[dict] = None) -> list[dict]:
        k = k or self.s.bm25_top_k
        bm25, ids = self.bm25()
        scores = bm25.get_scores(_tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        cmap = self.child_map()
        out = []
        for idx in order:
            cid = ids[idx]
            c = cmap.get(cid, {})
            meta = {
                "child_id": cid, "parent_id": c.get("parent_id"),
                "doc_id": c.get("doc_id"), "title": c.get("title", ""),
                "section_path": " > ".join(c.get("section_path", [])),
                "section_type": c.get("section_type", "body"),
                "page_start": c.get("page_start", 0), "page_end": c.get("page_end", 0),
                "content_type": c.get("content_type", "text"),
                "source_path": c.get("source_path", ""), "source_pdf": c.get("source_pdf", ""),
            }
            if filters:
                if filters.get("doc_id") and meta["doc_id"] != filters["doc_id"]:
                    continue
                if filters.get("content_type"):
                    ct = filters["content_type"]
                    ok = meta["content_type"] in ct if isinstance(ct, (list, tuple)) \
                        else meta["content_type"] == ct
                    if not ok:
                        continue
                if not self._post_filter(meta, filters):
                    continue
            out.append({"child_id": cid, "parent_id": meta["parent_id"],
                        "score": float(scores[idx]), "rank": len(out) + 1,
                        "content": c.get("content", ""), "meta": meta})
            if len(out) >= k:
                break
        return out

    # ---------- hybrid (RRF) ----------
    def hybrid_search(self, query: str, dense_k: Optional[int] = None,
                      bm25_k: Optional[int] = None, filters: Optional[dict] = None) -> list[dict]:
        dense = self.dense_search(query, dense_k, filters)
        bm25 = self.bm25_search(query, bm25_k, filters)
        k = self.s.rrf_k
        fused: dict[str, dict] = {}
        for lst in (dense, bm25):
            for hit in lst:
                cid = hit["child_id"]
                rr = 1.0 / (k + hit["rank"])
                if cid not in fused:
                    fused[cid] = {**hit, "rrf": 0.0}
                fused[cid]["rrf"] += rr
        ranked = sorted(fused.values(), key=lambda h: h["rrf"], reverse=True)
        for r, h in enumerate(ranked, 1):
            h["rank"] = r
        return ranked

    # ---------- parent replacement ----------
    def get_parent(self, parent_id: str) -> Optional[dict]:
        rows = self.query(
            "SELECT * FROM parent_chunks WHERE parent_id=?", (parent_id,))
        row = rows[0] if rows else None
        if not row:
            return None
        d = dict(row)
        d["section_path"] = json.loads(d.get("section_path") or "[]")
        d["block_ids"] = json.loads(d.get("block_ids") or "[]")
        return d

    def parent_replace(self, child_hits: list[dict],
                       max_parents: Optional[int] = None) -> list[dict]:
        """child 命中 -> 去重 parent（保留首次出现/最佳分数），取全文。"""
        seen: dict[str, dict] = {}
        for h in child_hits:
            pid = h.get("parent_id")
            if not pid:
                continue
            score = h.get("rrf", h.get("score", 0.0))
            if pid not in seen or score > seen[pid]["retrieval_score"]:
                if pid not in seen:
                    seen[pid] = {"parent_id": pid, "retrieval_score": score,
                                 "hit_child": h.get("child_id")}
                else:
                    seen[pid]["retrieval_score"] = score
        ordered = sorted(seen.values(), key=lambda x: x["retrieval_score"], reverse=True)
        if max_parents:
            ordered = ordered[:max_parents]
        parents = []
        for o in ordered:
            p = self.get_parent(o["parent_id"])
            if p:
                p["retrieval_score"] = o["retrieval_score"]
                p["hit_child"] = o["hit_child"]
                parents.append(p)
        return parents


_RETRIEVAL: Optional[Retrieval] = None


def get_retrieval() -> Retrieval:
    global _RETRIEVAL
    if _RETRIEVAL is None:
        _RETRIEVAL = Retrieval()
    return _RETRIEVAL


if __name__ == "__main__":
    import sys
    q = sys.argv[1] if len(sys.argv) > 1 else "protein model quality assessment global score"
    r = get_retrieval()
    print("=== dense ===")
    for h in r.dense_search(q, 5):
        print(f"  {h['score']:.3f} {h['meta'].get('source_path','')[:80]}")
    print("=== hybrid -> parent ===")
    parents = r.parent_replace(r.hybrid_search(q), max_parents=5)
    for p in parents:
        print(f"  {p['retrieval_score']:.4f} [{p['content_type']}] {p['source_path'][:80]}")
