"""
建索引（M3/九）。

读取 data/chunks/{children,parents}.jsonl，构建：
1. Chroma 向量库         data/indexes/chroma/      （索引 child.embedding_text）
2. BM25 关键词索引       data/indexes/bm25/        （索引 child.content）
3. Docstore (SQLite)     data/indexes/docstore.sqlite （parent_chunks 全文）

默认排除 is_noise 已在切片阶段处理；这里默认排除 section_type=references 的
child 进入向量/BM25（--include-refs 可保留）。父切片全部入 docstore。

运行：python -m src.build_index            （重建）
      python -m src.build_index --include-refs
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import shutil
import sqlite3
from pathlib import Path

from src.config import get_settings


def _read_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


def _child_metadata(c: dict) -> dict:
    """Chroma 仅接受标量 metadata。"""
    return {
        "child_id": c["child_id"],
        "parent_id": c["parent_id"],
        "doc_id": c["doc_id"],
        "source_pdf": c.get("source_pdf", ""),
        "title": c.get("title", "") or "",
        "section_path": " > ".join(c.get("section_path", [])),
        "section_type": c.get("section_type", "body"),
        "page_start": int(c.get("page_start", 0)),
        "page_end": int(c.get("page_end", 0)),
        "content_type": c.get("content_type", "text"),
        "source_path": c.get("source_path", ""),
    }


def build_docstore(parents: list[dict], db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE parent_chunks (
          parent_id TEXT PRIMARY KEY,
          doc_id TEXT, source_pdf TEXT, title TEXT,
          section_path TEXT, section_type TEXT,
          page_start INTEGER, page_end INTEGER,
          content_type TEXT, content TEXT, html TEXT,
          image_path TEXT, block_ids TEXT, source_path TEXT
        )""")
    cur.execute("CREATE INDEX idx_doc ON parent_chunks(doc_id)")
    cur.execute("CREATE INDEX idx_ctype ON parent_chunks(content_type)")
    rows = [(
        p["parent_id"], p["doc_id"], p.get("source_pdf", ""), p.get("title", ""),
        json.dumps(p.get("section_path", []), ensure_ascii=False),
        p.get("section_type", "body"),
        int(p.get("page_start", 0)), int(p.get("page_end", 0)),
        p.get("content_type", "text"), p.get("content", ""), p.get("html", ""),
        p.get("image_path", ""),
        json.dumps(p.get("block_ids", []), ensure_ascii=False),
        p.get("source_path", ""),
    ) for p in parents]
    cur.executemany("INSERT OR REPLACE INTO parent_chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    conn.close()
    print(f"[OK] docstore: {len(rows)} parents -> {db_path}")


def build_bm25(children: list[dict], bm25_dir: Path) -> None:
    from rank_bm25 import BM25Okapi

    bm25_dir.mkdir(parents=True, exist_ok=True)
    corpus = [_tokenize(c["content"]) for c in children]
    child_ids = [c["child_id"] for c in children]
    bm25 = BM25Okapi(corpus)
    with open(bm25_dir / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    with open(bm25_dir / "child_ids.json", "w", encoding="utf-8") as f:
        json.dump(child_ids, f)
    print(f"[OK] bm25: {len(child_ids)} children -> {bm25_dir/'bm25.pkl'}")


def build_chroma(children: list[dict], chroma_dir: Path, collection: str) -> None:
    from langchain_chroma import Chroma
    from langchain_core.documents import Document

    from src.embedding import get_embedder

    if chroma_dir.exists():
        shutil.rmtree(chroma_dir)
    chroma_dir.mkdir(parents=True, exist_ok=True)

    embedder = get_embedder()
    vs = Chroma(
        collection_name=collection,
        embedding_function=embedder,
        persist_directory=str(chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
    docs, ids = [], []
    for c in children:
        docs.append(Document(page_content=c.get("embedding_text") or c["content"],
                             metadata=_child_metadata(c)))
        ids.append(c["child_id"])

    B = 256
    for i in range(0, len(docs), B):
        vs.add_documents(docs[i:i + B], ids=ids[i:i + B])
        print(f"  chroma add {min(i+B, len(docs))}/{len(docs)}")
    print(f"[OK] chroma: {len(docs)} children -> {chroma_dir} (collection={collection})")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--include-refs", action="store_true",
                    help="把 references 段落也加入向量/BM25 索引（默认排除）")
    args = ap.parse_args()

    s = get_settings()
    s.ensure_dirs()
    children_path = s.chunks_dir / "children.jsonl"
    parents_path = s.chunks_dir / "parents.jsonl"
    if not children_path.exists() or not parents_path.exists():
        print(f"[WARN] 缺少切片文件，先运行 python -m src.chunking")
        return 0

    children = _read_jsonl(children_path)
    parents = _read_jsonl(parents_path)

    # 索引用 children：默认排除 references（父 docstore 仍保留全部）
    if not args.include_refs:
        idx_children = [c for c in children if c.get("section_type") != "references"]
    else:
        idx_children = children
    print(f"[INFO] children total={len(children)} indexed={len(idx_children)} "
          f"parents={len(parents)} (include_refs={args.include_refs})")

    build_docstore(parents, s.docstore_path)
    build_bm25(idx_children, s.bm25_dir)
    build_chroma(idx_children, s.chroma_dir, s.chroma_collection)
    print("[OK] 索引构建完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
