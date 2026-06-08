"""
父子切片（M2）。

读取 data/normalized/documents.jsonl，生成：
  data/chunks/parents.jsonl    父切片（喂 LLM，~1000 tokens）
  data/chunks/children.jsonl   子切片（用于 embedding，~200 tokens，继承父 metadata）
  data/chunks/chunk_debug.csv  人工检查切片质量

策略（见 AGENT.md 八）：
- 父切片优先按标题树分段，同一 section 合并连续 block，不跨 PDF，尽量不跨一级标题。
- 表格 / 图表各自单独成父切片（保留 caption、html、image_path、page）。
- 子切片在父切片内滑窗（200/overlap40）；表格/图表/公式整块不拆，避免截断表头。
- contextual_prefix 默认规则模板；--llm-context 时用 DeepSeek 生成一句话（失败回退模板）。

运行：python -m src.chunking            （规则模板）
      python -m src.chunking --llm-context
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Optional

from src.config import get_settings

# ---- token 计数（tiktoken 优先，缺失时按字符估算）----
try:
    import tiktoken

    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover
    _ENC = None


def count_tokens(text: str) -> int:
    if _ENC:
        return len(_ENC.encode(text or ""))
    return max(1, len((text or "")) // 4)


def split_tokens(text: str, size: int, overlap: int) -> list[str]:
    """把文本按 token 滑窗切分。无 tiktoken 时退化为按词切分。"""
    text = text or ""
    if not text.strip():
        return []
    step = max(1, size - overlap)
    if _ENC:
        toks = _ENC.encode(text)
        if len(toks) <= size:
            return [text]
        out = []
        for i in range(0, len(toks), step):
            piece = toks[i:i + size]
            if not piece:
                break
            out.append(_ENC.decode(piece))
            if i + size >= len(toks):
                break
        return out
    # 词级回退（size 视作词数近似）
    words = text.split()
    if len(words) <= size:
        return [text]
    out = []
    for i in range(0, len(words), step):
        piece = words[i:i + size]
        if not piece:
            break
        out.append(" ".join(piece))
        if i + size >= len(words):
            break
    return out


def _pdf_stem(source_pdf: str, doc_id: str) -> str:
    return Path(source_pdf).stem if source_pdf else doc_id


def _source_path(stem: str, section_path: list[str], ps: int, pe: int) -> str:
    sec = " > ".join(section_path) if section_path else "(no section)"
    pp = f"pp.{ps}" if ps == pe else f"pp.{ps}-{pe}"
    return f"{stem}.pdf > {sec} > {pp}"


def _rule_context(title: str, section_path: list[str], ps: int, pe: int,
                  content_type: str, content: str) -> str:
    sec = " > ".join(section_path) if section_path else "the document"
    head = (content or "").strip().replace("\n", " ")
    hint = " ".join(head.split()[:14])
    kind = {"table": "a table", "figure": "a figure",
            "equation": "an equation"}.get(content_type, "text")
    return (f"This chunk is from paper '{title or stem_fallback(title)}', "
            f"section {sec}, pages {ps}-{pe}. It contains {kind} discussing: {hint}").strip()


def stem_fallback(title: str) -> str:
    return title or "unknown"


def _read_documents(path: Path) -> dict[str, list[dict]]:
    docs: dict[str, list[dict]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            docs.setdefault(r["doc_id"], []).append(r)
    return docs


def build_parents_for_doc(doc_id: str, blocks: list[dict], parent_tokens: int) -> list[dict]:
    """按 section + 大小切父切片；表格/图表单独成块。"""
    parents: list[dict] = []
    buf: list[dict] = []
    seq = 0

    def flush(carry_last: bool = False):
        nonlocal buf, seq
        usable = [b for b in buf if (b.get("text") or "").strip()]
        if not usable:
            buf = []
            return
        seq += 1
        pid = f"{doc_id}_p{seq:04d}"
        pages = [b["page"] for b in usable]
        section_path = usable[0].get("section_path", [])
        section_type = usable[0].get("section_type", "body")
        title = usable[0].get("title", "")
        source_pdf = usable[0].get("source_pdf", "")
        stem = _pdf_stem(source_pdf, doc_id)
        ps, pe = min(pages), max(pages)
        # 标题块用 markdown 形式拼入，保留层级信息
        lines = []
        for b in usable:
            if b.get("type") == "title":
                lines.append(f"## {b['text'].strip()}")
            else:
                lines.append(b.get("text", "").strip())
        content = "\n\n".join(x for x in lines if x)
        parents.append({
            "parent_id": pid,
            "doc_id": doc_id,
            "source_pdf": source_pdf,
            "title": title,
            "section_path": section_path,
            "section_type": section_type,
            "page_start": ps,
            "page_end": pe,
            "block_ids": [b["block_id"] for b in usable],
            "content": content,
            "content_type": "text",
            "source_path": _source_path(stem, section_path, ps, pe),
        })
        tail = buf[-1:] if carry_last else []
        buf = list(tail)

    def emit_special(b: dict, ctype: str):
        nonlocal seq
        if not ((b.get("text") or "").strip() or b.get("image_path") or b.get("html")):
            return
        seq += 1
        pid = f"{doc_id}_p{seq:04d}"
        section_path = b.get("section_path", [])
        stem = _pdf_stem(b.get("source_pdf", ""), doc_id)
        ps = pe = b["page"]
        parents.append({
            "parent_id": pid,
            "doc_id": doc_id,
            "source_pdf": b.get("source_pdf", ""),
            "title": b.get("title", ""),
            "section_path": section_path,
            "section_type": b.get("section_type", "body"),
            "page_start": ps,
            "page_end": pe,
            "block_ids": [b["block_id"]],
            "content": b.get("text", "") or "",
            "html": b.get("html", ""),
            "image_path": b.get("image_path", ""),
            "content_type": ctype,
            "source_path": _source_path(stem, section_path, ps, pe),
        })

    prev_top = None
    for b in blocks:
        if b.get("is_noise"):
            continue
        ntype = b.get("type")
        if ntype in {"table", "image", "chart"}:
            flush()
            emit_special(b, "table" if ntype == "table" else "figure")
            prev_top = None
            continue
        top = (b.get("section_path") or [None])[0]
        # 一级标题变化 -> 切段
        if buf and top != prev_top:
            flush()
        buf.append(b)
        prev_top = top
        # 超过父大小 -> 切段（块级 overlap：保留最后一块）
        cur_tokens = sum(count_tokens(x.get("text", "")) for x in buf)
        if cur_tokens >= parent_tokens and len(buf) > 1:
            flush(carry_last=True)
            prev_top = (buf[0].get("section_path") or [None])[0] if buf else None
    flush()
    return parents


def build_children_for_parent(parent: dict, child_tokens: int, overlap: int) -> list[dict]:
    base = {
        "parent_id": parent["parent_id"],
        "doc_id": parent["doc_id"],
        "source_pdf": parent["source_pdf"],
        "title": parent["title"],
        "section_path": parent["section_path"],
        "section_type": parent.get("section_type", "body"),
        "page_start": parent["page_start"],
        "page_end": parent["page_end"],
        "content_type": parent["content_type"],
        "source_path": parent["source_path"],
        "contextual_prefix": parent.get("contextual_prefix", ""),
        "image_path": parent.get("image_path", ""),
    }
    # 表格/图表/公式整块不拆
    if parent["content_type"] in {"table", "figure"}:
        pieces = [parent["content"]] if (parent["content"] or "").strip() else [
            parent.get("contextual_prefix", "")]
    else:
        pieces = split_tokens(parent["content"], child_tokens, overlap)

    children = []
    for ci, piece in enumerate(pieces, 1):
        if not (piece or "").strip():
            continue
        cid = f"{parent['parent_id']}_c{ci:04d}"
        prefix = base["contextual_prefix"]
        children.append({
            "child_id": cid,
            **base,
            "content": piece,
            "embedding_text": (prefix + "\n" + piece).strip() if prefix else piece,
        })
    return children


def maybe_llm_context(parents: list[dict], use_llm: bool) -> None:
    """为每个 parent 填 contextual_prefix。默认规则模板；use_llm 时用 DeepSeek。"""
    llm = None
    if use_llm:
        try:
            from langchain_core.prompts import ChatPromptTemplate
            from langchain_core.output_parsers import StrOutputParser

            s = get_settings()
            base_llm = s.get_llm(temperature=0.0)
            prompt = ChatPromptTemplate.from_messages([
                ("system",
                 "You write ONE concise English sentence describing what a passage is about. "
                 "Do NOT add facts not present. State the paper section and the main topic."),
                ("human",
                 "Paper: {title}\nSection: {section}\nPassage:\n{content}\n\nOne-sentence context:"),
            ])
            llm = prompt | base_llm | StrOutputParser()
        except Exception as e:
            print(f"[WARN] LLM contextual_prefix 不可用，回退规则模板: {e}")
            llm = None

    for p in parents:
        rule = _rule_context(p["title"], p["section_path"], p["page_start"],
                             p["page_end"], p["content_type"], p["content"])
        if llm is not None:
            try:
                out = llm.invoke({
                    "title": p["title"],
                    "section": " > ".join(p["section_path"]),
                    "content": p["content"][:1500],
                }).strip()
                p["contextual_prefix"] = out or rule
            except Exception:
                p["contextual_prefix"] = rule
        else:
            p["contextual_prefix"] = rule


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-context", action="store_true",
                    help="用 DeepSeek 生成 contextual_prefix（默认规则模板）")
    args = ap.parse_args()

    s = get_settings()
    s.ensure_dirs()
    docs_path = s.normalized_dir / "documents.jsonl"
    if not docs_path.exists():
        print(f"[WARN] 缺少 {docs_path}，先运行 python -m src.normalize_mineru")
        return 0

    docs = _read_documents(docs_path)
    all_parents, all_children = [], []
    for doc_id, blocks in docs.items():
        parents = build_parents_for_doc(doc_id, blocks, s.parent_chunk_tokens)
        all_parents.extend(parents)

    maybe_llm_context(all_parents, args.llm_context)

    for p in all_parents:
        all_children.extend(
            build_children_for_parent(p, s.child_chunk_tokens, s.child_chunk_overlap))

    parents_path = s.chunks_dir / "parents.jsonl"
    children_path = s.chunks_dir / "children.jsonl"
    debug_path = s.chunks_dir / "chunk_debug.csv"

    with open(parents_path, "w", encoding="utf-8") as f:
        for p in all_parents:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(children_path, "w", encoding="utf-8") as f:
        for c in all_children:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    pmap = {p["parent_id"]: p for p in all_parents}
    with open(debug_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["child_id", "parent_id", "doc_id", "content_type", "section_type",
                    "section_path", "pages", "child_tokens", "parent_tokens",
                    "child_preview", "parent_preview"])
        for c in all_children:
            p = pmap[c["parent_id"]]
            w.writerow([
                c["child_id"], c["parent_id"], c["doc_id"], c["content_type"],
                c.get("section_type", ""), " > ".join(c["section_path"]),
                f"{c['page_start']}-{c['page_end']}",
                count_tokens(c["content"]), count_tokens(p["content"]),
                (c["content"][:120].replace("\n", " ")),
                (p["content"][:120].replace("\n", " ")),
            ])

    ct = {}
    for p in all_parents:
        ct[p["content_type"]] = ct.get(p["content_type"], 0) + 1
    print(f"[SUMMARY] docs={len(docs)} parents={len(all_parents)} children={len(all_children)}")
    print(f"[SUMMARY] parent content_type 分布: {ct}")
    print(f"[SUMMARY] tiktoken={'on' if _ENC else 'off(char-approx)'}")
    print(f"[OUT] {parents_path}\n[OUT] {children_path}\n[OUT] {debug_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
