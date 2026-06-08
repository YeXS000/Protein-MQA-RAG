"""
MinERU 输出标准化（M2）。

把每篇 PDF 的 MinERU 输出（优先 *_content_list(_v2).json，缺失时回退 *.md）
统一转成 data/normalized/documents.jsonl —— 每个 block 一行。

每行字段见 AGENT.md 六：
  doc_id, source_pdf, mineru_dir, title, block_id, page, bbox, type,
  text, html, image_path, section_path, section_type, is_noise, raw

运行：python -m src.normalize_mineru
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Optional

from src.config import get_settings
from src.markdown_tree import (
    assign_section_paths,
    get_doc_title,
    parse_markdown_headings,
)

# content_list 中各种可能的字段别名（已对齐 MinERU 3.x 真实 schema）
_CAPTION_KEYS = ["image_caption", "table_caption", "chart_caption", "img_caption", "caption"]
_FOOTNOTE_KEYS = ["image_footnote", "table_footnote", "chart_footnote", "img_footnote", "footnote"]
_TABLE_HTML_KEYS = ["table_body", "table_html", "html"]
_IMG_KEYS = ["img_path", "image_path"]

# MinERU 3.x 中 header/footer/页码等噪声类型
_NOISE_TYPES = {"header", "footer", "page_number", "page_footnote", "page_header"}


def _join(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(str(v).strip() for v in value if str(v).strip())
    return str(value).strip()


def _first(item: dict, keys: list[str]) -> str:
    for k in keys:
        if item.get(k):
            return _join(item[k])
    return ""


def _strip_html(html: str) -> str:
    txt = re.sub(r"<[^>]+>", " ", html)
    return re.sub(r"\s+", " ", txt).strip()


def _norm_type(item: dict) -> str:
    """把 content_list 的原始 type 归一到统一类型集合。"""
    t = (item.get("type") or "").lower()
    if t in _NOISE_TYPES:
        return t  # 保留原噪声类型，后续 is_noise 处理
    if item.get("text_level"):
        return "title"
    if t in {"text", "title"}:
        return "title" if t == "title" else "text"
    if t == "list":
        return "list"
    if t in {"image", "img", "figure"}:
        return "image"
    if t == "chart":
        return "chart"
    if t == "table":
        return "table"
    if t in {"equation", "interline_equation", "inline_equation", "formula"}:
        return "equation"
    return t or "text"


def _is_noise(norm_type: str, text: str) -> bool:
    if norm_type in _NOISE_TYPES:
        return True
    s = (text or "").strip()
    if norm_type in {"image", "chart", "table", "equation"}:
        return False
    if not s:
        return True
    if re.fullmatch(r"\d{1,4}", s):          # 纯页码
        return True
    if len(s) <= 2:                          # 过短碎片
        return True
    return False


def find_doc_dirs(mineru_root: Path) -> list[tuple[str, Path, Path]]:
    """
    返回 [(doc_id, mineru_dir, content_list_path 或 md_path)]。
    优先扁平的 *_content_list.json（本normalizer面向该 schema）；
    其次回退 *.md。注意：*_content_list_v2.json 是嵌套的页/块结构，schema 不同，
    这里不使用它（v1 内容已足够覆盖 text/title/table/image/chart/equation/list）。
    """
    results = []
    if not mineru_root.exists():
        return results
    for stem_dir in sorted(p for p in mineru_root.iterdir() if p.is_dir()):
        doc_id = stem_dir.name
        v1 = [p for p in stem_dir.glob("**/*content_list.json")
              if "content_list_v2" not in p.name]
        md = list(stem_dir.glob("**/*.md"))
        src_file = v1[0] if v1 else (md[0] if md else None)
        if src_file is None:
            continue
        results.append((doc_id, src_file.parent, src_file))
    return results


def _resolve_pdf(doc_id: str, pdf_dir: Path) -> str:
    cand = pdf_dir / f"{doc_id}.pdf"
    if cand.exists():
        return str(cand)
    for p in pdf_dir.glob("*.pdf"):
        if p.stem == doc_id:
            return str(p)
    return str(cand)  # 即使不存在也返回期望路径


def normalize_one(doc_id: str, mineru_dir: Path, src_file: Path, pdf_dir: Path) -> list[dict]:
    source_pdf = _resolve_pdf(doc_id, pdf_dir)

    if src_file.suffix == ".json":
        raw_items = json.loads(src_file.read_text(encoding="utf-8", errors="ignore"))
        if not isinstance(raw_items, list):
            raw_items = raw_items.get("content_list", []) if isinstance(raw_items, dict) else []
        # 为标题树准备 [{type,text,text_level,page_idx}]
        tree_input = [{
            "type": _norm_type(it),
            "text": it.get("text", "") or "",
            "text_level": it.get("text_level"),
            "page_idx": it.get("page_idx", 0),
        } for it in raw_items]
    else:
        # md 回退
        md_blocks = parse_markdown_headings(src_file.read_text(encoding="utf-8", errors="ignore"))
        raw_items = md_blocks
        tree_input = md_blocks

    sec = assign_section_paths(tree_input)
    title = get_doc_title(tree_input)

    records = []
    for idx, (it, sp) in enumerate(zip(raw_items, sec)):
        ntype = _norm_type(it) if src_file.suffix == ".json" else it.get("type", "text")
        page_idx = int(it.get("page_idx", 0) or 0)
        page = page_idx + 1  # 1-based

        html = ""
        image_path = ""
        if ntype == "table":
            html = _first(it, _TABLE_HTML_KEYS)
            cap = _first(it, _CAPTION_KEYS)
            foot = _first(it, _FOOTNOTE_KEYS)
            body_text = _strip_html(html) if html else (it.get("text", "") or "")
            text = "\n".join(x for x in [cap, body_text, foot] if x)
            img = _first(it, _IMG_KEYS)
            if img:
                image_path = str((mineru_dir / img).resolve())
        elif ntype in ("image", "chart"):
            cap = _first(it, _CAPTION_KEYS)
            foot = _first(it, _FOOTNOTE_KEYS)
            text = "\n".join(x for x in [cap, foot] if x)
            img = _first(it, _IMG_KEYS)
            if img:
                image_path = str((mineru_dir / img).resolve())
        elif ntype == "list":
            items = it.get("list_items")
            if isinstance(items, list) and items:
                text = "\n".join(str(x).strip() for x in items if str(x).strip())
            else:
                text = it.get("text", "") or ""
        else:
            text = it.get("text", "") or ""

        bbox = it.get("bbox") or it.get("poly") or []
        if isinstance(bbox, list) and len(bbox) == 8:  # poly -> bbox
            xs, ys = bbox[0::2], bbox[1::2]
            bbox = [min(xs), min(ys), max(xs), max(ys)]

        rec = {
            "doc_id": doc_id,
            "source_pdf": source_pdf,
            "mineru_dir": str(mineru_dir),
            "title": title,
            "block_id": f"{doc_id}_p{page:04d}_b{idx:04d}",
            "page": page,
            "bbox": bbox,
            "type": ntype,
            "text": text,
            "html": html,
            "image_path": image_path,
            "section_path": sp["section_path"],
            "section_type": sp["section_type"],
            "is_noise": _is_noise(ntype, text),
            "raw": it if src_file.suffix == ".json" else {},
        }
        records.append(rec)
    return records


def main() -> int:
    s = get_settings()
    s.ensure_dirs()
    doc_dirs = find_doc_dirs(s.mineru_output_dir)
    if not doc_dirs:
        print(f"[WARN] {s.mineru_output_dir} 下没有可用的 MinERU 输出。先运行 02_run_mineru.sh。")
        return 0

    out_path = s.normalized_dir / "documents.jsonl"
    n_docs = n_blocks = 0
    type_counter: dict[str, int] = {}
    with open(out_path, "w", encoding="utf-8") as f:
        for doc_id, mineru_dir, src_file in doc_dirs:
            try:
                recs = normalize_one(doc_id, mineru_dir, src_file, s.pdf_dir)
            except Exception as e:  # 单篇失败不影响整体
                print(f"[ERROR] normalize 失败 {doc_id}: {e}")
                continue
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                type_counter[r["type"]] = type_counter.get(r["type"], 0) + 1
            n_docs += 1
            n_blocks += len(recs)
            print(f"[OK] {doc_id}: {len(recs)} blocks  (src={src_file.name})")

    print(f"\n[SUMMARY] docs={n_docs} blocks={n_blocks} -> {out_path}")
    print(f"[SUMMARY] type 分布: {dict(sorted(type_counter.items(), key=lambda x: -x[1]))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
