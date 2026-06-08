"""
标题树解析（M2）。

从 MinERU 的 content_list（每个 block 带 type / text / text_level）恢复论文
章节层级，为每个 block 计算 section_path，并标记 References 之后的内容。

提供两条路径：
1. assign_section_paths(blocks)：主路径，基于 content_list 的 title + text_level。
2. parse_markdown_headings(md_text)：fallback，当只有 *.md 时从 Markdown 标题解析。

设计为 stdlib-only，可在任意环境运行（便于离线自测）。
"""

from __future__ import annotations

import re
from typing import Optional

# 常见论文章节名（用于 fallback 标题识别与归一）
COMMON_SECTIONS = {
    "abstract", "summary", "introduction", "background", "related work",
    "materials and methods", "methods", "method", "methodology",
    "experimental", "experiments", "results", "results and discussion",
    "discussion", "conclusion", "conclusions", "conclusion and future work",
    "acknowledgements", "acknowledgments", "references", "bibliography",
    "supplementary", "supporting information", "appendix", "data availability",
    "author contributions", "competing interests", "funding",
}

# 视为“参考文献起点”的标题
REF_TITLES = {
    "references", "bibliography", "literature cited", "references and notes",
    "reference", "works cited",
}


def normalize_title(text: str) -> str:
    """归一化标题用于匹配：小写、去编号、去标点。"""
    t = text.strip().lower()
    # 去掉前导编号 "1." "1.2" "II." "A." 等
    t = re.sub(r"^[\divxlc]+(\.[\divxlc]+)*[\.\)]?\s+", "", t)
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _looks_like_heading(text: str) -> Optional[int]:
    """
    Fallback：仅凭文本判断是否像标题，返回推测层级，否则 None。
    规则：编号标题(1 / 1.2 / 1.2.3)、全大写短行、命中常见章节名。
    """
    s = text.strip()
    if not s or len(s) > 120:
        return None
    # 编号标题，层级=点的段数
    m = re.match(r"^(\d+(?:\.\d+)*)\s+\S+", s)
    if m:
        return min(s.count(".") + 1 if "." in m.group(1) else 1, 4) if False else \
            min(len(m.group(1).split(".")), 4)
    norm = normalize_title(s)
    if norm in COMMON_SECTIONS:
        return 1
    # 全大写且较短
    letters = re.sub(r"[^A-Za-z]", "", s)
    if letters and s.upper() == s and len(s.split()) <= 8:
        return 1
    return None


def _title_level(block: dict) -> Optional[int]:
    """取得 block 的标题层级；优先 text_level，否则按文本 fallback 推断。"""
    lvl = block.get("text_level")
    if isinstance(lvl, int) and lvl >= 1:
        return lvl
    if (block.get("type") or "").lower() in {"title", "heading", "header"}:
        guessed = _looks_like_heading(block.get("text", "") or "")
        return guessed or 1
    return None


def assign_section_paths(blocks: list[dict]) -> list[dict]:
    """
    输入：有序 block 列表（dict，含 type / text / 可选 text_level）。
    输出：与输入等长的列表，每项 {"section_path": [...], "section_type": "body|references"}。
    """
    stack: list[tuple[int, str]] = []  # (level, title)
    in_refs = False
    out: list[dict] = []

    for b in blocks:
        level = _title_level(b)
        is_title = level is not None
        if is_title:
            title = (b.get("text", "") or "").strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            if title:
                stack.append((level, title))
            if normalize_title(title) in REF_TITLES:
                in_refs = True
        section_path = [t for (_, t) in stack]
        out.append({
            "section_path": section_path,
            "section_type": "references" if in_refs else "body",
        })
    return out


def get_doc_title(blocks: list[dict]) -> str:
    """
    猜测论文标题：第一个 text_level==1 的 title（且在前几页），否则第一个 title，
    否则第一段较长文本的首句。
    """
    titles = []
    for b in blocks[:40]:
        lvl = _title_level(b)
        if lvl is not None and (b.get("text") or "").strip():
            titles.append((lvl, b.get("page_idx", 0), b["text"].strip()))
    if titles:
        # 取层级最高(数值最小)、最靠前的
        titles.sort(key=lambda x: (x[0], x[1]))
        return titles[0][2]
    for b in blocks[:10]:
        t = (b.get("text") or "").strip()
        if len(t) > 15:
            return t.split(".")[0][:200]
    return ""


# --------------------------------------------------------------------------
# Fallback：纯 Markdown 标题解析（当某文档缺 content_list 时）
# --------------------------------------------------------------------------
def parse_markdown_headings(md_text: str) -> list[dict]:
    """
    把 Markdown 拆成 block 序列，识别 ATX 标题(#)，返回带 section_path 的 block 列表：
    [{"type": "title"/"text", "text": ..., "text_level": int|None, "section_path": [...],
      "section_type": "body|references"}].
    """
    blocks: list[dict] = []
    raw_blocks: list[dict] = []
    for line in md_text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)$", line.strip())
        if m:
            raw_blocks.append({
                "type": "title",
                "text": m.group(2).strip(),
                "text_level": len(m.group(1)),
            })
        else:
            txt = line.strip()
            if not txt:
                continue
            # 合并到上一个文本块
            if raw_blocks and raw_blocks[-1]["type"] == "text":
                raw_blocks[-1]["text"] += "\n" + txt
            else:
                raw_blocks.append({"type": "text", "text": txt, "text_level": None})

    paths = assign_section_paths(raw_blocks)
    for b, p in zip(raw_blocks, paths):
        b.update(p)
        blocks.append(b)
    return blocks


if __name__ == "__main__":
    demo = [
        {"type": "title", "text": "DeepUMQA-X", "text_level": 1, "page_idx": 0},
        {"type": "text", "text": "We present a method...", "page_idx": 0},
        {"type": "title", "text": "Methods", "text_level": 1, "page_idx": 1},
        {"type": "title", "text": "Global quality assessment", "text_level": 2, "page_idx": 1},
        {"type": "text", "text": "The global score is computed...", "page_idx": 1},
        {"type": "title", "text": "References", "text_level": 1, "page_idx": 8},
        {"type": "text", "text": "[1] Foo et al.", "page_idx": 8},
    ]
    for b, p in zip(demo, assign_section_paths(demo)):
        print(p["section_type"], "|", " > ".join(p["section_path"]), "||", b["text"][:30])
    print("doc title:", get_doc_title(demo))
