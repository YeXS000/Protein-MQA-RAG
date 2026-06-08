"""
评估指标（M6/十九）。

读取 testset_50.jsonl + predictions.jsonl，计算：
1. Faithfulness      —— 回答 claim 是否被检索上下文支持 (LLM judge, 0~1)
2. Answer Relevance  —— 回答是否切题 (LLM judge, 0~1)
3. Context Recall    —— gold_sources(doc_id) 是否被检索命中 (规则, 0~1)
4. Traceability Match—— 回答引用的来源(parent_id)是否真实且在上下文中 (规则, 0~1)

拒答题(should_answer=false)：正确拒答 -> 各项记为合格；编造 -> Faithfulness/Traceability=0。
输出 eval_report.json + eval_report.md。

运行：python -m src.eval_metrics                （含 LLM judge）
      python -m src.eval_metrics --no-llm-judge  （只算规则指标）
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
from pathlib import Path
from statistics import mean

from src.config import get_settings

_PID_RE = re.compile(r"[A-Za-z0-9][\w\-]*_p\d{4}")
_REFUSAL_MARK = "没有足够证据"


def _is_refusal(pred: dict) -> bool:
    """硬拒答(refused=True) 或 回答中明确出现拒答措辞（语义拒答）都算拒答。"""
    if pred.get("refused"):
        return True
    return _REFUSAL_MARK in (pred.get("answer") or "")


def _cited_parent_ids(answer: str) -> list[str]:
    return list(dict.fromkeys(_PID_RE.findall(answer or "")))


def _docstore_parent_ids(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    conn = sqlite3.connect(str(db_path))
    ids = {r[0] for r in conn.execute("SELECT parent_id FROM parent_chunks")}
    conn.close()
    return ids


def context_recall(pred: dict) -> float | None:
    gold = [g.get("doc_id") for g in pred.get("gold_sources", []) if g.get("doc_id")]
    if not gold:
        return None
    retrieved_docs = {r.get("doc_id") for r in pred.get("retrieved", [])}
    hit = sum(1 for d in gold if d in retrieved_docs)
    return hit / len(gold)


def traceability(pred: dict, valid_ids: set[str]) -> float | None:
    should = pred.get("should_answer", True)
    cited = _cited_parent_ids(pred.get("answer", ""))
    retrieved_pids = {r.get("parent_id") for r in pred.get("retrieved", [])}
    refused = _is_refusal(pred)
    if not should:
        # 拒答题：正确(语义或硬)拒答 -> 1；若给了引用(编造) -> 0
        return 1.0 if refused else (0.0 if cited else 1.0)
    if refused:
        return 0.0
    if not cited:
        return 0.0  # 应答却无来源
    valid = sum(1 for c in cited if c in valid_ids and c in retrieved_pids)
    return valid / len(cited)


# ---------------- LLM judges ----------------
def _judge_chain():
    from langchain_core.output_parsers import JsonOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    s = get_settings()
    llm = s.get_llm(temperature=0.0)
    return ChatPromptTemplate, JsonOutputParser, llm


def faithfulness_relevance(testitem: dict, pred: dict, judge) -> tuple[float, float]:
    """返回 (faithfulness, answer_relevance)。"""
    should = pred.get("should_answer", True)
    refused = _is_refusal(pred)
    answer = pred.get("answer", "")

    # 拒答题
    if not should:
        if refused:
            return 1.0, 1.0
        return 0.0, 0.0  # 无证据却作答 = 幻觉
    if refused:
        # 应答却拒答：未幻觉(faith=1)，但不切题(relevance=0)
        return 1.0, 0.0

    if judge is None:
        return float("nan"), float("nan")

    CPT, JOP, llm = judge
    contexts = "\n\n".join(
        f"[{r.get('parent_id')}] {r.get('source_path','')}" for r in pred.get("retrieved", []))
    prompt = CPT.from_messages([
        ("system",
         "你是严格的评审。基于给定上下文片段标签与问题，对回答打分。只输出 JSON："
         '{{"faithfulness": 0~1, "answer_relevance": 0~1}}。'
         "faithfulness：回答中的关键结论是否能由上下文支持（不能凭空）；"
         "answer_relevance：回答是否直接、切题地回应了问题。"),
        ("human",
         "问题：{q}\n\n检索到的上下文(仅标签/来源，用于判断是否有据)：\n{ctx}\n\n回答：\n{ans}\n\n输出 JSON："),
    ])
    chain = prompt | llm | JOP()
    try:
        out = chain.invoke({"q": testitem["question"], "ctx": contexts or "(无)", "ans": answer})
        f = float(out.get("faithfulness", 0.0))
        r = float(out.get("answer_relevance", 0.0))
        return max(0.0, min(1.0, f)), max(0.0, min(1.0, r))
    except Exception:
        return float("nan"), float("nan")


def _avg(xs):
    xs = [x for x in xs if x is not None and x == x]  # 去 None / NaN
    return round(mean(xs), 4) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm-judge", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    testset = s.eval_dir / "testset_50.jsonl"
    preds_path = s.eval_dir / "predictions.jsonl"
    if not preds_path.exists():
        print(f"[WARN] 缺少 {preds_path}，先运行 python -m src.eval_run")
        return 1

    tmap = {json.loads(l)["id"]: json.loads(l)
            for l in open(testset, encoding="utf-8") if l.strip()}
    preds = [json.loads(l) for l in open(preds_path, encoding="utf-8") if l.strip()]
    valid_ids = _docstore_parent_ids(s.docstore_path)

    judge = None
    if not args.no_llm_judge:
        try:
            judge = _judge_chain()
        except Exception as e:
            print(f"[WARN] LLM judge 不可用，跳过 Faithfulness/Relevance: {e}")

    rows = []
    for p in preds:
        it = tmap.get(p["id"], {})
        cr = context_recall(p)
        tr = traceability(p, valid_ids)
        fa, ar = faithfulness_relevance(it, p, judge)
        rows.append({
            "id": p["id"], "difficulty": p.get("difficulty"), "type": p.get("type"),
            "should_answer": p.get("should_answer", True), "refused": _is_refusal(p),
            "faithfulness": fa, "answer_relevance": ar,
            "context_recall": cr, "traceability": tr,
        })

    # 汇总
    answerable = [r for r in rows if r["should_answer"]]
    rejects = [r for r in rows if not r["should_answer"]]
    overall = {
        "n": len(rows),
        "faithfulness": _avg([r["faithfulness"] for r in rows]),
        "answer_relevance": _avg([r["answer_relevance"] for r in rows]),
        "context_recall": _avg([r["context_recall"] for r in rows]),
        "traceability": _avg([r["traceability"] for r in rows]),
        "reject_correct_rate": _avg([1.0 if r["refused"] else 0.0 for r in rejects]) if rejects else None,
        "answerable_refusal_rate": _avg([1.0 if r["refused"] else 0.0 for r in answerable]) if answerable else None,
    }
    by_diff = {}
    for d in sorted({r["difficulty"] for r in rows}):
        sub = [r for r in rows if r["difficulty"] == d]
        by_diff[d] = {
            "n": len(sub),
            "faithfulness": _avg([r["faithfulness"] for r in sub]),
            "answer_relevance": _avg([r["answer_relevance"] for r in sub]),
            "context_recall": _avg([r["context_recall"] for r in sub]),
            "traceability": _avg([r["traceability"] for r in sub]),
        }

    report = {"overall": overall, "by_difficulty": by_diff, "per_item": rows}
    (s.eval_dir / "eval_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # markdown
    def fmt(x):
        return "-" if x is None else f"{x:.3f}"
    md = ["# 评估报告\n", f"- 样本数: {overall['n']}",
          f"- Faithfulness: {fmt(overall['faithfulness'])}",
          f"- Answer Relevance: {fmt(overall['answer_relevance'])}",
          f"- Context Recall: {fmt(overall['context_recall'])}",
          f"- Traceability Match: {fmt(overall['traceability'])}",
          f"- 拒答题正确拒答率: {fmt(overall['reject_correct_rate'])}",
          f"- 可答题误拒率: {fmt(overall['answerable_refusal_rate'])}\n",
          "## 按难度", "",
          "| 难度 | n | Faithful | Relevance | Recall | Traceability |",
          "|---|---|---|---|---|---|"]
    for d, v in by_diff.items():
        md.append(f"| {d} | {v['n']} | {fmt(v['faithfulness'])} | {fmt(v['answer_relevance'])} "
                  f"| {fmt(v['context_recall'])} | {fmt(v['traceability'])} |")
    (s.eval_dir / "eval_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("[OK] eval_report.json / eval_report.md 已生成")
    print(json.dumps(overall, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
