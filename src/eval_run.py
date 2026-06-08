"""
跑评估预测（M6）：读取 testset_50.jsonl，对每题检索+回答，写 predictions.jsonl。

运行：python -m src.eval_run               （默认 answer_question: hybrid+rerank）
      python -m src.eval_run --route       （用 router 决策）
      python -m src.eval_run --limit 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import get_settings


def _retrieved_sources(parents: list[dict]) -> list[dict]:
    out = []
    for p in parents:
        out.append({
            "doc_id": p.get("doc_id"),
            "parent_id": p.get("parent_id"),
            "page_start": p.get("page_start"),
            "page_end": p.get("page_end"),
            "section_path": p.get("section_path", []),
            "source_path": p.get("source_path", ""),
            "score": float(p.get("rerank_score", p.get("retrieval_score", 0.0))),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--route", action="store_true", help="使用 router 决策")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    s = get_settings()
    s.ensure_dirs()
    testset = s.eval_dir / "testset_50.jsonl"
    if not testset.exists():
        print(f"[WARN] 缺少 {testset}，先运行 python -m src.eval_generate_testset")
        return 1

    items = [json.loads(l) for l in open(testset, encoding="utf-8") if l.strip()]
    if args.limit:
        items = items[: args.limit]

    if args.route:
        from src.router import routed_answer as solve
    else:
        from src.answer import answer_question as solve

    out_path = s.eval_dir / "predictions.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for i, it in enumerate(items, 1):
            q = it["question"]
            try:
                res = solve(q)
            except Exception as e:
                print(f"[ERROR] {it['id']}: {e}")
                res = {"answer": "", "refused": True, "best_score": 0.0, "parents": []}
            pred = {
                "id": it["id"],
                "question": q,
                "difficulty": it.get("difficulty"),
                "type": it.get("type"),
                "should_answer": it.get("should_answer", True),
                "gold_sources": it.get("gold_sources", []),
                "answer": res.get("answer", ""),
                "refused": res.get("refused", False),
                "best_score": float(res.get("best_score", 0.0)),
                "retrieved": _retrieved_sources(res.get("parents", [])),
            }
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")
            tag = "REFUSE" if pred["refused"] else "ANSWER"
            print(f"[{i}/{len(items)}] {it['id']:10s} {tag} score={pred['best_score']:.3f}")

    print(f"[OK] predictions -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
