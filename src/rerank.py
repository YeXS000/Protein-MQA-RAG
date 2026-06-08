"""
重排（M4/十一）。

用 BGE reranker (BAAI/bge-reranker-v2-m3) 对 parent chunks 做 query-doc 相关性打分。
- 过长 parent 取前 ~1200 tokens，并前置 title / section_path / page 信息参与 rerank。
- 表格类保留完整内容（不截断表头）。
- 返回 normalize 后的分数 (0~1, sigmoid)，供拒答阈值判断。

实现说明：直接用 transformers 的 AutoModelForSequenceClassification，避免依赖
FlagEmbedding 的 tokenizer.prepare_for_model（在 transformers>=5 已被移除）。
"""

from __future__ import annotations

from typing import Optional

from src.config import get_settings
from src.embedding import resolve_model_path

_MAX_CHARS = 4800  # ~1200 tokens 粗略上限
_MAX_LEN = 512     # reranker 输入 token 上限


def _rerank_text(p: dict) -> str:
    head = (f"Title: {p.get('title','')} | "
            f"Section: {' > '.join(p.get('section_path', []))} | "
            f"pp.{p.get('page_start')}-{p.get('page_end')}")
    body = p.get("content", "") or ""
    if p.get("content_type") == "table":
        return head + "\n" + body  # 表格不截断
    return head + "\n" + body[:_MAX_CHARS]


class Reranker:
    """基于 transformers cross-encoder 的 BGE reranker（版本稳健）。"""

    def __init__(self, model_path: Optional[str] = None, use_fp16: bool = True,
                 batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        s = get_settings()
        self.model_path = model_path or resolve_model_path(s.rerank_model, "bge-reranker")
        self.device = s.device()
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        model = AutoModelForSequenceClassification.from_pretrained(self.model_path)
        if use_fp16 and self.device == "cuda":
            model = model.half()
        self.model = model.to(self.device).eval()
        self._torch = torch

    def _scores(self, query: str, texts: list[str]) -> list[float]:
        torch = self._torch
        out: list[float] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i:i + self.batch_size]
            enc = self.tokenizer(
                [query] * len(batch), batch, padding=True, truncation=True,
                max_length=_MAX_LEN, return_tensors="pt",
            ).to(self.device)
            with torch.no_grad():
                logits = self.model(**enc).logits.view(-1).float()
                probs = torch.sigmoid(logits)  # normalize -> 0~1
            out.extend(probs.cpu().tolist())
        return out

    def rerank(self, query: str, parents: list[dict],
               top_n: Optional[int] = None) -> list[dict]:
        if not parents:
            return []
        texts = [_rerank_text(p) for p in parents]
        scores = self._scores(query, texts)
        for p, sc in zip(parents, scores):
            p["rerank_score"] = float(sc)
        ranked = sorted(parents, key=lambda x: x.get("rerank_score", 0.0), reverse=True)
        return ranked[:top_n] if top_n else ranked


_RERANKER: Optional[Reranker] = None


def get_reranker() -> Reranker:
    global _RERANKER
    if _RERANKER is None:
        _RERANKER = Reranker()
    return _RERANKER


if __name__ == "__main__":
    rr = get_reranker()
    demo = [
        {"title": "DeepUMQA-X", "section_path": ["Methods"], "page_start": 3, "page_end": 3,
         "content": "global model quality score from structural features", "content_type": "text"},
        {"title": "TM-align", "section_path": ["Intro"], "page_start": 1, "page_end": 1,
         "content": "structure alignment algorithm based on TM-score", "content_type": "text"},
    ]
    out = rr.rerank("how is global model quality score computed", demo)
    for p in out:
        print(f"  {p['rerank_score']:.3f}  {p['title']}")
