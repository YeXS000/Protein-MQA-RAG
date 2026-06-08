"""
BGE-M3 embedding 封装（M3）。

实现 langchain_core 的 Embeddings 接口，可直接喂给 langchain_chroma。
优先加载本地 models/bge-m3，否则回退在线 BAAI/bge-m3。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from langchain_core.embeddings import Embeddings

from src.config import get_settings


def resolve_model_path(online_name: str, local_dirname: str) -> str:
    s = get_settings()
    local = s.models_dir / local_dirname
    if local.exists() and any(local.iterdir()):
        return str(local)
    return online_name


class BGEEmbeddings(Embeddings):
    """SentenceTransformer(BGE-M3) -> LangChain Embeddings。"""

    def __init__(self, model_path: Optional[str] = None,
                 device: Optional[str] = None, batch_size: int = 32):
        from sentence_transformers import SentenceTransformer

        s = get_settings()
        self.model_path = model_path or resolve_model_path(s.embed_model, "bge-m3")
        self.device = device or s.device()
        self.batch_size = batch_size
        self.model = SentenceTransformer(self.model_path, device=self.device)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vecs = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            show_progress_bar=len(texts) > 64, convert_to_numpy=True,
        )
        return vecs.tolist()

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return vec.tolist()


_EMBEDDER: Optional[BGEEmbeddings] = None


def get_embedder() -> BGEEmbeddings:
    """进程内单例，避免重复加载模型。"""
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = BGEEmbeddings()
    return _EMBEDDER


if __name__ == "__main__":
    emb = get_embedder()
    v = emb.embed_query("protein model quality assessment")
    print(f"[OK] embed dim={len(v)} device={emb.device} model={emb.model_path}")
