"""
中央配置模块（仅 venv_rag 使用）。

职责：
1. 用 pydantic-settings 从 .env / 环境变量读取所有路径与超参。
2. 安全地从 api.txt 读取 DeepSeek 的 api_key / base_url / model。
   —— api_key 绝不写入代码、日志、README、git。任何打印都走 masked()。
3. 提供 get_llm() 工厂（懒加载 langchain_openai），统一构造 DeepSeek LLM。

注意：本文件依赖 pydantic-settings，只用于 RAG 环境。
MinERU 批处理脚本 (src/mineru_batch.py) 刻意保持 stdlib-only，不导入本文件。
"""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

RAG_ROOT_DEFAULT = Path("/home/yej/work/RAG")


# ----------------------------------------------------------------------------
# api.txt 解析（灵活、健壮、不泄密）
# ----------------------------------------------------------------------------
def _parse_api_file(path: Path) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """
    解析 api.txt，返回 (api_key, base_url, model)。

    支持任意行顺序与两种写法：
      - KEY=VALUE  （key 名大小写不敏感：model / base_url / api_key 等别名）
      - 裸值       （以 http(s):// 开头判为 base_url，其余非 url 裸值判为 api_key）

    设计为对未知格式尽量鲁棒，调用方拿到 key 后只在内存使用，绝不落盘。
    """
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    model: Optional[str] = None
    leftovers: list[str] = []

    if not path.exists():
        return None, None, None

    kv = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")
    url_re = re.compile(r"^https?://", re.IGNORECASE)

    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = kv.match(line)
        if m:
            key_name = m.group(1).lower()
            value = m.group(2).strip().strip('"').strip("'")
            if not value:
                continue
            if key_name in {"model", "deepseek_model", "llm_model"}:
                model = value
            elif key_name in {"base_url", "baseurl", "url", "base", "deepseek_base_url"}:
                base_url = value
            elif key_name in {"key", "api_key", "apikey", "api", "token",
                              "deepseek_api_key", "deepseek_key"}:
                api_key = value
            else:
                leftovers.append(value)
            continue
        # 裸值
        if url_re.match(line):
            base_url = line
        else:
            leftovers.append(line)

    # 处理剩余裸值：优先补 base_url（若像 url），否则补 api_key
    for value in leftovers:
        if base_url is None and url_re.match(value):
            base_url = value
        elif api_key is None:
            api_key = value

    return api_key, base_url, model


def mask_secret(secret: Optional[str]) -> str:
    """把密钥掩码为可安全打印的形式，例如 'set(len=35, ****abcd)'。"""
    if not secret:
        return "MISSING"
    n = len(secret)
    tail = secret[-4:] if n >= 8 else "****"
    return f"set(len={n}, ****{tail})"


# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(RAG_ROOT_DEFAULT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- 路径 ----
    rag_root: Path = RAG_ROOT_DEFAULT
    pdf_dir: Path = RAG_ROOT_DEFAULT / "paper"
    mineru_output_dir: Path = RAG_ROOT_DEFAULT / "data" / "mineru_output"
    normalized_dir: Path = RAG_ROOT_DEFAULT / "data" / "normalized"
    chunks_dir: Path = RAG_ROOT_DEFAULT / "data" / "chunks"
    chroma_dir: Path = RAG_ROOT_DEFAULT / "data" / "indexes" / "chroma"
    bm25_dir: Path = RAG_ROOT_DEFAULT / "data" / "indexes" / "bm25"
    docstore_path: Path = RAG_ROOT_DEFAULT / "data" / "indexes" / "docstore.sqlite"
    eval_dir: Path = RAG_ROOT_DEFAULT / "data" / "eval"
    models_dir: Path = RAG_ROOT_DEFAULT / "models"
    api_file: Path = RAG_ROOT_DEFAULT / "api.txt"

    # ---- DeepSeek（key 默认 None，由 api.txt 填充）----
    deepseek_api_key: Optional[str] = Field(default=None)
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-v4-flash"

    # ---- 模型 ----
    embed_model: str = "BAAI/bge-m3"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    force_cpu: int = 0

    # ---- 切片参数 ----
    child_chunk_tokens: int = 200
    parent_chunk_tokens: int = 1000
    child_chunk_overlap: int = 40
    parent_chunk_overlap: int = 100

    # ---- 检索参数 ----
    dense_top_k: int = 40
    bm25_top_k: int = 40
    rrf_k: int = 60
    rerank_top_k: int = 12
    final_context_top_k: int = 6
    min_score_threshold: float = 0.25

    # ---- Chroma ----
    chroma_collection: str = "rag_children"

    # ---- LLM 温度 ----
    router_temperature: float = 0.0
    answer_temperature: float = 0.1

    @model_validator(mode="after")
    def _fill_from_api_file(self) -> "Settings":
        """
        用 api.txt 补全 DeepSeek 凭据。
        优先级：显式环境变量 > api.txt > 字段默认值。
        key 只允许来自环境变量或 api.txt。
        """
        file_key, file_base, file_model = _parse_api_file(self.api_file)

        # key：env 已有则不动；否则用 api.txt
        if not self.deepseek_api_key:
            self.deepseek_api_key = file_key

        # base_url：env 显式设置优先；否则 api.txt；否则默认
        if "DEEPSEEK_BASE_URL" not in os.environ and file_base:
            self.deepseek_base_url = file_base

        # model：env 显式设置优先；否则 api.txt；否则默认
        if "DEEPSEEK_MODEL" not in os.environ and file_model:
            self.deepseek_model = file_model

        return self

    # ---- 便捷方法 ----
    def ensure_dirs(self) -> None:
        for d in [
            self.mineru_output_dir, self.normalized_dir, self.chunks_dir,
            self.chroma_dir, self.bm25_dir, self.eval_dir, self.models_dir,
            self.docstore_path.parent, self.rag_root / "logs",
        ]:
            Path(d).mkdir(parents=True, exist_ok=True)

    def require_api_key(self) -> str:
        if not self.deepseek_api_key:
            raise RuntimeError(
                f"未能从 {self.api_file} 或环境变量读取 DEEPSEEK_API_KEY。"
                "请确认 api.txt 中包含有效的 DeepSeek key。"
            )
        return self.deepseek_api_key

    def get_llm(self, temperature: Optional[float] = None, **kwargs):
        """构造 DeepSeek ChatOpenAI（懒加载 langchain_openai）。"""
        # httpx(openai 客户端依赖) 不支持 socks 代理(缺 socksio)。
        # 进程内移除 socks all_proxy，保留 http(s)_proxy，使任意入口都能调用 DeepSeek。
        for var in ("all_proxy", "ALL_PROXY"):
            val = os.environ.get(var, "")
            if val.startswith("socks"):
                os.environ.pop(var, None)

        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=self.deepseek_model,
            api_key=self.require_api_key(),
            base_url=self.deepseek_base_url,
            temperature=self.answer_temperature if temperature is None else temperature,
            timeout=kwargs.pop("timeout", 120),
            max_retries=kwargs.pop("max_retries", 2),
            **kwargs,
        )

    def device(self) -> str:
        """返回 'cuda' 或 'cpu'（FORCE_CPU=1 强制 CPU）。"""
        if self.force_cpu:
            return "cpu"
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def summary(self) -> str:
        """可安全打印的配置摘要（key 掩码）。"""
        return (
            f"RAG_ROOT={self.rag_root}\n"
            f"PDF_DIR={self.pdf_dir}\n"
            f"MINERU_OUTPUT_DIR={self.mineru_output_dir}\n"
            f"EMBED_MODEL={self.embed_model}\n"
            f"RERANK_MODEL={self.rerank_model}\n"
            f"DEEPSEEK_MODEL={self.deepseek_model}\n"
            f"DEEPSEEK_BASE_URL={self.deepseek_base_url}\n"
            f"DEEPSEEK_API_KEY={mask_secret(self.deepseek_api_key)}\n"
            f"device={self.device()}\n"
            f"child/parent tokens={self.child_chunk_tokens}/{self.parent_chunk_tokens}\n"
            f"dense/bm25/rrf_k/rerank/final="
            f"{self.dense_top_k}/{self.bm25_top_k}/{self.rrf_k}/"
            f"{self.rerank_top_k}/{self.final_context_top_k}"
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


if __name__ == "__main__":
    s = get_settings()
    print("[config self-test] loaded settings:\n")
    print(s.summary())
