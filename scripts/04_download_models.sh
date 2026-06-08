#!/usr/bin/env bash
# ============================================================
# 04_download_models.sh —— 从 HuggingFace 下载 BGE 模型到本地 models/
#   models/bge-m3/        embedding (BAAI/bge-m3)
#   models/bge-reranker/  rerank    (BAAI/bge-reranker-v2-m3)
# 本机可直连 HF；如慢可 export HF_ENDPOINT=https://hf-mirror.com
# ============================================================
set -euo pipefail
cd /home/yej/work/RAG
unset all_proxy ALL_PROXY 2>/dev/null || true   # 保留 http(s)_proxy，去掉 socks
# shellcheck disable=SC1091
source venv_rag/bin/activate

mkdir -p models
# export HF_ENDPOINT="https://hf-mirror.com"   # 直连慢时启用镜像

python - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path

base = Path("/home/yej/work/RAG/models")
jobs = [("BAAI/bge-m3", base / "bge-m3"),
        ("BAAI/bge-reranker-v2-m3", base / "bge-reranker")]
for repo, dest in jobs:
    print(f"[DOWNLOAD] {repo} -> {dest}")
    snapshot_download(repo_id=repo, local_dir=str(dest),
                      ignore_patterns=["*.onnx", "onnx/*", "*.msgpack", "*.h5"])
    print(f"[OK] {repo}")
print("[OK] all models downloaded")
PY
echo "[OK] models ready under ./models"
