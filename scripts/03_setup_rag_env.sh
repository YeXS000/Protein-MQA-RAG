#!/usr/bin/env bash
# ============================================================
# 03_setup_rag_env.sh —— 创建 RAG 独立虚拟环境 venv_rag
#  * 与 venv_mineru 分离，避免 torch / CUDA 互相污染。
#  * Blackwell GPU：先装 cu128 torch，再装其余依赖。
# ============================================================
set -euo pipefail
cd /home/yej/work/RAG

PYBIN="${PYBIN:-python3}"
echo "[INFO] 使用 $($PYBIN --version 2>&1) 创建 venv_rag"

if [ ! -d venv_rag ]; then
  "$PYBIN" -m venv venv_rag
fi
# shellcheck disable=SC1091
source venv_rag/bin/activate

python -m pip install --upgrade pip
pip install -q uv

echo "[STEP] 安装 cu128 torch (Blackwell sm_120) ..."
# 网络要点（国内 WSL）：
#  * PyPI 默认 torch 现为 CUDA13 版（nvidia-*-cu13），在 12.8 驱动上不可用；
#  * download.pytorch.org/whl/cu128 的 torch 依赖 nvidia-*-cu12 会指向 pypi.nvidia.com（常超时）。
# 解法：tuna 作主索引提供 nvidia-*-cu12 依赖；cu128 索引作 extra 提供 +cu128 的 torch；
#       并显式 pin +cu128，避免落到 tuna 的 cu13 版。
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
TORCH_CU128_VERSION="${TORCH_CU128_VERSION:-2.11.0+cu128}"
uv pip install "torch==${TORCH_CU128_VERSION}" \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match

echo "[STEP] 安装 RAG 依赖 (requirements-rag.txt) ..."
uv pip install -r requirements-rag.txt

echo "[STEP] 校验关键依赖 ..."
python - <<'PY'
import torch, langchain, langchain_core
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("arch_list:", torch.cuda.get_arch_list())
print("langchain:", langchain.__version__, "core:", langchain_core.__version__)
import chromadb, sentence_transformers, FlagEmbedding, rank_bm25, typer  # noqa
print("[OK] core RAG deps import fine")
PY

echo "[OK] RAG env created at ./venv_rag"
echo "     激活：source venv_rag/bin/activate"
