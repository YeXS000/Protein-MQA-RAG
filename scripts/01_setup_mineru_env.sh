#!/usr/bin/env bash
# ============================================================
# 01_setup_mineru_env.sh —— 创建 MinERU 独立虚拟环境 venv_mineru
#
# 关键点：
#  * MinERU 3.x 支持 Python 3.10-3.13；这里用系统 python3 建 venv。
#  * Blackwell GPU (RTX 50 系, sm_120) 必须用 cu128 的 torch；
#    顺序：先装 mineru[all]，再用 cu128 轮子覆盖 torch，最后校验。
#  * MinERU 依赖较重，刻意与 RAG 环境分离，避免 CUDA/torch 互相污染。
# ============================================================
set -euo pipefail
cd /home/yej/work/RAG

PYBIN="${PYBIN:-python3}"
echo "[INFO] 使用 $($PYBIN --version 2>&1) ($(command -v $PYBIN)) 创建 venv_mineru"

if [ ! -d venv_mineru ]; then
  "$PYBIN" -m venv venv_mineru
fi
# shellcheck disable=SC1091
source venv_mineru/bin/activate

python -m pip install --upgrade pip
pip install -q uv

echo "[STEP] 安装 mineru[all] (体积较大, 请耐心) ..."
uv pip install -U "mineru[all]"

echo "[STEP] 用 cu128 轮子覆盖 torch (Blackwell sm_120 必需) ..."
# mineru[all] 默认装的是 CUDA13 版 torch，在 12.8 驱动上不可用，必须覆盖为 +cu128。
# tuna 作主索引提供 nvidia-*-cu12 依赖(避免 pypi.nvidia.com 超时)，cu128 作 extra 提供 +cu128。
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
TORCH_CU128_VERSION="${TORCH_CU128_VERSION:-2.11.0+cu128}"
TORCHVISION_CU128_VERSION="${TORCHVISION_CU128_VERSION:-0.26.0+cu128}"
uv pip install "torch==${TORCH_CU128_VERSION}" "torchvision==${TORCHVISION_CU128_VERSION}" \
  --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  --index-strategy unsafe-best-match

echo "[STEP] 校验 torch / CUDA ..."
python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
    print("arch_list:", torch.cuda.get_arch_list())
PY

echo "[STEP] mineru CLI 自检 ..."
mineru --help 2>&1 | head -40 || echo "[WARN] mineru --help 返回非零，请检查安装日志"

echo "[OK] MinERU env created at ./venv_mineru"
echo "     激活：source venv_mineru/bin/activate"
