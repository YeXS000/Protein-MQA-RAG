#!/usr/bin/env bash
# ============================================================
# 00_check_gpu.sh —— 检查 WSL 内 GPU 可见性（不安装任何驱动）
# 重要：不要在 WSL Ubuntu 里安装 NVIDIA Linux 驱动。
#       驱动只在 Windows 主机安装；WSL 通过 /usr/lib/wsl 透传。
# ============================================================
set -euo pipefail

echo "==================================================="
echo "[CHECK] WSL GPU status"
echo "==================================================="

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] 找不到 nvidia-smi。"
  echo "        请在 Windows 主机安装/更新 NVIDIA 驱动 (>=545)，"
  echo "        不要在 WSL Ubuntu 内安装 NVIDIA Linux 驱动。"
  exit 1
fi

if ! nvidia-smi >/dev/null 2>&1; then
  echo "[ERROR] nvidia-smi 存在但执行失败。请检查 Windows 驱动与 WSL2 配置。"
  exit 1
fi

echo "[OK] nvidia-smi 可用："
nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,compute_cap \
  --format=csv 2>/dev/null || nvidia-smi

echo
echo "[INFO] python3: $(python3 --version 2>&1)  ($(command -v python3))"

# Blackwell (RTX 50 系, compute_cap 12.x) 提示
CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
if [[ "${CAP}" == 12.* ]]; then
  echo "[NOTE] 检测到 Blackwell GPU (compute_cap=${CAP}, sm_120)。"
  echo "       安装 PyTorch 时必须使用 cu128 轮子："
  echo "       pip install torch --index-url https://download.pytorch.org/whl/cu128"
fi

echo "[OK] GPU visible in WSL"
