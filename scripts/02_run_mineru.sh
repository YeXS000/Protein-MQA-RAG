#!/usr/bin/env bash
# ============================================================
# 02_run_mineru.sh —— 批量解析 paper/*.pdf（鲁棒批处理）
#
# 透传参数给 src/mineru_batch.py，例如：
#   bash scripts/02_run_mineru.sh --limit 3      # 自测前 3 篇
#   bash scripts/02_run_mineru.sh --only DeepUMQA
#   bash scripts/02_run_mineru.sh                # 全量 104 篇
#   bash scripts/02_run_mineru.sh --force        # 重解析
#
# 失败处理 / 降级 / 幂等跳过 / 输出检查 全部在 mineru_batch.py 内实现。
# ============================================================
set -euo pipefail
cd /home/yej/work/RAG

# httpx 不支持 socks 代理(缺 socksio)；保留 http(s)_proxy，去掉 socks all_proxy。
unset all_proxy ALL_PROXY 2>/dev/null || true

# shellcheck disable=SC1091
source venv_mineru/bin/activate

mkdir -p data/mineru_output logs logs/mineru

# 模型从 HuggingFace 拉取（本机可直连 HF；如需镜像可改 hf-mirror.com）
export MINERU_MODEL_SOURCE="${MINERU_MODEL_SOURCE:-huggingface}"
# export HF_ENDPOINT="https://hf-mirror.com"   # 如直连 HF 慢可启用

python src/mineru_batch.py "$@" 2>&1 | tee -a logs/mineru_batch.log
