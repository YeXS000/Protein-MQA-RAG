#!/usr/bin/env bash
set -euo pipefail
cd /home/yej/work/RAG
unset all_proxy ALL_PROXY 2>/dev/null || true   # httpx(DeepSeek) 不支持 socks
# shellcheck disable=SC1091
source venv_rag/bin/activate
python -m src.eval_run "$@"
python -m src.eval_metrics "$@"
