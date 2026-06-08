#!/usr/bin/env bash
# ============================================================
# 10_web.sh —— 启动 Streamlit 前端问答页面
#   bash scripts/10_web.sh                 # 默认端口 8501
#   RAG_WEB_PORT=8600 bash scripts/10_web.sh
# 浏览器打开 http://localhost:<port>
# ============================================================
set -euo pipefail
cd /home/yej/work/RAG
unset all_proxy ALL_PROXY 2>/dev/null || true   # httpx(DeepSeek) 不支持 socks
# shellcheck disable=SC1091
source venv_rag/bin/activate
exec streamlit run app/web.py \
  --server.address 0.0.0.0 \
  --server.port "${RAG_WEB_PORT:-8501}" \
  --browser.gatherUsageStats false \
  "$@"
