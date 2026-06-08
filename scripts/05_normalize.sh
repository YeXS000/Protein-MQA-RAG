#!/usr/bin/env bash
set -euo pipefail
cd /home/yej/work/RAG
# shellcheck disable=SC1091
source venv_rag/bin/activate
python -m src.normalize_mineru "$@"
