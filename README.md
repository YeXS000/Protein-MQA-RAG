# 蛋白质模型质量评估 RAG 知识库

为 `/home/yej/work/RAG/paper` 下 **104 篇**关于模型质量评估（EMA/MQA/QA）、CASP、
蛋白质结构/复合物质量、AlphaFold confidence、interface QA 等论文构建的本地 RAG 知识库。

两阶段工程：
- **阶段 A（解析）**：MinERU 把 PDF 解析为 Markdown / JSON / 表格 / 公式 / 图片（独立环境 `venv_mineru`）。
- **阶段 B（RAG）**：标准化 → 父子切片 → BGE 向量 + BM25 + RRF 混合检索 → BGE 重排 →
  DeepSeek（LangChain v1 LCEL）带来源回答、拒答、意图路由、工具调用、评估（独立环境 `venv_rag`）。

> 设计约束：API key 只从 `api.txt` 读取，绝不写入代码/日志/README/git；MinERU 与 RAG 环境分离；
> 所有核心链用 LCEL `|` 构建；不在 WSL 内装 NVIDIA 驱动。

---

## 1. 目标
- 输入：104 篇领域 PDF。
- 输出：可命令行问答、带结构化溯源（论文/章节/页码/parent_id）、有拒答机制、可复现评估的 RAG 系统。

## 2. 目录结构
```
RAG/
├── paper/                      # 原始 PDF（104 篇）
├── api.txt                     # DeepSeek 凭据（git 忽略；勿提交）
├── data/
│   ├── mineru_output/          # MinERU 原始输出
│   ├── normalized/documents.jsonl
│   ├── chunks/{parents,children}.jsonl, chunk_debug.csv
│   ├── indexes/{chroma/, bm25/, docstore.sqlite}
│   └── eval/{testset_50.jsonl, predictions.jsonl, eval_report.{json,md}}
├── models/{bge-m3, bge-reranker}/
├── src/   config, mineru_batch, normalize_mineru, markdown_tree, chunking,
│           embedding, build_index, retrievers, rerank, router, tools,
│           chains, answer, eval_*  
├── app/cli.py                  # Typer CLI
├── scripts/00..09 *.sh
├── requirements-rag.txt  requirements-mineru.txt
├── .env.example  .gitignore  README.md
└── venv_mineru/  venv_rag/     # 两个独立虚拟环境（git 忽略）
```

## 3. WSL GPU 检查
```bash
bash scripts/00_check_gpu.sh
```
只检查 `nvidia-smi`，**不在 WSL 内安装 NVIDIA Linux 驱动**（驱动装在 Windows 主机）。
本机：RTX 5060 Laptop，8GB 显存，Blackwell `sm_120`，driver 573.24（CUDA 12.8）。

## 4. MinERU 环境安装
```bash
bash scripts/01_setup_mineru_env.sh     # 创建 venv_mineru，装 mineru[all] + cu128 torch
```

## 5. RAG 环境安装
```bash
bash scripts/03_setup_rag_env.sh        # 创建 venv_rag，装 cu128 torch + requirements-rag.txt
```

## 6. 模型下载
```bash
bash scripts/04_download_models.sh      # 下载 BAAI/bge-m3 与 bge-reranker-v2-m3 到 models/
```

## 7. PDF 批量解析
```bash
bash scripts/02_run_mineru.sh --limit 3     # 先小批量自测
bash scripts/02_run_mineru.sh               # 全量 104 篇
```
特性：单篇失败不中断；backend 降级（默认 `pipeline`，最稳，适合 8GB）；幂等跳过已完成；
失败写 `logs/mineru_failed.txt`，状态写 `logs/mineru_status.csv`，每篇日志在 `logs/mineru/`。

## 8. 文档标准化
```bash
bash scripts/05_normalize.sh            # -> data/normalized/documents.jsonl（每 block 一行）
```

## 9. 切片
```bash
bash scripts/06_build_chunks.sh         # 规则 contextual_prefix
bash scripts/06_build_chunks.sh --llm-context   # 用 DeepSeek 生成一句话上下文
```
产出 `parents.jsonl`（~1000 tok，喂 LLM）、`children.jsonl`（~200 tok，做检索）、`chunk_debug.csv`（人工检查）。

## 10. 建索引
```bash
bash scripts/07_build_index.sh          # Chroma(child) + BM25(child) + docstore.sqlite(parent)
```
默认排除 references 段进入向量/BM25；`--include-refs` 可保留。

## 11. 查询示例
```bash
bash scripts/08_query.sh "CASP 中 EMA/MQA 常用的 global 指标有哪些？"
# 或
source venv_rag/bin/activate
python -m app.cli ask "DeepUMQA 和 DeepUMQA-X 的区别是什么？"
python -m app.cli ask "哪些方法属于 single-model QA，哪些属于 consensus QA？"
python -m app.cli ask "知识库里某个不存在的主题"        # 触发拒答
python -m app.cli ask "表里报告了哪些数值" --content-type table
python -m app.cli route "DeepUMQA 和 DeepUMQA-X 的区别？"  # 查看意图路由 JSON
```
输出包含【回答】与【来源】列表：`文件名.pdf | section_path | pp.x-y | parent_id | score`。

## 12. 评估方法
```bash
python -m src.eval_generate_testset       # 生成 testset_50.jsonl（易15/中15/难10/表格5/拒答5）
bash scripts/09_eval.sh                    # 预测 + 4 指标报告
python -m src.eval_metrics --no-llm-judge # 只算规则指标（Context Recall / Traceability）
```
指标：Faithfulness、Answer Relevance（LLM judge）、Context Recall（gold doc_id 命中）、
Traceability Match（引用 parent_id 真实且在上下文中）。报告：`data/eval/eval_report.{json,md}`。

## 13. 常见错误
- **`mineru: command not found`**：未 `source venv_mineru/bin/activate`。
- **`torch.cuda.is_available()==False` 或 "driver too old"**：装了 CUDA13 版 torch。需 `+cu128`（见 §14）。
- **下载 `nvidia-*-cu12` 超时**：`pypi.nvidia.com` 不可达；用 tuna 镜像作主索引（脚本已配置）。
- **DeepSeek 401 / key 缺失**：检查 `api.txt`；`python -m app.cli config` 会显示掩码后的 key 状态。
- **HF 下载慢**：`export HF_ENDPOINT=https://hf-mirror.com`。
- **8GB 显存 OOM**：MinERU 用 `pipeline` backend；RAG 可 `FORCE_CPU=1` 退回 CPU。

## 14. CUDA / PyTorch / Paddle / WSL 注意事项
- GPU 是 **Blackwell sm_120**，必须用 **cu128**（CUDA 12.8）的 torch；CUDA13 版会因驱动过旧失败。
- 安装命令（脚本已内置）：tuna 作主索引提供 `nvidia-*-cu12` 依赖，pytorch cu128 索引作 extra 提供 `+cu128` torch，并 **pin `torch==2.11.0+cu128`**：
  ```bash
  uv pip install "torch==2.11.0+cu128" \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --index-strategy unsafe-best-match
  ```
- **MinERU 与 RAG 环境严格分离**，避免 torch/CUDA/Paddle 互相污染。MinERU `pipeline` backend 不强依赖 Paddle-GPU。
- 不在 WSL 内安装 NVIDIA 驱动；驱动在 Windows 主机更新即可。

## 15. 如何添加新 PDF
1. 放入 `paper/`。
2. `bash scripts/02_run_mineru.sh`（幂等，只解析新文件）。
3. `bash scripts/05_normalize.sh && bash scripts/06_build_chunks.sh`。
4. `bash scripts/07_build_index.sh`（重建索引）。

## 16. 如何重建索引
```bash
bash scripts/07_build_index.sh          # 默认清空并重建 Chroma/BM25/docstore
```
若改了切片参数（`.env` 的 *_TOKENS / TOP_K），先重跑 `06_build_chunks.sh` 再重建索引。

---

### 端到端最短路径
```bash
bash scripts/00_check_gpu.sh
bash scripts/01_setup_mineru_env.sh
bash scripts/03_setup_rag_env.sh
bash scripts/04_download_models.sh
bash scripts/02_run_mineru.sh
bash scripts/05_normalize.sh
bash scripts/06_build_chunks.sh
bash scripts/07_build_index.sh
python -m src.eval_generate_testset
bash scripts/08_query.sh "CASP 中 EMA/MQA 常用的 global 指标有哪些？"
bash scripts/09_eval.sh
```

> 配置见 `.env.example`（复制为 `.env` 可覆盖默认值）。DeepSeek 凭据放 `api.txt`，由 `src/config.py` 安全读取。
