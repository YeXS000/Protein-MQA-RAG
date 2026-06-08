# 项目交付报告：104 篇模型质量评估 PDF 的 RAG 知识库

> 项目根目录：`/home/yej/work/RAG`　|　全部 6 个 Milestone 完成，端到端命令行系统可运行，评估报告可复现。

## 相关报告文件
- 本文件：`REPORT.md`（里程碑交付总报告）
- 评估报告：`data/eval/eval_report.md` / `data/eval/eval_report.json`（脚本自动生成）
- 示例查询结果：`examples/sample_queries.md`（5 个验收查询，含来源）
- 解析状态/失败：`logs/mineru_status.csv` / `logs/mineru_failed.txt`
- 切片人工检查：`data/chunks/chunk_debug.csv`

---

## 一、评估结果（50 样例，全量 104 篇语料）

| 指标 | 总分 | easy | medium | hard | table | reject |
|---|---|---|---|---|---|---|
| Faithfulness | **0.916** | 0.99 | 0.89 | 0.97 | 0.80 | 0.80 |
| Answer Relevance | **0.862** | 1.00 | 0.93 | 0.90 | 0.24 | 0.80 |
| Context Recall | **0.720** | 0.83 | 0.71 | 0.43 | 1.00 | – |
| Traceability Match | **0.610** | 0.73 | 0.60 | 0.45 | 0.40 | 0.80 |

拒答题正确拒答率 0.80；可答题误拒率 0.11。（LLM judge 有随机性，Faithfulness/Relevance 跨次 ±0.05 波动；Context Recall 为确定性指标。）

---

## 二、各 Milestone 完成情况

### M1 — MinERU 解析环境与批处理 ✅
- **已完成**：`venv_mineru`(mineru 3.2.3 + torch 2.11.0+cu128)；鲁棒批处理（backend 降级 / 失败不中断 / 幂等跳过 / 输出检查）。
- **修改文件**：`scripts/00_check_gpu.sh`、`01_setup_mineru_env.sh`、`02_run_mineru.sh`、`src/mineru_batch.py`。
- **如何运行**：`bash scripts/01_setup_mineru_env.sh` → `bash scripts/02_run_mineru.sh`
- **自测结果**：**104/104 成功，0 失败**（102 ok + 2 skip）。`logs/mineru_failed.txt` 为空。

### M2 — 标准化 + 父子切片 ✅
- **已完成**：标题树 + section_path；header/footer/页码噪声与 References 标记；父(~1000 tok)/子(~200 tok) 切片 + metadata 继承 + contextual_prefix；表格/图表单独成父切片。
- **修改文件**：`src/normalize_mineru.py`、`src/markdown_tree.py`、`src/chunking.py`。
- **如何运行**：`bash scripts/05_normalize.sh` → `bash scripts/06_build_chunks.sh`
- **自测结果**：104 docs → 17428 blocks → **3939 parents / 13124 children**；0 孤儿 child、0 缺失 metadata。

### M3 — 基础 RAG ✅
- **已完成**：BGE-M3 embedding(GPU)、Chroma、parent replacement、DeepSeek LCEL 回答链、强制来源引用、拒答机制。
- **修改文件**：`src/embedding.py`、`src/build_index.py`、`src/chains.py`、`src/answer.py`、`app/cli.py`。
- **如何运行**：`bash scripts/07_build_index.sh` → `bash scripts/08_query.sh "问题"`
- **自测结果**：5 个验收查询全部返回带真实来源的回答（见 `examples/sample_queries.md`）。

### M4 — 增强检索 ✅
- **已完成**：BM25(rank-bm25)、hybrid RRF(k=60)、BGE reranker（改用 transformers cross-encoder，规避 transformers5 不兼容）、metadata 过滤。
- **修改文件**：`src/retrievers.py`、`src/rerank.py`。
- **自测结果**：reranker 相关 0.97–0.998 / 无关 ~0.001；hybrid 检索正常。

### M5 — router + tools ✅
- **已完成**：LCEL `router_prompt | llm | JsonOutputParser`(11 类意图)、6 个工具(vector/hybrid/rerank/table/figure/citation)、RunnableBranch、拒答。
- **修改文件**：`src/router.py`、`src/tools.py`。
- **如何运行**：`python -m app.cli route "问题"`
- **自测结果**：comparison 查询正确路由 + query_rewrite + sub_questions；6 工具均可调用。

### M6 — 评估 ✅
- **已完成**：50 样例(易15/中15/难10/表格5/拒答5)、预测、4 指标、JSON+MD 报告。
- **修改文件**：`src/eval_generate_testset.py`、`src/eval_run.py`、`src/eval_metrics.py`。
- **如何运行**：`bash scripts/09_eval.sh`
- **自测结果**：`data/eval/eval_report.{json,md}` 已生成（指标见上表）。

---

## 三、关键技术问题与修复

| 问题 | 修复 |
|---|---|
| Blackwell GPU 需 cu128；PyPI 默认 cu130，pytorch 源 nvidia 依赖走 nvidia.com 超时 | tuna 主索引供 nvidia-cu12 + **pin `torch==2.11.0+cu128`** |
| SOCKS 代理使 httpx(MinERU/DeepSeek) 报错 | 脚本 `unset all_proxy` + 装 socksio + config 内防御 |
| transformers 5.x 移除 `prepare_for_model`，FlagEmbedding reranker 崩溃 | rerank 改用 `AutoModelForSequenceClassification` + sigmoid |
| MinERU v2 schema 与 v1 不同 | 标准化只用 v1 扁平 `content_list.json` |
| RRF 分数尺度小导致永远拒答 | 拒答阈值按分数类型区分（rerank/cosine 用 0.25，RRF 交给 LLM 兜底） |

---

## 四、仍存在的问题

1. **表格数值类最弱**（Relevance 0.24）：表格 QA 需精确数字抽取，可加专门 table 数字校对工具。
2. **hard 多文档 Context Recall 0.43**：跨多篇综合题难全部命中 gold 文档，可增大 `DENSE_TOP_K` 或启用 router 子问题多路检索。
3. **Traceability 0.61**：LLM 偶尔轻微改写 parent_id，可加引用后处理校验/纠正。
4. **contextual_prefix 默认规则模板**（省成本）；`--llm-context` 可开启 LLM 生成。
5. LLM judge 随机性导致 Faithfulness/Relevance 轻微波动。

---

## 五、工程约束达成

- ✅ API key 只从 `api.txt` 读取，未泄漏到代码/日志/README/git（已 grep 校验）。
- ✅ MinERU 与 RAG 环境分离；均用 cu128 torch（Blackwell sm_120）。
- ✅ 所有核心链用 LCEL `|`；父切片喂 LLM、子切片做检索；BM25+向量混合检索；无证据拒答。
- ✅ 所有脚本可从项目根目录直接运行；README 覆盖 16 项。

**完整复现路径**：`scripts/00 → 01 → 03 → 04 → 02 → 05 → 06 → 07 → 08/09`（详见 `README.md`）。
