# Pipeline.md — 蛋白质模型质量评估 RAG 知识库 · 端到端设计与运行流程

> 本文件是整个工程的**权威流程说明书**，逐阶段记录设计意图、脚本/模块映射、输入输出、数据结构、关键参数与函数位置，目的是便于日后**分析、调参、删改、扩展**。
>
> - 项目根目录：`/home/yej/work/RAG`
> - 运行环境：WSL Ubuntu-24.04，RTX 5060 Laptop（8GB，Blackwell `sm_120`），driver 573.24 / CUDA 12.8
> - 语料：`paper/` 下 **104 篇** PDF（蛋白质结构/复合物模型质量评估 EMA/MQA/QA、CASP、AlphaFold confidence、interface QA 等）
> - 配套文档：`AGENT.md`（原始任务规格）、`README.md`（用户手册）、`REPORT.md`（里程碑交付报告）、`examples/sample_queries.md`（验收查询）
> - 当前落地规模（实测）：104 docs → 17,428 blocks → **3,939 parents / 13,124 children**；评估 50 题已跑通

---

## 0. 总体设计哲学（先读这一节再改代码）

| 原则 | 落地方式 | 涉及位置 |
|---|---|---|
| **两阶段、双环境隔离** | 解析阶段 `venv_mineru`（重依赖 MinERU+torch），RAG 阶段 `venv_rag`（LangChain+BGE+torch），互不污染 | `scripts/01` vs `scripts/03` |
| **密钥零泄漏** | DeepSeek key 只从 `api.txt` 读取，任何打印走 `mask_secret()`，不入代码/日志/git | `src/config.py` |
| **父子切片** | 子切片（~200 tok）做检索召回，父切片（~1000 tok）喂 LLM；child 命中后替换为 parent | `src/chunking.py` + `src/retrievers.py:parent_replace` |
| **混合检索 + 重排** | dense(Chroma) + BM25 → RRF 融合 → BGE reranker → top-N | `src/retrievers.py` + `src/rerank.py` |
| **强制溯源 + 拒答** | 每个结论带 `[来源: pdf | section | pp | parent_id]`；无证据/低分则拒答 | `src/chains.py` + `src/answer.py` |
| **核心链全 LCEL** | 所有链用 `prompt | llm | parser` 的 `|` 管道构建 | `chains.py` / `router.py` / `chunking.py` / `eval_metrics.py` |
| **鲁棒性** | 单篇 PDF 失败不中断；幂等跳过；backend 降级；解析失败写日志 | `src/mineru_batch.py` |
| **可复现评估** | 50 题固定测试集 + 4 指标（2 规则 + 2 LLM judge） | `src/eval_*.py` |

数据从 PDF 到答案的总链路：

```
paper/*.pdf
  │  [阶段A 解析]  venv_mineru
  ▼
data/mineru_output/<stem>/auto/{*.md, *_content_list.json, *_middle.json, images/, ...}
  │  [normalize]   src/normalize_mineru.py + markdown_tree.py
  ▼
data/normalized/documents.jsonl          (每个 block 一行, 17428 行)
  │  [chunk]       src/chunking.py
  ▼
data/chunks/{parents.jsonl(3939), children.jsonl(13124), chunk_debug.csv}
  │  [build-index] src/build_index.py + embedding.py
  ▼
data/indexes/{chroma/(child向量), bm25/(child关键词), docstore.sqlite(parent全文)}
  │  [query]       router → retrievers → rerank → answer chain (DeepSeek)
  ▼
【回答】 + 【来源列表】     (CLI: app/cli.py ask)
  │  [eval]        src/eval_generate_testset → eval_run → eval_metrics
  ▼
data/eval/{testset_50.jsonl, predictions.jsonl, eval_report.{json,md}}
```

---

## 1. 目录结构（实际落地）

```
RAG/
├── paper/                          # 原始 104 篇 PDF（输入）
├── api.txt                         # DeepSeek 凭据：API_KEY / BASE_URL / model（git 忽略，勿提交）
├── .env / .env.example             # 路径与超参覆盖（复制 example 为 .env）
├── AGENT.md  README.md  REPORT.md  Pipeline.md
├── requirements-rag.txt  requirements-mineru.txt
│
├── venv_mineru/   venv_rag/        # 两个独立虚拟环境（git 忽略）
├── models/
│   ├── bge-m3/                     # embedding 权重（本地优先）
│   └── bge-reranker/               # rerank 权重（bge-reranker-v2-m3）
│
├── data/
│   ├── mineru_output/<stem>/auto/  # MinERU 原始输出（见 §3.3）
│   ├── normalized/documents.jsonl  # 标准化 block（每行一个 block）
│   ├── chunks/
│   │   ├── parents.jsonl           # 父切片（喂 LLM）
│   │   ├── children.jsonl          # 子切片（做检索）
│   │   └── chunk_debug.csv         # 人工检查切片质量
│   ├── indexes/
│   │   ├── chroma/                 # Chroma 向量库（child.embedding_text）
│   │   ├── bm25/{bm25.pkl, child_ids.json}   # BM25（child.content）
│   │   └── docstore.sqlite         # parent_chunks 表（parent 全文）
│   └── eval/{testset_50.jsonl, predictions.jsonl, eval_report.{json,md}}
│
├── src/                            # 全部 RAG 逻辑（17 个模块，见 §6）
│   ├── config.py                   # 中央配置 + DeepSeek LLM 工厂
│   ├── mineru_batch.py             # 阶段A 鲁棒批处理（stdlib-only）
│   ├── normalize_mineru.py         # MinERU → documents.jsonl
│   ├── markdown_tree.py            # 标题树 / section_path
│   ├── chunking.py                 # 父子切片 + contextual_prefix
│   ├── embedding.py                # BGE-M3 Embeddings 封装
│   ├── build_index.py              # 建 Chroma + BM25 + docstore
│   ├── retrievers.py               # dense/bm25/hybrid/parent_replace/filter
│   ├── rerank.py                   # BGE reranker（transformers cross-encoder）
│   ├── router.py                   # 意图路由（11 类）+ routed_answer
│   ├── tools.py                    # 6 个检索工具（LangChain tools）
│   ├── chains.py                   # LCEL 回答链 + 上下文渲染
│   ├── answer.py                   # 回答编排（检索→重排→拒答→回答）
│   ├── eval_generate_testset.py    # 生成 50 题
│   ├── eval_run.py                 # 跑预测
│   └── eval_metrics.py             # 4 指标 + 报告
│
├── app/cli.py                      # Typer CLI 入口
├── scripts/00..09 *.sh             # 10 个流水线脚本
├── logs/                           # 解析/构建/评估日志 + mineru_status.csv
└── examples/sample_queries.md      # 5 个验收查询结果
```

---

## 2. 环境与依赖

### 2.1 双虚拟环境
- **`venv_mineru`**（`scripts/01_setup_mineru_env.sh`）：`mineru[all]` 3.x + `torch==2.11.0+cu128` + `torchvision==0.26.0+cu128`。MinERU 依赖重，单独环境。
- **`venv_rag`**（`scripts/03_setup_rag_env.sh`）：先装 `torch==2.11.0+cu128`，再装 `requirements-rag.txt`。

### 2.2 关键依赖（`requirements-rag.txt`）
- LangChain v1.x：`langchain>=1.0,<2`、`langchain-core`、`langchain-community`、`langchain-openai`、`langchain-chroma`
- 检索：`chromadb>=0.5`、`rank-bm25>=0.2.2`
- 模型：`sentence-transformers>=3.0`、`FlagEmbedding>=1.3`、`transformers>=4.44`、`accelerate`
- 工具：`pydantic-settings`、`tiktoken`、`typer`、`rich`、`pandas`、`scikit-learn`
- `ragas`/`datasets` 被注释掉（项目自带轻量指标实现，不依赖 ragas）

### 2.3 CUDA / WSL 注意（改环境前必读）
- GPU 是 **Blackwell sm_120**，**必须 cu128**；CUDA13 版 torch 会因驱动过旧失败。
- 安装策略：tuna 作主索引提供 `nvidia-*-cu12` 依赖，`download.pytorch.org/whl/cu128` 作 extra 提供 `+cu128` torch，并 **pin `torch==2.11.0+cu128`**（`--index-strategy unsafe-best-match`）。
- **不在 WSL 内装 NVIDIA Linux 驱动**；驱动在 Windows 主机更新，WSL 通过 `/usr/lib/wsl` 透传。
- SOCKS 代理坑：`httpx`（OpenAI/DeepSeek 客户端 + MinERU）不支持 socks。脚本统一 `unset all_proxy ALL_PROXY`，`config.get_llm()` 内再防御性移除 socks 型 `all_proxy`。

---

## 3. 阶段 A — PDF 解析（`venv_mineru`）

### 3.1 脚本与入口
- `scripts/00_check_gpu.sh`：只检查 `nvidia-smi` 可用性；检测 Blackwell（`compute_cap=12.*`）时提示用 cu128。**不安装驱动**。
- `scripts/01_setup_mineru_env.sh`：建 `venv_mineru` → 装 `mineru[all]` → 用 cu128 覆盖 torch → 自检。
- `scripts/02_run_mineru.sh`：`unset all_proxy` → 激活 venv → `export MINERU_MODEL_SOURCE=huggingface` → 调 `python src/mineru_batch.py "$@"`，输出 `tee -a logs/mineru_batch.log`。

### 3.2 `src/mineru_batch.py`（鲁棒批处理，stdlib-only）
> **刻意不 import `src/config.py`**——保持 stdlib-only，避免把 RAG 依赖拖进 MinERU 环境。

环境变量（均可覆盖）：

| 变量 | 默认 | 含义 |
|---|---|---|
| `PDF_DIR` | `paper/` | 输入目录 |
| `MINERU_OUTPUT_DIR` | `data/mineru_output` | 输出目录 |
| `MINERU_METHOD` | `auto` | `-m`（auto/txt/ocr） |
| `MINERU_LANG` | `en` | `-l` |
| `MINERU_FORMULA` | `true` | `-f` 公式识别 |
| `MINERU_TABLE` | `true` | `-t` 表格识别 |
| `MINERU_BACKENDS` | `pipeline` | 逗号分隔，按序降级尝试 |
| `MINERU_DEVICE` | `""` | `-d`（""/cuda/cpu） |
| `MINERU_TIMEOUT` | `2400` | 每篇超时秒数 |

CLI 参数：`--limit N`（前 N 篇自测）、`--only SUBSTR`、`--force`（忽略已完成）、`--dry-run`。

核心鲁棒性逻辑：
- **逐篇调用** `mineru -p <pdf> -o <out> -m auto -b <backend> -l en -f true -t true`，单篇失败不中断。
- **backend 降级**：依次尝试 `BACKENDS`（默认仅 `pipeline`，8GB 显存最稳）。
  > 注意：`AGENT.md` 写的 `hybrid-auto-engine` 在 MinERU 3.x 已不存在，实际用 `pipeline`。
- **幂等**：`is_done(stem)` = 输出里同时存在 `*.md` 和 `*content_list*.json`，已完成则 `SKIP`。
- **失败记录**：`logs/mineru_failed.txt`（失败文件名）+ `logs/mineru_status.csv`（`stem,status,backend,last_rc`）+ 每篇 `logs/mineru/<stem>.<backend>.log`。
- **退出码**：仅当“全部失败”返回非零；单篇失败返回 0。

实测：**104/104 成功**（102 ok + 2 skip），`mineru_failed.txt` 为空。

### 3.3 MinERU 输出结构（每篇一个目录）
```
data/mineru_output/<stem>/auto/
├── <stem>.md                       # 阅读顺序 Markdown
├── <stem>_content_list.json        # v1 扁平 block 列表  ← normalize 主用
├── <stem>_content_list_v2.json     # v2 嵌套页/块结构    ← 不使用（schema 不同）
├── <stem>_middle.json              # 含 bbox / page / span 细节
├── <stem>_model.json               # 版面模型输出
├── <stem>_layout.pdf / _span.pdf / _origin.pdf   # 可视化调试 PDF
└── images/<hash>.jpg               # 裁剪出的图/表图片
```

---

## 4. 阶段 B — RAG 构建（`venv_rag`）

### 4.1 标准化 `src/normalize_mineru.py`（`scripts/05_normalize.sh` / `cli normalize`）

**输入**：`data/mineru_output/*/auto/*_content_list.json`（缺失则回退 `*.md`）。
**输出**：`data/normalized/documents.jsonl`，每个 block 一行。

处理流程：
1. `find_doc_dirs()`：每个 `<stem>` 目录优先取扁平 `*content_list.json`（排除 `content_list_v2`），否则取 `*.md`。
2. `normalize_one()`：
   - `_norm_type()` 把原始 type 归一为：`text/title/list/image/chart/table/equation` + 噪声类（`header/footer/page_number/...`）。`text_level` 存在判为 `title`。
   - 表格：从 `table_body/table_html/html` 取 HTML，`_strip_html()` 得正文，拼 `caption + body + footnote`；图片路径 `img_path/image_path` → 绝对路径。
   - 图/chart：拼 caption + footnote，保留 `image_path`。
   - list：合并 `list_items`。
   - `bbox`：8 元 `poly` 自动转 4 元 `bbox`。
   - `page = page_idx + 1`（转 1-based）。
   - `_is_noise()`：噪声类型、纯页码、≤2 字符碎片标 `is_noise=true`（图/表/公式永不标噪声）。
3. 标题树由 `markdown_tree.assign_section_paths()` 计算（见 §4.2），并 `get_doc_title()` 猜全文标题。

**documents.jsonl 每行字段**：
```json
{
  "doc_id": "<pdf stem>",
  "source_pdf": "/.../paper/xxx.pdf",
  "mineru_dir": "/.../mineru_output/xxx/auto",
  "title": "论文标题",
  "block_id": "<doc_id>_p0006_b0059",   // doc_id + page + block index
  "page": 6,                              // 1-based
  "bbox": [x0,y0,x1,y1],
  "type": "text|title|list|image|chart|table|equation|<noise>",
  "text": "...",
  "html": "表格 HTML（仅 table）",
  "image_path": "/.../images/<hash>.jpg（仅 image/chart/table）",
  "section_path": ["Methods","Global QA"],
  "section_type": "body|references",
  "is_noise": false,
  "raw": { ...原始 content_list item... }
}
```

### 4.2 标题树 `src/markdown_tree.py`
- `assign_section_paths(blocks)`：用栈维护 `(level,title)`，遇到更高/同级标题出栈，给每个 block 算 `section_path`；命中 `REF_TITLES`（references/bibliography/...）后所有后续 block `section_type="references"`。
- `_title_level()`：优先 `text_level`；否则 `_looks_like_heading()` fallback（编号标题 `1 / 1.2 / 1.2.3`、全大写短行、命中 `COMMON_SECTIONS`）。
- `parse_markdown_headings(md_text)`：纯 `.md` 回退路径，识别 ATX `#` 标题、合并文本行。
- `get_doc_title()`：取层级最高且最靠前的标题作为论文标题。
- **stdlib-only**，可独立 `python -m src.markdown_tree` 自测。

### 4.3 父子切片 `src/chunking.py`（`scripts/06_build_chunks.sh` / `cli chunk`）

**输入**：`documents.jsonl`；**输出**：`parents.jsonl` + `children.jsonl` + `chunk_debug.csv`。

token 计数：`tiktoken cl100k_base`，缺失时退化为按词/按字符近似（`count_tokens` / `split_tokens`）。

**父切片** `build_parents_for_doc()`：
- 跳过 `is_noise`。
- **表格 / 图 / chart 各自单独成父切片**（`emit_special`，`content_type=table|figure`，保留 `html`/`image_path`）。
- 普通文本按 section 累积到 `buf`：**一级标题（`section_path[0]`）变化 → flush**；`buf` 累计 token ≥ `PARENT_CHUNK_TOKENS(1000)` 且块数>1 → flush（`carry_last=True` 实现块级 overlap，保留最后一块）。
- 标题块以 `## <title>` 形式拼入 content，保留层级。
- 父切片**不跨 PDF**（按 `doc_id` 分组处理）。
- `parent_id = <doc_id>_p0001` 递增。

**contextual_prefix** `maybe_llm_context()`：
- 默认**规则模板** `_rule_context()`：`"This chunk is from paper '<title>', section <sec>, pages a-b. It contains <kind> discussing: <前14词>"`。
- `--llm-context` 时用 DeepSeek（`ChatPromptTemplate | llm | StrOutputParser`，temp=0）生成一句话，失败回退模板。**当前默认用规则模板省成本**。

**子切片** `build_children_for_parent()`：
- 继承父全部 metadata。
- 表格/图/公式整块不拆（避免截断表头）；其余 `split_tokens(content, 200, overlap 40)` 滑窗。
- `embedding_text = contextual_prefix + "\n" + content`（**这是真正进向量库的文本**）。
- `child_id = <parent_id>_c0001`。

**parents.jsonl 字段**：`parent_id, doc_id, source_pdf, title, section_path, section_type, page_start, page_end, block_ids[], content, content_type, source_path`；表格/图额外有 `html`/`image_path`；`contextual_prefix` 由上一步填入。
**children.jsonl 字段**：`child_id, parent_id, ...(继承父), content, contextual_prefix, embedding_text, image_path`。

实测：3,939 parents / 13,124 children，0 孤儿、0 缺失 metadata。

### 4.4 建索引 `src/build_index.py`（`scripts/07_build_index.sh` / `cli build-index`）

> **默认排除 `section_type=references` 的 child** 进入向量/BM25（`--include-refs` 保留）；父切片**全部**入 docstore。

三路索引：
1. **Docstore（SQLite）** `build_docstore()`：建表 `parent_chunks(parent_id PK, doc_id, source_pdf, title, section_path, section_type, page_start, page_end, content_type, content, html, image_path, block_ids, source_path)` + `idx_doc` / `idx_ctype` 索引。每次**清空重建**。
2. **BM25** `build_bm25()`：`rank_bm25.BM25Okapi`，语料 = `_tokenize(child.content)`（`[a-z0-9]+` 小写分词）。持久化 `bm25/bm25.pkl` + `bm25/child_ids.json`。
3. **Chroma 向量库** `build_chroma()`：`langchain_chroma.Chroma`，collection=`rag_children`，`hnsw:space=cosine`；index 文本 = `child.embedding_text`，metadata = `_child_metadata()`（仅标量，`section_path` 用 `" > "` join）；按 256 一批 `add_documents`。每次 `rmtree` 重建。
   - embedding 由 `src/embedding.py:get_embedder()` 提供。

### 4.5 Embedding `src/embedding.py`
- `BGEEmbeddings`（实现 `langchain_core.embeddings.Embeddings`）：`SentenceTransformer`，`normalize_embeddings=True`（→ cosine）。
- `resolve_model_path()`：本地 `models/bge-m3` 存在就用本地，否则在线 `BAAI/bge-m3`。
- device 由 `settings.device()` 决定（`FORCE_CPU=1` 或无 CUDA → cpu）。
- 进程内单例 `get_embedder()`，避免重复加载。

---

## 5. 查询时流程（核心问答链路）

入口：`scripts/08_query.sh "问题"` → `app/cli.py ask` → `src/answer.py:answer_question()`。
（`cli route "问题"` 单独走 `src/router.py:route_query` 看路由 JSON。）

### 5.1 标准链路 `answer_question()`（`src/answer.py`）

```
question (+ filters)
  │
  ▼ retrieve_parents()
  ├─ 1) 召回 child:  hybrid_search()（失败回退 dense_search()）
  ├─ 2) parent_replace(child_hits, max_parents=RERANK_TOP_K=12)   # child→去重 parent，取全文
  ├─ 3) rerank(question, parents, top_n=FINAL_CONTEXT_TOP_K=6)    # BGE reranker（可 --no-rerank）
  │      → score_type ∈ {rerank, dense, rrf}
  ▼
拒答门控 _should_refuse():
  ├─ parents 为空 → 拒答
  ├─ score_type=rerank/dense → 最高分 < MIN_SCORE_THRESHOLD(0.25) → 拒答
  └─ score_type=rrf（尺度小 ~1/61）→ 不按阈值，交给 LLM 兜底
  │
  ▼ 未拒答:
format_contexts(parents)           # 渲染带 [来源i: pdf|section|pp|parent_id] 标签
  │
  ▼ build_answer_chain(): answer_prompt | llm | StrOutputParser   (DeepSeek, temp=ANSWER_TEMPERATURE=0.1)
  ▼
{answer, refused, best_score, score_type, sources[], parents[]}
```

返回的 `sources[]` 每项：`rank, pdf, section_path, pages, parent_id, content_type, source_path, score`。

### 5.2 检索器 `src/retrievers.py`（类 `Retrieval`，单例 `get_retrieval()`）
全部懒加载（embedder / Chroma / bm25 pickle / children map / sqlite conn）。

| 方法 | 行为 |
|---|---|
| `dense_search(q,k,filters)` | Chroma `similarity_search_with_score`；`score = 1 - cosine_distance`；有 filter 时多取 3×再后过滤 |
| `bm25_search(q,k,filters)` | `BM25Okapi.get_scores(tokenize(q))` 排序，从 `children.jsonl` 取 meta |
| `hybrid_search()` | **RRF 融合**：`rrf += 1/(RRF_K(60)+rank)`，跨 dense+bm25 累加，按 `rrf` 排序 |
| `parent_replace(child_hits, max_parents)` | child→parent 去重（保留最高分），从 docstore 取父全文，按 `retrieval_score` 排序截断 |
| `get_parent(pid)` | 从 `docstore.sqlite` 读单个 parent（`section_path`/`block_ids` 反序列化 JSON） |

**过滤**（`build_where` + `_post_filter`）：
- Chroma `where`（向量库侧）：`doc_id`、`content_type`（支持 `$in` 列表）。
- 后过滤（Python 侧）：`section`（子串）、`paper_title/doc_title`（子串）、`page_range`（区间重叠）、`exclude_refs`。

### 5.3 重排 `src/rerank.py`（类 `Reranker`，单例 `get_reranker()`）
- **改用 `transformers.AutoModelForSequenceClassification` cross-encoder**（不用 FlagEmbedding，规避 transformers≥5 移除 `prepare_for_model` 的崩溃）。
- 输入文本 `_rerank_text()`：`"Title: .. | Section: .. | pp.a-b\n<content>"`；普通文本截断到 `_MAX_CHARS=4800`（~1200 tok），**表格不截断**；tokenizer `max_length=512`。
- 输出 `sigmoid(logits)` → 0~1 的 `rerank_score`（供拒答阈值用）。GPU 上 fp16。
- 实测：相关 0.97–0.998 / 无关 ~0.001。

### 5.4 回答链 `src/chains.py`
- `ANSWER_SYSTEM`（铁律）：只依据上下文；证据不足必须答“当前知识库中没有足够证据回答该问题。”；每个结论标 `[来源i: ...]` 真实信息；禁编造 DOI/作者/年份/数值；冲突需分别标源；与提问同语言。
- `format_contexts(parents)`：每段前置 `[来源i: <pdf> | <section> | pp.a-b | <parent_id>]`；表格附 `[表格HTML]`，图附 `[图片路径]`。
- `build_answer_chain()` = `prompt | llm | StrOutputParser`（纯 LCEL）。
- `build_rag_chain(retrieve_fn)` = `{question, contexts} | answer_chain`（AGENT.md 的内嵌检索写法；CLI 实际走 `answer.py` 以便一次检索同时拿答案+来源）。
- `REFUSAL_TEXT = "当前知识库中没有足够证据回答该问题。"`

### 5.5 意图路由 `src/router.py`
- LCEL：`router_prompt | llm | JsonOutputParser`（temp=`ROUTER_TEMPERATURE=0.0`）。
- 11 类 `ROUTE_TYPES`：`chat, concept, simple_fact, comparison, multi_doc_synthesis, table_numeric, figure_chart, method_analysis, metric_lookup, citation_trace, unknown_or_no_evidence`。
- 输出 JSON：`route, difficulty, need_retrieval, need_bm25, need_rerank, need_table_tool, need_figure_tool, query_rewrite, sub_questions[], expected_sources`。**解析失败回退 `_DEFAULT_ROUTE`**（带 `query_rewrite=question`）。
- `routed_answer(question)`：按 route 选策略——
  - `chat`/`need_retrieval=false` → 不检索，直接闲聊链回答。
  - `table_numeric`/`need_table_tool` → `filters.content_type=[table,mixed]`。
  - `figure_chart`/`need_figure_tool` → `filters.content_type=[figure,image]`。
  - `comparison`/`multi_doc_synthesis` → 把 `sub_questions` 拼进检索 query。
  - 其余 → 直接 `answer_question(query_rewrite, ...)`。
- `build_routed_chain()`：用 `RunnableBranch` 展示按 route 分流（AGENT.md 十四.2 思路）。

### 5.6 工具 `src/tools.py`（6 个 `@tool`，供 tool calling / 调试）
`vector_search_tool`、`hybrid_search_tool`、`rerank_tool(query, candidate_parent_ids)`、`table_search_tool`（content_type=table/mixed）、`figure_search_tool`（figure/image）、`citation_lookup_tool(parent_id | doc_id/page/section)`。导出列表 `TOOLS`。

---

## 6. 配置参考 `src/config.py`（改参数只动这里 / `.env`）

`Settings`（pydantic-settings，从 `.env` + 环境变量读，`extra=ignore`）。优先级：**环境变量 > api.txt > 字段默认值**。

| 类别 | 字段（默认） | 说明 |
|---|---|---|
| 路径 | `rag_root, pdf_dir, mineru_output_dir, normalized_dir, chunks_dir, chroma_dir, bm25_dir, docstore_path, eval_dir, models_dir, api_file` | 全部基于 `/home/yej/work/RAG` |
| DeepSeek | `deepseek_api_key(None)`, `deepseek_base_url(api.deepseek.com)`, `deepseek_model(deepseek-v4-flash)` | key 默认 None，由 `api.txt` 填充 |
| 模型 | `embed_model(BAAI/bge-m3)`, `rerank_model(BAAI/bge-reranker-v2-m3)`, `force_cpu(0)` | |
| 切片 | `child_chunk_tokens(200)`, `parent_chunk_tokens(1000)`, `child_chunk_overlap(40)`, `parent_chunk_overlap(100)` | 改后需重跑 chunk + index |
| 检索 | `dense_top_k(40)`, `bm25_top_k(40)`, `rrf_k(60)`, `rerank_top_k(12)`, `final_context_top_k(6)`, `min_score_threshold(0.25)` | |
| Chroma | `chroma_collection(rag_children)` | |
| LLM 温度 | `router_temperature(0.0)`, `answer_temperature(0.1)` | |

关键方法：
- `_parse_api_file()`：解析 `api.txt`，支持 `KEY=VALUE`（别名大小写不敏感：`api_key/key/token/...`、`base_url/url/...`、`model/...`）与裸值（`http(s)://` 判 base_url，其余判 key）。**当前 api.txt：`API_KEY=`、`BASE_URL=`、`model=`**。
- `mask_secret()` / `summary()`：可安全打印（key 掩码成 `set(len=N, ****xxxx)`）。
- `get_llm(temperature)`：移除 socks `all_proxy` → 构造 `ChatOpenAI(model, api_key, base_url, temperature, timeout=120, max_retries=2)`。
- `device()`：`force_cpu` 或无 CUDA → `cpu`，否则 `cuda`。
- `ensure_dirs()`：建所有输出目录。
- 单例 `get_settings()`（`lru_cache`）。

---

## 7. 评估流程（`scripts/09_eval.sh` / `cli eval`）

### 7.1 生成测试集 `src/eval_generate_testset.py` → `data/eval/testset_50.jsonl`
- 50 题硬编码于 `ITEMS`，分布：**易15 / 中15 / 难10 / 表格5 / 拒答5**。
- 每题：`id, difficulty, type, question, reference_answer, gold_sources[{doc_id}], should_answer`。
- `gold_sources` 用 `doc_id`(=PDF stem) 标注，便于 doc 级 Context Recall。拒答题 `gold_sources=[]`、`should_answer=false`。
- 默认存在不覆盖（`--force` 覆盖）。

### 7.2 跑预测 `src/eval_run.py` → `data/eval/predictions.jsonl`
- 默认 `answer_question`（hybrid+rerank）；`--route` 用 `routed_answer`；`--limit N` 限量。
- 每条 pred：`id, question, difficulty, type, should_answer, gold_sources, answer, refused, best_score, retrieved[{doc_id,parent_id,page_*,section_path,source_path,score}]`。
- 单题异常捕获为 `refused=True` 空答，不中断。

### 7.3 指标 `src/eval_metrics.py` → `eval_report.{json,md}`

| 指标 | 类型 | 算法 |
|---|---|---|
| **Context Recall** | 规则（确定性） | 命中的 gold `doc_id` / gold 总数（gold 在 `retrieved.doc_id` 集合中） |
| **Traceability Match** | 规则 | 应答题：回答里正则 `_p\d{4}` 提取的 parent_id 中“真实存在(docstore) 且在 retrieved 内”的占比；无引用=0；拒答=0。拒答题：正确拒答=1，编造引用=0 |
| **Faithfulness** | LLM judge(0~1) | DeepSeek 判回答关键结论是否被上下文支持 |
| **Answer Relevance** | LLM judge(0~1) | DeepSeek 判回答是否切题 |

- 拒答语义识别 `_is_refusal()`：`refused=True` 或回答含“没有足够证据”。
- 拒答题特判：正确拒答 → Faithfulness/Relevance/Traceability 记 1；无证据却作答（幻觉）→ Faithfulness/Traceability=0。应答却拒答 → Faithfulness=1 但 Relevance=0。
- `--no-llm-judge` 只算两个规则指标。
- 汇总：overall + by_difficulty + per_item；另有 `reject_correct_rate`、`answerable_refusal_rate`。

### 7.4 当前评估结果（50 题，全量语料）
| 指标 | 总分 | easy | medium | hard | table | reject |
|---|---|---|---|---|---|---|
| Faithfulness | **0.916** | 0.99 | 0.887 | 0.965 | 0.80 | 0.80 |
| Answer Relevance | **0.862** | 1.00 | 0.927 | 0.90 | 0.24 | 0.80 |
| Context Recall | **0.720** | 0.833 | 0.711 | 0.425 | 1.00 | – |
| Traceability Match | **0.610** | 0.733 | 0.60 | 0.45 | 0.40 | 0.80 |

拒答正确率 0.80；可答误拒率 0.111。（LLM judge 有 ±0.05 随机波动；Context Recall 确定性。）

---

## 8. 完整运行顺序（从零复现）

```bash
# 阶段A（venv_mineru）
bash scripts/00_check_gpu.sh
bash scripts/01_setup_mineru_env.sh
bash scripts/02_run_mineru.sh --limit 3      # 先自测
bash scripts/02_run_mineru.sh                # 全量 104 篇（幂等）

# 阶段B（venv_rag）
bash scripts/03_setup_rag_env.sh
bash scripts/04_download_models.sh           # BGE-M3 + bge-reranker-v2-m3 → models/
bash scripts/05_normalize.sh                 # → documents.jsonl
bash scripts/06_build_chunks.sh              # → parents/children/chunk_debug   (+ --llm-context 可选)
bash scripts/07_build_index.sh               # → chroma + bm25 + docstore       (+ --include-refs 可选)

# 查询 & 评估
bash scripts/08_query.sh "CASP 中 EMA/MQA 常用的 global 指标有哪些？"
python -m app.cli route "DeepUMQA 和 DeepUMQA-X 的区别？"
python -m src.eval_generate_testset
bash scripts/09_eval.sh                       # 预测 + 4 指标报告
```

CLI 速查（`app/cli.py`）：`config | normalize | chunk [--llm-context] | build-index [--include-refs] | ask "Q" [--doc-id --content-type --section --no-hybrid --no-rerank --show-context] | route "Q" | eval`。

---

## 9. 已知问题与调优杠杆（改进入口）

| 问题 | 现状 | 改进杠杆 / 位置 |
|---|---|---|
| 表格数值 Relevance 低（0.24） | 表格 QA 需精确数字抽取，现仅整块召回 | 加专门 table 数字校对工具（`src/tools.py`），或对 table parent 做结构化解析 |
| hard 多文档 Context Recall 低（0.43） | 跨多篇综合题难全命中 gold | 调大 `dense_top_k`（config）、用 `--route` 启用 sub_questions 多路检索（`router.routed_answer`） |
| Traceability 0.61 | LLM 偶尔改写 parent_id | 加引用后处理校验/纠正（在 `answer.py` 回答后比对 `_PID_RE` 与 retrieved） |
| contextual_prefix 是规则模板 | 省成本 | `06_build_chunks.sh --llm-context` 开 LLM 生成（`chunking.maybe_llm_context`） |
| LLM judge 随机性 | Faithfulness/Relevance ±0.05 波动 | 多次取均值，或 `--no-llm-judge` 只看确定性指标 |
| RRF 分数无法做绝对阈值拒答 | 当前 rrf 链路靠 LLM 兜底 | 默认走 rerank 路径（rerank_score 可阈值）；见 `answer._should_refuse` |

---

## 10. 改动影响速查（删改前看这里）

| 你要改 | 需重跑 | 原因 |
|---|---|---|
| 新增 PDF 到 `paper/` | `02`(幂等只解析新)→`05`→`06`→`07` | 重建语料与索引 |
| 切片参数（`*_TOKENS`/overlap） | `06`→`07` | child/parent 变化需重切再重建索引 |
| embedding 模型 / `embedding_text` 逻辑 | `06`(若改 embedding_text)→`07` | 向量需重算 |
| 检索/重排/拒答参数（top_k、阈值、温度） | 无需重建，改 `.env`/`config.py` 即生效 | 运行时读取 |
| References 是否入索引 | `07 --include-refs` | 影响 Chroma/BM25 内容 |
| answer/router prompt（铁律、路由类别） | 无需重建 | 运行时构链 |
| 评估题目 | `eval_generate_testset --force`→`09` | 重生成测试集与报告 |

### 工程铁律（勿违反，见 `AGENT.md` 二十二）
1. API key 不入代码/日志/git，只从 `api.txt` 读。 2. 不在 WSL 装 NVIDIA 驱动。 3. 单篇 PDF 失败不中断。 4. 不丢 `page/source_pdf/section_path/parent_id/child_id`。 5. 必须有 BM25 而非只向量。 6. 喂 LLM 的是 parent 非 child。 7. 无证据必须拒答。 8. References 不污染检索。 9. 表格/图保留特殊 `content_type`。 10. 核心链用 LCEL `|`。

---

## 11. 模块依赖关系（import 拓扑）

```
config.py  ← 几乎所有 RAG 模块（路径/参数/LLM 工厂）
markdown_tree.py  ← normalize_mineru.py
normalize_mineru.py  → documents.jsonl
chunking.py  → parents/children.jsonl   (config, [可选 LLM])
embedding.py  ← build_index.py, retrievers.py   (config)
build_index.py  → chroma/bm25/docstore   (embedding, config)
retrievers.py  ← tools.py, answer.py   (embedding, config, docstore, bm25, children.jsonl)
rerank.py  ← answer.py, tools.py   (embedding.resolve_model_path, config)
chains.py  ← answer.py   (config) —— LCEL answer 链 + format_contexts
answer.py  ← cli.py, router.py, eval_run.py   (retrievers, rerank, chains, config)
router.py  ← cli.py, eval_run(--route)   (answer, chains, config)
tools.py   独立工具（retrievers, rerank）
eval_generate_testset.py / eval_run.py / eval_metrics.py  → data/eval/*   (config, answer/router)
app/cli.py  → 调度上述模块

mineru_batch.py  独立（stdlib-only，venv_mineru，刻意不依赖 config）
```

---

_本文件随工程演进维护。修改代码后请同步更新对应小节（尤其 §5 查询链路、§6 配置、§9 调优杠杆）。_
