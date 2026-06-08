# 项目任务：构建 104 篇模型质量评估 PDF 的个人 RAG 知识库

你需要在 WSL Ubuntu-24.04 中，为目录 `/home/yej/work/RAG` 构建一个完整可运行的 RAG 个人知识库系统。输入 PDF 位于：

```bash
/home/yej/work/RAG/paper
```

这些 PDF 都是关于模型质量评估、蛋白质结构质量评估、CASP、EMA/MQA、interface QA、global/local QA、AlphaFold confidence、自评估和第三方评估方法的论文。

项目要求：

1. 所有 PDF 统一交给 MinERU 解析。
2. MinERU 输出 Markdown、JSON、表格、公式、图片等结构化结果。
3. 使用 BGE embedding 模型从 Hugging Face 下载到本地。
4. 使用 LangChain 新版本。
5. 所有链式流水线尽量使用 LCEL，也就是 `|` 管道语法。
6. 使用 DeepSeek 作为 LLM。
7. 需要支持结构化溯源、父子切片、向量检索、关键词检索、重排、意图识别、工具调用、拒答机制、评估脚本。
8. 注意 WSL GPU 环境：不要在 WSL 内安装 NVIDIA 显卡驱动；只检查 `nvidia-smi` 是否可用。
9. 注意 CUDA 依赖冲突：MinERU 环境和 RAG 环境建议分开，避免 PyTorch、PaddlePaddle、CUDA runtime 互相污染。
10. 最终交付一个可以命令行运行的工程，并提供 README。

---

## 一、总体架构

采用“两阶段工程”：

### 阶段 A：文档解析阶段

使用独立虚拟环境 `venv_mineru`。

输入：

```bash
/home/yej/work/RAG/paper/*.pdf
```

输出：

```bash
/home/yej/work/RAG/data/mineru_output/
```

每篇 PDF 解析后应保留：

```text
*.md
*_content_list.json
*_content_list_v2.json，如存在
*_middle.json
*_layout.pdf
*_span.pdf，如存在
images/
tables/
```

MinERU 负责：

1. 自动判断原生文本 PDF、扫描 PDF、复杂版式 PDF。
2. OCR。
3. 公式识别。
4. 表格转 Markdown 或 HTML。
5. 图表、图片裁剪。
6. 输出阅读顺序合理的 Markdown 和 JSON。

---

### 阶段 B：RAG 构建与查询阶段

使用独立虚拟环境 `venv_rag`。

RAG 系统负责：

1. 读取 MinERU 输出。
2. 清洗 Markdown。
3. 解析标题树。
4. 构建父切片和子切片。
5. 子切片用于检索。
6. 父切片用于喂给 LLM。
7. 保存完整 metadata。
8. 建立向量索引。
9. 建立 BM25 关键词索引。
10. 实现 hybrid retrieval。
11. 使用 BGE reranker 重排。
12. 使用 DeepSeek 进行回答。
13. 每个回答必须带来源。
14. 不允许没有证据时编造。
15. 提供 50 个测试样例和评估脚本。

---

## 二、推荐目录结构

在 `/home/yej/work/RAG` 下创建如下结构：

```bash
/home/yej/work/RAG
├── paper/                         # 原始 104 篇 PDF
├── data/
│   ├── mineru_output/              # MinERU 原始输出
│   ├── normalized/                 # 标准化后的文档 JSON
│   ├── chunks/
│   │   ├── parents.jsonl           # 父切片
│   │   ├── children.jsonl          # 子切片
│   │   └── chunk_debug.csv
│   ├── indexes/
│   │   ├── chroma/                 # Chroma 向量库
│   │   ├── bm25/                   # BM25 索引
│   │   └── docstore.sqlite         # parent chunk 文档库
│   └── eval/
│       ├── testset_50.jsonl
│       ├── predictions.jsonl
│       └── eval_report.json
├── models/
│   ├── bge-m3/
│   └── bge-reranker/
├── src/
│   ├── config.py
│   ├── mineru_batch.py
│   ├── normalize_mineru.py
│   ├── markdown_tree.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── build_index.py
│   ├── retrievers.py
│   ├── rerank.py
│   ├── router.py
│   ├── chains.py
│   ├── tools.py
│   ├── answer.py
│   ├── eval_generate_testset.py
│   ├── eval_run.py
│   └── eval_metrics.py
├── scripts/
│   ├── 00_check_gpu.sh
│   ├── 01_setup_mineru_env.sh
│   ├── 02_run_mineru.sh
│   ├── 03_setup_rag_env.sh
│   ├── 04_download_models.sh
│   ├── 05_normalize.sh
│   ├── 06_build_chunks.sh
│   ├── 07_build_index.sh
│   ├── 08_query.sh
│   └── 09_eval.sh
├── app/
│   └── cli.py
├── .env.example
├── requirements-rag.txt
├── README.md
└── pyproject.toml
```

---

## 三、环境设计

### 1. GPU 检查

创建：

```bash
scripts/00_check_gpu.sh
```

内容：

```bash
#!/usr/bin/env bash
set -e

echo "[CHECK] WSL GPU status"
which nvidia-smi || true
nvidia-smi || {
  echo "[ERROR] nvidia-smi 不可用。请在 Windows 主机安装/更新 NVIDIA 驱动，不要在 WSL Ubuntu 内安装 NVIDIA Linux 驱动。"
  exit 1
}

python3 --version || true
echo "[OK] GPU visible in WSL"
```

---

### 2. MinERU 独立环境

创建：

```bash
scripts/01_setup_mineru_env.sh
```

内容：

```bash
#!/usr/bin/env bash
set -e

cd /home/yej/work/RAG

python3 -m venv venv_mineru
source venv_mineru/bin/activate

python -m pip install --upgrade pip
pip install uv
uv pip install -U "mineru[all]"

echo "[OK] MinERU env created"
mineru --help
```

说明：

不要把 RAG 的 LangChain、BGE、reranker 都塞进这个环境。MinERU 的依赖较重，单独环境更稳。

---

### 3. 批量运行 MinERU

创建：

```bash
scripts/02_run_mineru.sh
```

内容：

```bash
#!/usr/bin/env bash
set -e

cd /home/yej/work/RAG
source venv_mineru/bin/activate

mkdir -p data/mineru_output logs

export MINERU_MODEL_SOURCE=huggingface

mineru \
  -p /home/yej/work/RAG/paper \
  -o /home/yej/work/RAG/data/mineru_output \
  -m auto \
  -b hybrid-auto-engine \
  -l en \
  -f true \
  -t true \
  2>&1 | tee logs/mineru_batch.log

echo "[OK] MinERU parsing finished"
```

要求：

1. 如果 `hybrid-auto-engine` 因显存不足失败，自动降级到 `pipeline`。
2. 记录每个 PDF 是否成功。
3. 失败 PDF 写入 `logs/mineru_failed.txt`。
4. 不要因为单个 PDF 失败而中断全部流程。
5. 后续可把 `src/mineru_batch.py` 做成更鲁棒的 Python 批处理脚本。

---

### 4. RAG 独立环境

创建：

```bash
scripts/03_setup_rag_env.sh
```

内容：

```bash
#!/usr/bin/env bash
set -e

cd /home/yej/work/RAG

python3 -m venv venv_rag
source venv_rag/bin/activate

python -m pip install --upgrade pip

pip install -U \
  langchain \
  langchain-core \
  langchain-community \
  langchain-openai \
  langchain-chroma \
  chromadb \
  sentence-transformers \
  transformers \
  accelerate \
  torch \
  FlagEmbedding \
  rank-bm25 \
  pydantic \
  pydantic-settings \
  python-dotenv \
  tiktoken \
  rich \
  typer \
  pandas \
  numpy \
  tqdm \
  jsonlines \
  scikit-learn \
  ragas \
  datasets

python - <<'PY'
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu:", torch.cuda.get_device_name(0))
PY

echo "[OK] RAG env created"
```

---

## 四、模型下载

使用 BGE-M3 作为默认 embedding 模型，因为它适合中文提问、英文论文、多语言检索和长文本检索。

创建：

```bash
scripts/04_download_models.sh
```

内容：

```bash
#!/usr/bin/env bash
set -e

cd /home/yej/work/RAG
source venv_rag/bin/activate

mkdir -p models

python - <<'PY'
from sentence_transformers import SentenceTransformer
from FlagEmbedding import FlagReranker
from pathlib import Path

base = Path("/home/yej/work/RAG/models")
base.mkdir(exist_ok=True, parents=True)

print("[DOWNLOAD] BAAI/bge-m3")
emb = SentenceTransformer("BAAI/bge-m3", cache_folder=str(base))
print("[OK] embedding model loaded")

print("[DOWNLOAD] BAAI/bge-reranker-v2-m3")
reranker = FlagReranker("BAAI/bge-reranker-v2-m3", cache_dir=str(base), use_fp16=True)
print("[OK] reranker model loaded")
PY
```

---

## 五、配置文件

创建 `.env.example`：

```bash
DEEPSEEK_API_KEY=your_deepseek_api_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash

RAG_ROOT=/home/yej/work/RAG
PDF_DIR=/home/yej/work/RAG/paper
MINERU_OUTPUT_DIR=/home/yej/work/RAG/data/mineru_output
NORMALIZED_DIR=/home/yej/work/RAG/data/normalized
CHROMA_DIR=/home/yej/work/RAG/data/indexes/chroma
DOCSTORE_PATH=/home/yej/work/RAG/data/indexes/docstore.sqlite

EMBED_MODEL=BAAI/bge-m3
RERANK_MODEL=BAAI/bge-reranker-v2-m3

CHILD_CHUNK_TOKENS=200
PARENT_CHUNK_TOKENS=1000
CHUNK_OVERLAP_TOKENS=40

DENSE_TOP_K=40
BM25_TOP_K=40
RERANK_TOP_K=12
FINAL_CONTEXT_TOP_K=6

MIN_SCORE_THRESHOLD=0.25
```

创建 `src/config.py`，使用 `pydantic-settings` 读取配置。

---

## 六、MinERU 输出标准化

实现：

```bash
src/normalize_mineru.py
```

目标：

把每篇 PDF 的 MinERU 输出统一转成标准 JSONL，每个 block 一行。

输出：

```bash
data/normalized/documents.jsonl
```

每行结构：

```json
{
  "doc_id": "paper_stem",
  "source_pdf": "/home/yej/work/RAG/paper/xxx.pdf",
  "mineru_dir": "/home/yej/work/RAG/data/mineru_output/xxx",
  "title": "paper title if available",
  "block_id": "doc_id_page_block_index",
  "page": 12,
  "bbox": [0, 0, 1000, 1000],
  "type": "text|title|table|image|chart|equation|list|code",
  "text": "block text or markdown table",
  "html": "optional table html",
  "image_path": "optional image path",
  "section_path": ["Methods", "Model quality assessment", "Metrics"],
  "raw": {}
}
```

处理逻辑：

1. 优先读取 `*_content_list.json` 或 `*_content_list_v2.json`。
2. 如果没有 content list，则读取 `*.md`。
3. 如果有 `*_middle.json`，尽量提取 page、bbox、block type。
4. 表格保留 Markdown 表格文本。
5. 公式保留 LaTeX。
6. 图片、chart 保留 `image_path` 和 caption。
7. header/footer/page number 不直接丢弃，先标记 `is_noise=true`，后续索引时默认不进入 embedding，但可用于调试。
8. 每个 block 必须有 `source_pdf`、`page`、`block_id`。

---

## 七、Markdown 标题树解析

实现：

```bash
src/markdown_tree.py
```

目标：

从 MinERU 的 Markdown 或 content list 中恢复论文结构。

需要识别：

```markdown
# Title
## Abstract
## Introduction
## Methods
### Global quality assessment
### Local quality assessment
## Results
## Discussion
## References
```

输出每个 block 的：

```json
"section_path": ["Methods", "Global quality assessment"]
```

注意：

1. 如果 MinERU 标题层级不稳定，要实现 fallback。
2. fallback 规则：字体标题、编号标题、全大写标题、常见论文标题名。
3. 对 References 之后的内容默认 `section_type="references"`，可以不进入主检索，或者降低权重。
4. 对表格和图表 caption 继承最近的 section path。

---

## 八、父子切片策略

实现：

```bash
src/chunking.py
```

采用 parent-child chunking。

### 父切片 parent chunk

用于喂给 LLM。

大小：

```text
约 1000 tokens
overlap 100 tokens
```

生成依据：

1. 优先按 Markdown 标题树分段。
2. 同一个 section 下合并连续 block。
3. 父切片不能跨 PDF。
4. 尽量不跨一级标题。
5. 表格单独作为 parent chunk，或者与表格标题、表格注释合并。
6. 图表单独作为 parent chunk，保留 caption、图片路径、page、bbox。
7. 每个 parent chunk 保存 `parent_id`。

parent chunk 结构：

```json
{
  "parent_id": "doc_id_p0001",
  "doc_id": "paper_stem",
  "source_pdf": "/home/yej/work/RAG/paper/xxx.pdf",
  "title": "paper title",
  "section_path": ["Methods", "Scoring metrics"],
  "page_start": 3,
  "page_end": 4,
  "block_ids": ["..."],
  "content": "完整父切片内容",
  "content_type": "text|table|figure|mixed",
  "source_path": "xxx.pdf > Methods > Scoring metrics > pp.3-4"
}
```

### 子切片 child chunk

用于 embedding 检索。

大小：

```text
约 200 tokens
overlap 40 tokens
```

每个 child chunk 继承 parent metadata。

child chunk 结构：

```json
{
  "child_id": "doc_id_p0001_c0001",
  "parent_id": "doc_id_p0001",
  "doc_id": "paper_stem",
  "source_pdf": "/home/yej/work/RAG/paper/xxx.pdf",
  "title": "paper title",
  "section_path": ["Methods", "Scoring metrics"],
  "page_start": 3,
  "page_end": 4,
  "content": "子切片内容",
  "contextual_prefix": "This chunk is from paper xxx, section Methods > Scoring metrics, pages 3-4. It discusses ...",
  "embedding_text": "contextual_prefix + content",
  "source_path": "xxx.pdf > Methods > Scoring metrics > pp.3-4"
}
```

### contextual prefix

使用轻量 LLM 给每个 parent chunk 生成一句上下文说明，然后继承到 child chunk。

要求：

1. 不要总结过长。
2. 不要引入原文没有的信息。
3. 只说明这个 chunk 属于哪篇论文、哪个章节、主要讨论什么。
4. 如果 LLM 失败，则用规则模板生成。

示例：

```text
This chunk comes from the Methods section of the paper DeepUMQA-X and describes how model quality scores are computed from structural and sequence-derived features.
```

---

## 九、索引设计

实现：

```bash
src/build_index.py
```

### 1. 向量索引

使用 Chroma。

索引内容：

```text
child_chunk.embedding_text
```

metadata：

```json
{
  "child_id": "...",
  "parent_id": "...",
  "doc_id": "...",
  "source_pdf": "...",
  "title": "...",
  "section_path": "...",
  "page_start": 3,
  "page_end": 4,
  "content_type": "text|table|figure|mixed",
  "source_path": "..."
}
```

### 2. BM25 索引

使用 `rank-bm25`。

索引内容：

```text
child_chunk.content
```

持久化：

```bash
data/indexes/bm25/bm25.pkl
data/indexes/bm25/child_ids.json
```

### 3. Docstore

使用 SQLite 保存 parent chunks。

表：

```sql
CREATE TABLE parent_chunks (
  parent_id TEXT PRIMARY KEY,
  doc_id TEXT,
  source_pdf TEXT,
  title TEXT,
  section_path TEXT,
  page_start INTEGER,
  page_end INTEGER,
  content_type TEXT,
  content TEXT,
  source_path TEXT
);
```

检索时：

1. 先召回 child chunks。
2. 根据 child 的 `parent_id` 找 parent chunk。
3. 去重。
4. 重排。
5. 把 parent chunk 喂给 LLM。

---

## 十、检索器设计

实现：

```bash
src/retrievers.py
```

需要实现：

### 1. dense retriever

输入问题，返回 top-k child chunks。

### 2. bm25 retriever

输入问题，返回 top-k child chunks。

### 3. hybrid retriever

融合 dense 和 BM25。

推荐使用 RRF：

```python
score = sum(1 / (k + rank_i))
```

其中 `k=60`。

### 4. parent replacement

把召回到的 child chunks 替换成 parent chunks。

### 5. metadata filter

支持：

```python
doc_id
paper_title
section
content_type
page_range
```

例如：

```text
只查 CASP16
只查表格
只查 Methods
只查 interface QA
```

---

## 十一、重排设计

实现：

```bash
src/rerank.py
```

使用 BGE reranker。

流程：

1. hybrid retrieval 先召回 top 40。
2. parent replacement 后得到候选 parent chunks。
3. 对问题和 parent chunk content 做 rerank。
4. 取 top 6 作为最终上下文。

注意：

1. 如果 parent 太长，可以用 parent 的前 1200 tokens 加 section_path、title、page 信息参与 rerank。
2. 对 table chunk，保留完整表格，不要截断表头。
3. rerank 结果要返回 score，用于拒答判断。

---

## 十二、意图识别 router

实现：

```bash
src/router.py
```

用 DeepSeek + JSON 输出判断 query 类型。

类别：

```python
ROUTE_TYPES = [
  "chat",
  "concept",
  "simple_fact",
  "comparison",
  "multi_doc_synthesis",
  "table_numeric",
  "figure_chart",
  "method_analysis",
  "metric_lookup",
  "citation_trace",
  "unknown_or_no_evidence"
]
```

router 输出 JSON：

```json
{
  "route": "comparison",
  "difficulty": "medium|hard",
  "need_retrieval": true,
  "need_bm25": true,
  "need_rerank": true,
  "need_table_tool": false,
  "need_figure_tool": false,
  "query_rewrite": "standardized search query",
  "sub_questions": [
    "sub question 1",
    "sub question 2"
  ],
  "expected_sources": "single_doc|multi_doc|table|figure|unknown"
}
```

必须使用 LangChain LCEL：

```python
router_chain = router_prompt | llm | json_parser
```

---

## 十三、工具链设计

实现：

```bash
src/tools.py
```

至少提供以下工具：

### 1. vector_search_tool

输入：

```json
{"query": "...", "top_k": 20}
```

输出：child + parent source metadata。

### 2. hybrid_search_tool

输入：

```json
{"query": "...", "dense_top_k": 40, "bm25_top_k": 40}
```

输出：RRF 融合结果。

### 3. rerank_tool

输入：

```json
{"query": "...", "candidate_parent_ids": ["..."]}
```

输出：重排后的 parent chunks。

### 4. table_search_tool

只检索 `content_type=table|mixed`。

### 5. figure_search_tool

只检索 `content_type=figure|chart|image`。

### 6. citation_lookup_tool

根据 `doc_id/page/section/parent_id` 返回原文块。

---

## 十四、回答链设计

实现：

```bash
src/chains.py
```

要求所有核心链使用 LCEL `|`。

### 1. 基础 RAG 链

```python
rag_chain = (
    {
        "question": RunnablePassthrough(),
        "contexts": retriever_runnable,
    }
    | answer_prompt
    | llm
    | output_parser
)
```

### 2. router + branch

使用 `RunnableBranch`。

逻辑：

```text
chat -> 直接回答，不查库
concept -> 检索 top 6，简洁解释
simple_fact -> hybrid + rerank，短回答 + 来源
comparison -> query rewrite + 多路检索 + rerank + 对比表格
multi_doc_synthesis -> 子问题拆解 + 多文档检索 + synthesis
table_numeric -> table_search + 数字核对 + 来源
figure_chart -> figure_search + caption/context 解释 + 图片路径
unknown_or_no_evidence -> 拒答
```

### 3. Answer prompt

回答必须遵循：

1. 只根据给定上下文回答。
2. 如果上下文不足，明确说“当前知识库中没有足够证据”。
3. 每个关键结论后给出来源。
4. 来源格式：

```text
[来源: paper_name.pdf | section_path | pp.3-4 | parent_id]
```

5. 不要编造 DOI、作者、年份、指标数值。
6. 对数字和表格必须逐项引用来源。
7. 如果多个论文观点冲突，要指出冲突来源。

---

## 十五、DeepSeek 配置

使用 `langchain-openai` 的 `ChatOpenAI` 接入 DeepSeek。

实现：

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    temperature=0.0,
)
```

对于 router，设置 temperature 0。

对于最终回答，设置 temperature 0.1 或 0.2。

---

## 十六、命令行入口

实现：

```bash
app/cli.py
```

使用 Typer。

支持：

```bash
python -m app.cli normalize
python -m app.cli chunk
python -m app.cli build-index
python -m app.cli ask "DeepUMQA-X 和 GraphCPLMQA 的区别是什么？"
python -m app.cli eval
```

示例：

```bash
source venv_rag/bin/activate
python -m app.cli ask "CASP16 中 global EMA 的主要评价指标有哪些？"
```

输出：

```text
回答：
...

来源：
1. ...
2. ...
3. ...
```

---

## 十七、完整流水线脚本

创建：

```bash
scripts/05_normalize.sh
```

```bash
#!/usr/bin/env bash
set -e
cd /home/yej/work/RAG
source venv_rag/bin/activate
python -m src.normalize_mineru
```

创建：

```bash
scripts/06_build_chunks.sh
```

```bash
#!/usr/bin/env bash
set -e
cd /home/yej/work/RAG
source venv_rag/bin/activate
python -m src.chunking
```

创建：

```bash
scripts/07_build_index.sh
```

```bash
#!/usr/bin/env bash
set -e
cd /home/yej/work/RAG
source venv_rag/bin/activate
python -m src.build_index
```

创建：

```bash
scripts/08_query.sh
```

```bash
#!/usr/bin/env bash
set -e
cd /home/yej/work/RAG
source venv_rag/bin/activate
python -m app.cli ask "$*"
```

创建：

```bash
scripts/09_eval.sh
```

```bash
#!/usr/bin/env bash
set -e
cd /home/yej/work/RAG
source venv_rag/bin/activate
python -m src.eval_run
python -m src.eval_metrics
```

---

## 十八、评估集设计

实现：

```bash
src/eval_generate_testset.py
```

生成：

```bash
data/eval/testset_50.jsonl
```

样本分布：

```text
低难度 15 个
中难度 15 个
高难度 10 个
表格与数字 5 个
拒绝回答 5 个
```

每条样本结构：

```json
{
  "id": "easy_001",
  "difficulty": "easy",
  "type": "simple_fact",
  "question": "DeepUMQA-X 的主要输入特征有哪些？",
  "reference_answer": "人工校对或 LLM 初稿后人工确认",
  "gold_sources": [
    {
      "doc_id": "...",
      "source_pdf": "...",
      "page_start": 3,
      "page_end": 4,
      "section_path": ["Methods"]
    }
  ],
  "should_answer": true
}
```

拒答样本：

```json
{
  "id": "reject_001",
  "difficulty": "reject",
  "type": "no_evidence",
  "question": "这 104 篇论文中哪篇明确证明了 MViewEMA 可以评估蛋白质-配体复合物？",
  "reference_answer": "如果知识库没有证据，应拒绝回答。",
  "gold_sources": [],
  "should_answer": false
}
```

---

## 十九、评估指标

实现：

```bash
src/eval_metrics.py
```

需要计算：

### 1. Faithfulness

判断回答中的关键 claim 是否被检索上下文支持。

输出 0 到 1。

### 2. Answer Relevance

判断回答是否直接回答用户问题。

输出 0 到 1。

### 3. Context Recall

判断 gold_sources 是否被检索出来。

计算：

```text
命中的 gold source 数 / gold source 总数
```

可以按以下层级宽松匹配：

```text
doc_id 命中
doc_id + page overlap 命中
doc_id + section_path 命中
parent_id 精确命中
```

### 4. Traceability Match

判断最终答案引用的来源是否真实存在，并且是否对应回答内容。

计算：

```text
有效引用数 / 总引用数
```

无来源回答直接扣分。

拒答题：

1. 如果系统拒答，得分高。
2. 如果系统编造答案，Faithfulness 和 Traceability 记 0。

输出：

```bash
data/eval/eval_report.json
```

同时输出 Markdown 表格：

```bash
data/eval/eval_report.md
```

---

## 二十、验收标准

Claude Code 完成后，必须满足：

### 1. 环境验收

```bash
bash scripts/00_check_gpu.sh
bash scripts/01_setup_mineru_env.sh
bash scripts/03_setup_rag_env.sh
```

均可运行。

### 2. 文档解析验收

```bash
bash scripts/02_run_mineru.sh
```

完成后：

```bash
data/mineru_output/
```

中应有 104 篇 PDF 对应输出。失败文件需要记录。

### 3. 结构化验收

```bash
bash scripts/05_normalize.sh
bash scripts/06_build_chunks.sh
```

完成后必须生成：

```bash
data/normalized/documents.jsonl
data/chunks/parents.jsonl
data/chunks/children.jsonl
data/chunks/chunk_debug.csv
```

### 4. 索引验收

```bash
bash scripts/07_build_index.sh
```

完成后必须生成：

```bash
data/indexes/chroma/
data/indexes/bm25/
data/indexes/docstore.sqlite
```

### 5. 查询验收

以下问题必须能回答，并且带来源：

```bash
bash scripts/08_query.sh "CASP 中 EMA/MQA 常用的 global 指标有哪些？"
bash scripts/08_query.sh "DeepUMQA 和 DeepUMQA-X 的区别是什么？"
bash scripts/08_query.sh "哪些方法属于 single-model QA，哪些属于 consensus QA？"
bash scripts/08_query.sh "DockQ、QS-score 和 TM-score 分别适合评价什么对象？"
bash scripts/08_query.sh "如果知识库没有证据，系统应该如何回答？"
```

### 6. 评估验收

```bash
bash scripts/09_eval.sh
```

必须输出：

```bash
data/eval/predictions.jsonl
data/eval/eval_report.json
data/eval/eval_report.md
```

---

## 二十一、实现优先级

请按以下顺序实现，不要一开始就做复杂 Agent：

### Milestone 1：离线解析

1. MinERU 环境。
2. 批量 PDF 解析。
3. 失败日志。
4. 输出检查。

### Milestone 2：标准化与切片

1. 读取 Markdown 和 content list。
2. 标题树解析。
3. parent chunk。
4. child chunk。
5. metadata 继承。

### Milestone 3：基础 RAG

1. BGE embedding。
2. Chroma index。
3. parent replacement。
4. DeepSeek answer chain。
5. 来源引用。

### Milestone 4：增强检索

1. BM25。
2. hybrid retrieval。
3. BGE reranker。
4. query rewrite。
5. 多文档对比。

### Milestone 5：router 与 tools

1. router。
2. RunnableBranch。
3. table_search。
4. figure_search。
5. citation_lookup。

### Milestone 6：评估

1. 50 个测试样本。
2. 自动跑预测。
3. Faithfulness。
4. Answer Relevance。
5. Context Recall。
6. Traceability Match。

---

## 二十二、重要工程约束

1. 不要把 API key 写入代码。
2. 不要在 WSL Ubuntu 里安装 NVIDIA Linux 驱动。
3. 不要让单个 PDF 解析失败导致整个流程中断。
4. 不要丢失 page、source_pdf、section_path、parent_id、child_id。
5. 不要只做向量检索，必须有 BM25 或关键词检索。
6. 不要把 child chunk 直接喂给 LLM，最终上下文必须替换成 parent chunk。
7. 不要在没有证据时回答。
8. 不要让 References 大量污染检索结果。
9. 表格和图表必须保留特殊 content_type。
10. 所有核心 LangChain 链尽量用 `|` 构建。
11. 所有脚本需要能从 `/home/yej/work/RAG` 直接运行。
12. README 必须写清楚从零开始怎么跑完整流程。

---

## 二十三、README 必须包含

README 至少包含：

```text
1. 项目目标
2. 目录结构
3. WSL GPU 检查
4. MinERU 环境安装
5. RAG 环境安装
6. 模型下载
7. PDF 批量解析
8. 文档标准化
9. 切片
10. 建索引
11. 查询示例
12. 评估方法
13. 常见错误
14. CUDA / PyTorch / Paddle / WSL 注意事项
15. 如何添加新 PDF
16. 如何重建索引
```

---

## 二十四、最终交付

最终请交付：

1. 完整代码。
2. 所有 shell 脚本。
3. `.env.example`。
4. `requirements-rag.txt`。
5. `README.md`。
6. 可运行的 CLI。
7. 可复现的评估报告。
8. 至少 5 个示例查询结果。
9. 失败 PDF 日志。
10. chunk debug 文件，方便人工检查切片质量。
