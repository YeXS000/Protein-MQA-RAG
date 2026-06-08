"""
Streamlit 前端：蛋白质模型质量评估 RAG 知识库问答。

直接复用后端 src.answer.answer_question（无需 REST 层）：
  检索(hybrid/dense) -> parent replacement -> rerank -> 拒答门控 -> DeepSeek 回答 + 来源。

运行：
  source venv_rag/bin/activate
  streamlit run app/web.py
或：
  bash scripts/10_web.sh
然后在浏览器打开 http://localhost:8501
"""

from __future__ import annotations

import sys
from pathlib import Path

# streamlit 可能从任意 cwd 启动，确保能 import 到 src 包
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="蛋白质模型质量评估 RAG 问答",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------------
# 资源预热（进程内只做一次）：加载 settings + embedder/retrieval/reranker 单例
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="首次启动：加载检索索引与 BGE 模型（可能较慢）…")
def warmup():
    from src.config import get_settings
    from src.retrievers import get_retrieval

    settings = get_settings()
    retrieval = get_retrieval()
    # 触发 embedder 加载（向量检索必需）
    try:
        retrieval.embedder()
    except Exception as e:  # 不致命：dense 检索时会再报
        st.warning(f"embedder 预热失败：{e}")
    # 触发 reranker 加载，避免首个问题卡顿（失败则首问时回退）
    try:
        from src.rerank import get_reranker

        get_reranker()
    except Exception:
        pass
    return settings


settings = warmup()


def _has_index() -> bool:
    return settings.docstore_path.exists() and settings.chroma_dir.exists()


def _has_key() -> bool:
    return bool(settings.deepseek_api_key)


# ----------------------------------------------------------------------------
# 侧边栏：检索/回答选项
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("🧬 RAG 知识库")
    st.caption("104 篇蛋白质模型质量评估论文 · 父子切片 · 混合检索 + 重排 + 拒答")

    st.subheader("检索选项")
    content_type = st.selectbox(
        "内容类型过滤", ["全部", "text", "table", "figure"], index=0,
        help="只在指定 content_type 的切片中检索",
    )
    doc_id = st.text_input("限定 doc_id（PDF 文件名 stem，可空）", value="")
    section = st.text_input("限定章节关键词（section，可空）", value="")

    use_hybrid = st.checkbox("混合检索 (dense + BM25, RRF)", value=True)
    use_rerank = st.checkbox("BGE 重排", value=True)

    with st.expander("高级参数"):
        final_k = st.slider("喂给 LLM 的上下文条数 (final_context_top_k)",
                            1, 12, int(settings.final_context_top_k))
        rerank_k = st.slider("重排候选数 (rerank_top_k)",
                             4, 40, int(settings.rerank_top_k))
        answer_temp = st.slider("回答温度 (answer_temperature)",
                                0.0, 1.0, float(settings.answer_temperature), 0.05)
        # 运行时覆盖（settings 为进程内单例，直接改属性即可生效）
        settings.final_context_top_k = int(final_k)
        settings.rerank_top_k = int(rerank_k)
        settings.answer_temperature = float(answer_temp)

    st.subheader("显示选项")
    show_context = st.checkbox("显示检索上下文", value=False)
    show_route = st.checkbox("显示意图路由（额外一次 LLM 调用）", value=False)

    st.divider()
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    with st.expander("当前配置"):
        st.code(settings.summary(), language="text")


# ----------------------------------------------------------------------------
# 渲染助手回答（来源 / 上下文 / 路由）
# ----------------------------------------------------------------------------
def render_assistant(msg: dict, show_ctx: bool, show_rt: bool) -> None:
    from src.chains import format_contexts

    refused = msg.get("refused")
    if refused:
        st.warning(msg.get("content") or "（已拒答）")
    else:
        st.markdown(msg.get("content") or "")

    st.caption(
        f"score_type={msg.get('score_type', '-')} · "
        f"best_score={msg.get('best_score', 0.0):.3f}"
        + (" · ⚠️ 拒答" if refused else "")
    )

    sources = msg.get("sources") or []
    if sources:
        with st.expander(f"📚 来源（{len(sources)}）", expanded=True):
            for s in sources:
                sec = s.get("section_path") or "(no section)"
                st.markdown(
                    f"**{s['rank']}. {s['pdf']}** &nbsp;|&nbsp; {sec} &nbsp;|&nbsp; "
                    f"pp.{s['pages']} &nbsp;|&nbsp; `{s['parent_id']}` &nbsp;|&nbsp; "
                    f"[{s['content_type']}] · score={s['score']}"
                )

    if show_ctx and msg.get("parents"):
        with st.expander("🔍 检索上下文（喂给 LLM 的父切片）", expanded=False):
            st.text(format_contexts(msg["parents"]))

    if show_rt and msg.get("route"):
        with st.expander("🧭 意图路由", expanded=False):
            st.json(msg["route"])


# ----------------------------------------------------------------------------
# 主区：聊天
# ----------------------------------------------------------------------------
st.title("蛋白质模型质量评估 · RAG 问答")

if not _has_index():
    st.error(
        "未检测到索引（data/indexes/）。请先运行：\n\n"
        "`bash scripts/05_normalize.sh && bash scripts/06_build_chunks.sh && "
        "bash scripts/07_build_index.sh`"
    )
if not _has_key():
    st.error("未读取到 DeepSeek API key。请在项目根目录 `api.txt` 中配置（API_KEY=...）。")

if "messages" not in st.session_state:
    st.session_state.messages = []

# 渲染历史
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "assistant":
            render_assistant(m, show_context, show_route)
        else:
            st.markdown(m["content"])

# 输入
placeholder = "例如：DeepUMQA 和 DeepUMQA-X 的区别是什么？"
question = st.chat_input(placeholder, disabled=not (_has_index() and _has_key()))

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # 构造 filters
    filters: dict = {}
    if content_type != "全部":
        filters["content_type"] = content_type
    if doc_id.strip():
        filters["doc_id"] = doc_id.strip()
    if section.strip():
        filters["section"] = section.strip()

    with st.chat_message("assistant"):
        with st.spinner("检索 + 生成中…"):
            from src.answer import answer_question

            try:
                res = answer_question(
                    question,
                    filters=filters or None,
                    use_hybrid=use_hybrid,
                    use_rerank=use_rerank,
                    verbose=False,
                )
            except Exception as e:
                res = {
                    "answer": f"❌ 出错：{e}",
                    "refused": True, "best_score": 0.0,
                    "score_type": "error", "sources": [], "parents": [],
                }

            route = None
            if show_route and not res.get("refused"):
                try:
                    from src.router import route_query

                    route = route_query(question)
                except Exception:
                    route = None

        msg = {
            "role": "assistant",
            "content": res.get("answer", ""),
            "refused": res.get("refused", False),
            "best_score": float(res.get("best_score", 0.0)),
            "score_type": res.get("score_type", "-"),
            "sources": res.get("sources", []),
            "parents": res.get("parents", []),
            "route": route,
        }
        render_assistant(msg, show_context, show_route)

    st.session_state.messages.append(msg)
