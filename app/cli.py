"""
命令行入口（AGENT.md 十六）。

  python -m app.cli config
  python -m app.cli normalize
  python -m app.cli chunk [--llm-context]
  python -m app.cli build-index [--include-refs]
  python -m app.cli ask "问题..." [--doc-id .. --content-type table --section Methods]
  python -m app.cli route "问题..."
  python -m app.cli eval
"""

from __future__ import annotations

import sys
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel

app = typer.Typer(add_completion=False, help="蛋白质模型质量评估 RAG 知识库 CLI")
console = Console()


@app.command()
def config():
    """打印当前配置（API key 掩码）。"""
    from src.config import get_settings
    console.print(Panel(get_settings().summary(), title="config", expand=False))


@app.command()
def normalize():
    """标准化 MinERU 输出 -> data/normalized/documents.jsonl"""
    from src import normalize_mineru
    sys.argv = ["normalize"]
    normalize_mineru.main()


@app.command()
def chunk(llm_context: bool = typer.Option(False, "--llm-context",
                                           help="用 DeepSeek 生成 contextual_prefix")):
    """父子切片 -> data/chunks/*.jsonl"""
    from src import chunking
    sys.argv = ["chunk"] + (["--llm-context"] if llm_context else [])
    chunking.main()


@app.command("build-index")
def build_index(include_refs: bool = typer.Option(False, "--include-refs")):
    """建 Chroma + BM25 + docstore 索引。"""
    from src import build_index as bi
    sys.argv = ["build-index"] + (["--include-refs"] if include_refs else [])
    bi.main()


@app.command()
def ask(
    question: str = typer.Argument(..., help="你的问题"),
    doc_id: Optional[str] = typer.Option(None, "--doc-id"),
    content_type: Optional[str] = typer.Option(None, "--content-type",
                                               help="text|table|figure"),
    section: Optional[str] = typer.Option(None, "--section"),
    no_hybrid: bool = typer.Option(False, "--no-hybrid"),
    no_rerank: bool = typer.Option(False, "--no-rerank"),
    show_context: bool = typer.Option(False, "--show-context"),
):
    """对知识库提问，返回带来源的回答。"""
    from src.answer import answer_question
    from src.chains import format_contexts

    filters = {}
    if doc_id:
        filters["doc_id"] = doc_id
    if content_type:
        filters["content_type"] = content_type
    if section:
        filters["section"] = section

    res = answer_question(
        question, filters=filters or None,
        use_hybrid=not no_hybrid, use_rerank=not no_rerank, verbose=True,
    )

    console.print(Panel(res["answer"], title="回答", expand=False,
                        border_style="green" if not res["refused"] else "yellow"))
    if res["sources"]:
        console.print("\n[bold]来源：[/bold]")
        for s in res["sources"]:
            console.print(f"  {s['rank']}. {s['pdf']} | {s['section_path']} | "
                          f"pp.{s['pages']} | {s['parent_id']} | [{s['content_type']}] "
                          f"score={s['score']}")
    else:
        console.print(f"[yellow](无来源；best_score={res['best_score']:.3f})[/yellow]")

    if show_context:
        console.print(Panel(format_contexts(res["parents"]), title="上下文", expand=False))


@app.command()
def route(question: str = typer.Argument(...)):
    """调试：打印 query 的意图路由 JSON。"""
    from src.router import route_query
    import json
    console.print_json(json.dumps(route_query(question), ensure_ascii=False))


@app.command("eval")
def eval_cmd():
    """跑评估：predictions + 指标报告。"""
    from src import eval_run, eval_metrics
    sys.argv = ["eval"]
    eval_run.main()
    eval_metrics.main()


if __name__ == "__main__":
    app()
