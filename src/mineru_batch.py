#!/usr/bin/env python3
"""
鲁棒的 MinERU 批处理（stdlib-only，运行于 venv_mineru）。

特性：
- 逐个 PDF 调用 mineru：单个 PDF 失败不影响整体流程。
- backend 降级：依次尝试 MINERU_BACKENDS（默认 "pipeline"）。
  （AGENT.md 中的 hybrid-auto-engine 在 MinERU 3.x 已不存在；
    8GB 显存下 pipeline 最稳，可用环境变量覆盖为 vlm-transformers 等。）
- 幂等：已成功解析的 PDF 默认跳过（--force 强制重解析）。
- 失败记录：logs/mineru_failed.txt + logs/mineru_status.csv。
- 每篇 PDF 的 stdout/stderr 落到 logs/mineru/<stem>.<backend>.log。
- 输出检查：解析后必须存在 *.md 与 *content_list*.json，否则判失败。

用法：
  python src/mineru_batch.py                 # 全量 104 篇
  python src/mineru_batch.py --limit 3       # 仅前 3 篇（自测）
  python src/mineru_batch.py --only DeepUMQA # 文件名含子串
  python src/mineru_batch.py --force         # 重解析
  python src/mineru_batch.py --dry-run       # 只列出将处理哪些、命令是什么
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # /home/yej/work/RAG
PAPER_DIR = Path(os.environ.get("PDF_DIR", ROOT / "paper"))
OUT_DIR = Path(os.environ.get("MINERU_OUTPUT_DIR", ROOT / "data" / "mineru_output"))
LOG_DIR = ROOT / "logs"
PERPDF_LOG_DIR = LOG_DIR / "mineru"

METHOD = os.environ.get("MINERU_METHOD", "auto")
LANG = os.environ.get("MINERU_LANG", "en")
FORMULA = os.environ.get("MINERU_FORMULA", "true")
TABLE = os.environ.get("MINERU_TABLE", "true")
DEVICE = os.environ.get("MINERU_DEVICE", "")  # "", "cuda", "cpu"
BACKENDS = [b.strip() for b in os.environ.get("MINERU_BACKENDS", "pipeline").split(",") if b.strip()]
PER_PDF_TIMEOUT = int(os.environ.get("MINERU_TIMEOUT", "2400"))  # 秒/篇
os.environ.setdefault("MINERU_MODEL_SOURCE", "huggingface")


def find_outputs(stem: str):
    """在 OUT_DIR 下查找该 stem 的产物 (md + content_list.json)。"""
    md = list(OUT_DIR.glob(f"{stem}/**/*.md"))
    cl = list(OUT_DIR.glob(f"{stem}/**/*content_list*.json"))
    return md, cl


def is_done(stem: str) -> bool:
    md, cl = find_outputs(stem)
    return len(md) > 0 and len(cl) > 0


def build_cmd(pdf: Path, backend: str) -> list[str]:
    cmd = ["mineru", "-p", str(pdf), "-o", str(OUT_DIR),
           "-m", METHOD, "-b", backend, "-l", LANG, "-f", FORMULA, "-t", TABLE]
    if DEVICE:
        cmd += ["-d", DEVICE]
    return cmd


def run_one(pdf: Path, backend: str):
    stem = pdf.stem
    cmd = build_cmd(pdf, backend)
    log_path = PERPDF_LOG_DIR / f"{stem}.{backend}.log"
    with open(log_path, "w", encoding="utf-8") as lf:
        lf.write("CMD: " + " ".join(cmd) + "\n\n")
        lf.flush()
        try:
            proc = subprocess.run(
                cmd, stdout=lf, stderr=subprocess.STDOUT,
                timeout=PER_PDF_TIMEOUT, check=False,
            )
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            lf.write(f"\n[TIMEOUT] exceeded {PER_PDF_TIMEOUT}s\n")
            rc = -9
        except FileNotFoundError:
            lf.write("\n[ERROR] mineru 命令不存在\n")
            rc = -127
    ok = (rc == 0) and is_done(stem)
    return ok, rc, log_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Robust MinERU batch parser")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 篇")
    ap.add_argument("--only", type=str, default="", help="文件名包含该子串才处理")
    ap.add_argument("--force", action="store_true", help="忽略已完成，强制重解析")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不执行")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PERPDF_LOG_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(PAPER_DIR.glob("*.pdf"))
    if args.only:
        pdfs = [p for p in pdfs if args.only.lower() in p.name.lower()]
    if args.limit > 0:
        pdfs = pdfs[: args.limit]

    print(f"[INFO] PAPER_DIR={PAPER_DIR}")
    print(f"[INFO] OUT_DIR={OUT_DIR}")
    print(f"[INFO] 待处理 PDF={len(pdfs)}  backends={BACKENDS}  "
          f"method={METHOD}  device={DEVICE or 'auto'}  timeout={PER_PDF_TIMEOUT}s/篇")

    if not pdfs:
        print("[WARN] 没有匹配到 PDF。")
        return 0

    if args.dry_run:
        for i, pdf in enumerate(pdfs, 1):
            status = "DONE" if is_done(pdf.stem) else "TODO"
            print(f"  [{i}/{len(pdfs)}] {status:4s} {pdf.name}")
        print("\n[DRY-RUN] 示例命令：", " ".join(build_cmd(pdfs[0], BACKENDS[0])))
        return 0

    if not shutil.which("mineru"):
        print("[ERROR] 找不到 mineru 命令。请先：source venv_mineru/bin/activate "
              "(并执行 scripts/01_setup_mineru_env.sh 安装 mineru[all])。")
        return 1

    status_rows = []
    failed = []
    t0 = time.time()
    for i, pdf in enumerate(pdfs, 1):
        stem = pdf.stem
        if not args.force and is_done(stem):
            print(f"[{i}/{len(pdfs)}] SKIP (already parsed): {pdf.name}")
            status_rows.append((stem, "skip", "", ""))
            continue

        ok = False
        used_backend = ""
        last_rc = None
        for backend in BACKENDS:
            print(f"[{i}/{len(pdfs)}] PARSE {pdf.name}  backend={backend} ...", flush=True)
            ts = time.time()
            ok, rc, log_path = run_one(pdf, backend)
            dt = time.time() - ts
            last_rc = rc
            if ok:
                used_backend = backend
                print(f"         OK  ({dt:.0f}s, backend={backend})")
                break
            print(f"         FAIL rc={rc} ({dt:.0f}s) -> 降级尝试下一个 backend   log={log_path}")

        status_rows.append((stem, "ok" if ok else "fail", used_backend, str(last_rc)))
        if not ok:
            failed.append(pdf.name)

    # 写状态文件
    with open(LOG_DIR / "mineru_status.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["stem", "status", "backend", "last_rc"])
        w.writerows(status_rows)
    with open(LOG_DIR / "mineru_failed.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(failed) + ("\n" if failed else ""))

    n_ok = sum(1 for r in status_rows if r[1] == "ok")
    n_skip = sum(1 for r in status_rows if r[1] == "skip")
    n_fail = len(failed)
    print(f"\n[SUMMARY] total={len(pdfs)} ok={n_ok} skip={n_skip} fail={n_fail} "
          f"elapsed={time.time() - t0:.0f}s")
    print(f"[SUMMARY] status -> {LOG_DIR / 'mineru_status.csv'}")
    if failed:
        print("[FAILED] " + ", ".join(failed))
        print(f"[FAILED] 见 {LOG_DIR / 'mineru_failed.txt'}")

    # 仅当“全部失败”时返回非零，单篇失败不算整体失败
    return 0 if (n_ok + n_skip) > 0 else 2


if __name__ == "__main__":
    sys.exit(main())
