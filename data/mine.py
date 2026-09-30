"""Mine edit examples from real git history.

For every commit that touches a small Python file, take the file before and
after, convert the change into gold chisel ops, and pair it with the commit
message as the intent. This is free training data with a ground-truth target, and
it is higher quality than anything a teacher model produces from scratch,
because the edits are the edits a human actually made.

The output feeds both the benchmark and the training set, so a benchmark score
measures the protocol rather than agreement with a diff renderer.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semllm.diff_to_edits import build_gold, intent_from_message  # noqa: E402

DEFAULT_REPOS = [
    "https://github.com/pallets/click.git",
    "https://github.com/psf/requests.git",
    "https://github.com/pallets/itsdangerous.git",
    "https://github.com/fastapi/typer.git",
    "https://github.com/pallets/werkzeug.git",
    "https://github.com/agronholm/anyio.git",
    "https://github.com/encode/starlette.git",
    "https://github.com/httpie/cli.git",
]

# ASCII unit separator, not NUL: CreateProcess on Windows rejects null bytes in
# a command line, and this string is passed straight through to git.
SEP = "\x1f"
MAX_FILE_LINES = 400
MAX_FILE_BYTES = 20000


def git(repo: Path, *args: str, timeout: int = 120) -> tuple[int, str]:
    try:
        p = subprocess.run(
            ["git", "-C", str(repo), *args],
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return 124, ""
    return p.returncode, p.stdout.decode("utf-8", "replace")


def clone(url: str, workdir: Path, *, depth: int = 0) -> Path | None:
    name = url.rstrip("/").removesuffix(".git").split("/")[-1]
    dest = workdir / name
    if (dest / ".git").exists():
        print(f"  already present: {name}")
        return dest
    args = ["git", "clone", "--quiet", "--no-tags"]
    if depth:
        args += ["--depth", str(depth)]
    args += [url, str(dest)]
    print(f"  cloning {name} ...")
    try:
        p = subprocess.run(args, capture_output=True, timeout=1800)
    except subprocess.TimeoutExpired:
        print(f"  timeout cloning {name}")
        return None
    if p.returncode != 0:
        print(f"  failed {name}: {p.stderr.decode('utf-8','replace')[:200]}")
        return None
    print(f"  ok {name}")
    return dest


def list_commits(repo: Path, limit: int) -> list[tuple[str, str]]:
    rc, out = git(repo, "log", "--no-merges", f"-{limit}", "--format=%H%x1f%s", timeout=300)
    if rc != 0:
        return []
    rows: list[tuple[str, str]] = []
    for line in out.splitlines():
        if SEP in line:
            sha, subject = line.split(SEP, 1)
            if sha.strip():
                rows.append((sha.strip(), subject))
    return rows


def changed_python_files(repo: Path, sha: str) -> list[tuple[str, int, int]]:
    rc, out = git(repo, "show", "--numstat", "--format=", sha, timeout=120)
    if rc != 0:
        return []
    rows: list[tuple[str, int, int]] = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) != 3:
            continue
        add, dele, path = parts
        if not path.endswith(".py"):
            continue
        if add == "-" or dele == "-":
            continue
        try:
            a, d = int(add), int(dele)
        except ValueError:
            continue
        if a == 0 and d == 0:
            continue
        if a + d > 60:
            continue
        rows.append((path, a, d))
    return rows


def blob(repo: Path, rev: str, path: str) -> str | None:
    rc, out = git(repo, "show", f"{rev}:{path}", timeout=120)
    if rc != 0:
        return None
    if len(out) > MAX_FILE_BYTES:
        return None
    return out


def process_one(repo: Path, sha: str, subject: str, repo_name: str) -> list[dict]:
    intent = intent_from_message(subject)
    if intent is None:
        return []
    out: list[dict] = []
    for path, _a, _d in changed_python_files(repo, sha):
        if os.path.basename(path) in ("__init__.py",):
            continue
        if re.search(r"(^|/)(test|tests|conftest|setup|docs?)/", path):
            continue
        before = blob(repo, f"{sha}^", path)
        after = blob(repo, sha, path)
        if before is None or after is None:
            continue
        n_lines = len(before.splitlines())
        if n_lines < 5 or n_lines > MAX_FILE_LINES:
            continue
        gold = build_gold(path, before, after, intent, commit=sha)
        if gold is None:
            continue
        rec = asdict(gold)
        rec["repo"] = repo_name
        out.append(rec)
    return out


def mine(
    repos: list[str],
    out_path: Path,
    workdir: Path,
    *,
    target: int = 2000,
    commit_scan: int = 4000,
    workers: int = 8,
) -> int:
    workdir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    local: list[tuple[Path, str]] = []
    for url in repos:
        path = clone(url, workdir)
        if path:
            local.append((path, path.name))

    if not local:
        print("no repositories available", file=sys.stderr)
        return 1

    seen: set[str] = set()
    written = 0
    with out_path.open("w", encoding="utf-8") as sink:
        for repo, name in local:
            commits = list_commits(repo, commit_scan)
            print(f"{name}: {len(commits)} commits to scan")
            jobs = [(repo, sha, subj, name) for sha, subj in commits]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(process_one, *j) for j in jobs]
                for fut in as_completed(futures):
                    try:
                        recs = fut.result()
                    except Exception:
                        continue
                    for rec in recs:
                        key = f"{name}@{rec['commit']}::{rec['path']}"
                        if key in seen:
                            continue
                        seen.add(key)
                        sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        written += 1
            print(f"  running total: {written}")
            if written >= target:
                break
    print(f"wrote {written} examples to {out_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "mined.jsonl"))
    ap.add_argument("--workdir", default=str(ROOT / "work" / "repos"))
    ap.add_argument("--target", type=int, default=2000)
    ap.add_argument("--commit-scan", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--repos", nargs="*", default=DEFAULT_REPOS)
    args = ap.parse_args()
    return mine(
        args.repos,
        Path(args.out),
        Path(args.workdir),
        target=args.target,
        commit_scan=args.commit_scan,
        workers=args.workers,
    )


if __name__ == "__main__":
    raise SystemExit(main())
