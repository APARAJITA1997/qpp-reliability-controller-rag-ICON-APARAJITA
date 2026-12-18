"""Data loading in the BEIR format, plus optional answer and verdict files.

Expected layout of a dataset directory::

    corpus.jsonl          {"_id": ..., "title": ..., "text": ...}
    queries.jsonl         {"_id": ..., "text": ...}
    qrels/<split>.tsv     query-id <TAB> corpus-id <TAB> score   (with header)
    splits/<split>.txt    one query id per line (train, val, test)
    answers.jsonl         {"_id": ..., "answers": [...]}   optional, for ROUGE-L
    verdicts.tsv          query-id <TAB> SUPPORTS|REFUTES|NOT ENOUGH INFO   SciFact only
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: str | Path):
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_corpus(data_dir: str | Path) -> dict[str, str]:
    corpus = {}
    for doc in read_jsonl(Path(data_dir) / "corpus.jsonl"):
        title = (doc.get("title") or "").strip()
        text = (doc.get("text") or "").strip()
        corpus[str(doc["_id"])] = f"{title}. {text}" if title else text
    return corpus


def load_queries(data_dir: str | Path) -> dict[str, str]:
    return {str(q["_id"]): q["text"] for q in read_jsonl(Path(data_dir) / "queries.jsonl")}


def load_qrels(data_dir: str | Path, split: str) -> dict[str, dict[str, int]]:
    """Relevance judgements, merged over all files when ``split`` is ``"all"``."""
    qrels_dir = Path(data_dir) / "qrels"
    files = sorted(qrels_dir.glob("*.tsv")) if split == "all" else [qrels_dir / f"{split}.tsv"]
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for path in files:
        with open(path, encoding="utf-8") as fh:
            reader = csv.reader(fh, delimiter="\t")
            for row in reader:
                if not row or row[0] == "query-id":
                    continue
                qrels[str(row[0])][str(row[1])] = int(float(row[2]))
    return dict(qrels)


def load_split(data_dir: str | Path, split: str) -> list[str]:
    path = Path(data_dir) / "splits" / f"{split}.txt"
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_answers(data_dir: str | Path) -> dict[str, list[str]]:
    path = Path(data_dir) / "answers.jsonl"
    if not path.exists():
        return {}
    return {str(a["_id"]): list(a["answers"]) for a in read_jsonl(path)}


def load_verdicts(data_dir: str | Path) -> dict[str, str]:
    path = Path(data_dir) / "verdicts.tsv"
    if not path.exists():
        return {}
    out = {}
    with open(path, encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t"):
            if row and row[0] != "query-id":
                out[str(row[0])] = row[1].strip().upper()
    return out
