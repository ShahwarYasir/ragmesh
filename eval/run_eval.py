"""Compare retrieval modes (vector / bm25 / hybrid) on a small labelled question set.

A question is a hit if any of the top-k retrieved chunks comes from the expected
source file AND contains the expected phrase. Reports hit rate @k and MRR.

Run after building the index:
    uv run python -m ragmesh.ingest
    uv run python eval/run_eval.py --k 4
"""

import argparse
import json
from pathlib import Path

from ragmesh.retrieval import search_chunks

MODES = ("vector", "bm25", "hybrid")


def _norm(text: str) -> str:
    """Lowercase and collapse whitespace so phrases that span a line break still match."""
    return " ".join(text.lower().split())


def evaluate(mode: str, questions: list[dict[str, str]], k: int) -> tuple[float, float, list[str]]:
    hits, reciprocal_ranks, misses = 0, 0.0, []
    for item in questions:
        results = search_chunks(item["q"], k=k, mode=mode)  # type: ignore[arg-type]
        rank = next(
            (
                position
                for position, doc in enumerate(results, start=1)
                if doc.metadata.get("source") == item["source"]
                and _norm(item["must_contain"]) in _norm(doc.page_content)
            ),
            None,
        )
        if rank is None:
            misses.append(item["q"])
        else:
            hits += 1
            reciprocal_ranks += 1 / rank
    n = len(questions)
    return hits / n, reciprocal_ranks / n, misses


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=4)
    default_questions = Path(__file__).with_name("questions.json")
    parser.add_argument("--questions", type=Path, default=default_questions)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text())
    print(f"{len(questions)} questions, k={args.k}\n")
    print(f"{'mode':<8} {'hit@k':>7} {'MRR':>7}")
    for mode in MODES:
        hit_rate, mrr, misses = evaluate(mode, questions, args.k)
        print(f"{mode:<8} {hit_rate:>7.2f} {mrr:>7.3f}")
        for question in misses:
            print(f"    miss: {question}")


if __name__ == "__main__":
    main()
