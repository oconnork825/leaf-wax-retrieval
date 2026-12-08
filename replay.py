"""Replay reciprocal rank fusion and compare what a reader sees at a fixed depth."""
import argparse
import csv
import sqlite3
from contextlib import closing
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
METHODS = ("BGE", "BM25", "Hybrid")


def open_study():
    uri = (HERE / "data" / "study.sqlite").as_uri() + "?mode=ro"
    con = sqlite3.connect(uri, uri=True)
    con.row_factory = sqlite3.Row
    return con


def evaluate(depth=3):
    if depth < 1:
        raise ValueError("Depth must be positive")
    groups = defaultdict(list)
    with closing(open_study()) as con:
        for r in con.execute("SELECT * FROM search_candidates"):
            row = dict(r)
            groups[row["test"], row["query"]].append(row)
    results = []
    for (test, query), candidates in sorted(groups.items()):
        size = len(candidates)
        for key in METHODS[:2]:
            assert sorted(r[key] for r in candidates) == list(range(1, size + 1))
        def fused_key(r):
            score = Fraction(1, 60 + r["BGE"]) + Fraction(1, 60 + r["BM25"])
            return -score, r["candidate_doi"]
        for i, r in enumerate(sorted(candidates, key=fused_key), 1):
            r["Hybrid"] = i
        targets = [r for r in candidates if r["target"]]
        row = dict(test=test, query=query, pool=size, targets=len(targets))
        row.update({k: min(r[k] for r in targets) for k in METHODS})
        row["either_hit"] = int(min(row["BGE"], row["BM25"]) <= depth)
        row["unique_to_screen"] = sum(min(r["BGE"], r["BM25"]) <= depth for r in candidates)
        results.append(row)
    return results


def summaries(rows, depth):
    for test in sorted({r["test"] for r in rows}):
        group = [r for r in rows if r["test"] == test]
        hits = {k: sum(r[k] <= depth for r in group) for k in METHODS}
        yield dict(test=test, queries=len(group), **hits, either=sum(r["either_hit"] for r in group),
                   median_screened=median(r["unique_to_screen"] for r in group),
                   min_screened=min(r["unique_to_screen"] for r in group),
                   max_screened=max(r["unique_to_screen"] for r in group))


def write_csv(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    results = evaluate(args.depth)
    table = list(summaries(results, args.depth))
    for row in table:
        print(*row.values(), sep=" | ")
    if args.save:
        write_csv(f"query_results_at_{args.depth}.csv", results)
        write_csv(f"summary_at_{args.depth}.csv", table)
