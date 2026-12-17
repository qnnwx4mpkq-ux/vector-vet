"""Command-line interface for VectorVet."""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .core import cosine, dot, euclidean, manhattan, normalize, norm, render_report

__version__ = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vectorvet",
        description="Compute vector distances/similarities with zero dependencies.",
    )
    parser.add_argument("--version", action="version", version=f"vectorvet {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="full metric report for two vectors")
    report.add_argument("a", help="first vector, comma-separated e.g. 1,2,3")
    report.add_argument("b", help="second vector, comma-separated")
    report.add_argument("-f", "--format", choices=["text", "json"], default="text")

    sim = sub.add_parser("sim", help="pairwise cosine similarity of one query vs many vectors")
    sim.add_argument("--query", required=True, help="query vector, comma-separated")
    sim.add_argument("--vectors", required=True,
                     help='JSON array of vectors, e.g. [[1,0],[0,1]]')
    sim.add_argument("--top-k", type=int, default=None)
    sim.add_argument("-f", "--format", choices=["text", "json"], default="text")
    return parser


def _parse_vec(s):
    return [float(x) for x in s.split(",") if x.strip()]


def main(argv: Optional[list] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "report":
            a, b = _parse_vec(args.a), _parse_vec(args.b)
            if args.format == "json":
                print(json.dumps({
                    "dot": round(dot(a, b), 6),
                    "euclidean": round(euclidean(a, b), 6),
                    "manhattan": round(manhattan(a, b), 6),
                    "cosine": round(cosine(a, b), 6),
                    "norm_a": round(norm(a), 6),
                }, indent=2))
            else:
                print(render_report(a, b))
            return 0
        if args.command == "sim":
            import json as _json
            query = _parse_vec(args.query)
            vectors = _json.loads(args.vectors)
            qn = norm(query)
            scored = []
            for i, v in enumerate(vectors):
                if norm(v) == 0 or qn == 0:
                    continue
                scored.append((cosine(query, v), i, v))
            scored.sort(key=lambda t: -t[0])
            if args.top_k is not None:
                if args.top_k < 1:
                    raise ValueError("top-k must be >= 1")
                scored = scored[:args.top_k]
            out = [{"index": i, "score": round(s, 6)} for s, i, _ in scored]
            print(json.dumps(out, indent=2))
            return 0
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


def _vec(v):
    from .core import _vec as core_vec
    return core_vec(v, "query")


if __name__ == "__main__":
    raise SystemExit(main())
