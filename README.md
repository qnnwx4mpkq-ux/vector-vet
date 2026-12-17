# VectorVet

> **Tiny Vector Math Toolkit** — distance, norm, cosine similarity and normalization without NumPy.

## The problem it solves

Lightweight services and coding interviews often need a handful of vector operations, but pulling in NumPy is overkill. VectorVet implements the common metrics with pure Python, strict input validation, and a CLI for quick checks — useful as a reference implementation and for small embedding prototypes.

## Install

```bash
pip install -e .
```

Python 3.9+, no runtime dependencies.

## Usage

```bash
# Full metric report for two vectors
vectorvet report 1,2,3 1,2,3

# JSON output
vectorvet report 1,0,0 0,1,0 --format json

# Cosine similarity of a query against a set of embedding vectors
vectorvet sim --query 1,0 --vectors '[[1,0],[0,1],[0.9,0.1]]' --top-k 2
```

## Features

- Dot product, L1/L2 distance, cosine similarity, L2 normalization.
- Equal-length and zero-vector validation with clear errors.
- Deterministic top-k ranking with stable tie-breaking.

MIT licensed.

## v0.2 — reusable search helpers

`vectorvet.search.topk_cosine()` and `nearest_euclidean()` extract the ranking logic
into a tested library API (stable tie-breaking, zero-vector skipping), now used by
the `sim` command.
