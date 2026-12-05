# scripts/06_hybrid_search.py
"""Крок 6 (додатково): гібридний пошук BM25 + векторний через Reciprocal Rank Fusion.

Запуск:
    python scripts/06_hybrid_search.py
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10
DISPLAY_K = 5
RRF_K = 60
TEST_QUERIES = [
    "BERT fine-tuning",
    "Yann LeCun convolutional networks",
    "making computers understand human emotions from text",
]


def get_index(name: str):
    api_key = os.environ.get("PINECONE_API_KEY", "")
    if not api_key or api_key == "your-api-key-here":
        sys.exit("Вкажіть реальний PINECONE_API_KEY у файлі .env.")
    pc = Pinecone(api_key=api_key)
    return pc.Index(name)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def build_bm25(df: pd.DataFrame) -> BM25Okapi:
    corpus = [tokenize(f"{row['title']} {row['abstract']}") for _, row in df.iterrows()]
    return BM25Okapi(corpus)


def bm25_search(bm25: BM25Okapi, query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    scores = bm25.get_scores(tokenize(query))
    order = np.argsort(-scores)[:top_k]
    return [(int(i), float(scores[i])) for i in order]


def vector_search(index, model: SentenceTransformer, query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    res = index.query(vector=vec.tolist(), top_k=top_k, include_metadata=True)
    return [(int(m.id.split("_", 1)[1]), float(m.score)) for m in res.matches]


def rrf_fuse(ranked_lists: list[list[tuple[int, float]]], k: int = RRF_K, top_k: int = DISPLAY_K) -> list[tuple[int, float]]:
    """RRF: кожен документ отримує суму 1 / (k + rank) по всіх списках."""
    scores: dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (doc_id, _) in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])[:top_k]


def print_ranked(df: pd.DataFrame, results: list[tuple[int, float]], label: str) -> None:
    print(f"\n{label}")
    for idx, score in results:
        row = df.iloc[idx]
        print(f"  score={score:.4f} | {row['title']}")
        print(f"    category={row['category']} year={row['year']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Гібридний пошук BM25 + векторний через RRF.")
    parser.add_argument("--device", default=None, help="cuda, cpu або auto")
    parser.add_argument("--rrf-k", type=int, default=RRF_K)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if not DEFAULT_PARQUET.exists():
        sys.exit(f"Не знайдено {DEFAULT_PARQUET}. Спочатку запустіть 01_prepare_data.py.")

    df = pd.read_parquet(DEFAULT_PARQUET).reset_index(drop=True)
    bm25 = build_bm25(df)
    index = get_index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME, device=args.device)

    for query in TEST_QUERIES:
        print(f"\n=== Запит: {query} ===")
        bm = bm25_search(bm25, query, top_k=args.top_k)
        vec = vector_search(index, model, query, top_k=args.top_k)
        hybrid = rrf_fuse([bm, vec], k=args.rrf_k, top_k=DISPLAY_K)

        print_ranked(df, bm[:DISPLAY_K], "BM25")
        print_ranked(df, vec[:DISPLAY_K], "Векторний пошук")
        print_ranked(df, hybrid, f"Гібридний RRF (k={args.rrf_k})")


if __name__ == "__main__":
    main()
