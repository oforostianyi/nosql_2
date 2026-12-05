# scripts/04_search.py
"""Крок 4: семантичний пошук, пошук з фільтрами та порівняння метрик.

Запуск:
    python scripts/04_search.py
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
DEFAULT_EMBEDDINGS = ROOT / "embeddings" / "embeddings.npy"
INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5
DEFAULT_QUERY = "teaching machines to recognize objects in pictures"
FILTER_QUERY = "reinforcement learning"


def get_index(name: str):
    api_key = os.environ.get("PINECONE_API_KEY", "")
    if not api_key or api_key == "your-api-key-here":
        sys.exit("Вкажіть реальний PINECONE_API_KEY у файлі .env.")
    pc = Pinecone(api_key=api_key)
    return pc.Index(name)


def encode_query(model: SentenceTransformer, text: str) -> np.ndarray:
    return model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]


def paper_index(vector_id: str) -> int:
    return int(vector_id.split("_", 1)[1])


def print_matches(matches, df: pd.DataFrame, label: str) -> None:
    print(f"\n{label}")
    for m in matches:
        row = df.iloc[paper_index(m.id)]
        print(f"  score={m.score:.4f} | {row['title']}")
        print(f"    category={row['category']} year={row['year']}")
        print(f"    abstract={row['abstract'][:200]}...")


def semantic_search(index, model, query: str, top_k: int = TOP_K, filter: dict | None = None):
    vec = encode_query(model, query)
    res = index.query(vector=vec.tolist(), top_k=top_k, include_metadata=True, filter=filter)
    return res.matches


def compare_local_metrics(df: pd.DataFrame, embeddings: np.ndarray, query_vec: np.ndarray, top_k: int = TOP_K) -> None:
    # Косинусна схожість: скалярний добуток, поділений на довжини векторів.
    emb_norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_vec)
    cosine = (embeddings @ query_vec) / (emb_norms * query_norm)
    # Скалярний добуток без нормування.
    dot = embeddings @ query_vec
    l2 = np.linalg.norm(embeddings - query_vec, axis=1)

    top_cos = np.argsort(-cosine)[:top_k]
    top_dot = np.argsort(-dot)[:top_k]
    top_l2 = np.argsort(l2)[:top_k]

    print("\nЛокальне порівняння метрик (топ-5):")
    for name, order, scores in [
        ("cosine", top_cos, cosine),
        ("dot product", top_dot, dot),
        ("L2", top_l2, l2),
    ]:
        print(f"\n  {name}:")
        for idx in order:
            row = df.iloc[idx]
            print(f"    {scores[idx]:.4f} | {row['title']}")

    print("\nЧи збігаються топ-5 cosine і dot product:", np.array_equal(top_cos, top_dot))
    print("Чи збігаються топ-5 cosine і L2:", np.array_equal(top_cos, top_l2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Семантичний пошук і порівняння метрик.")
    parser.add_argument("--query", default=DEFAULT_QUERY)
    parser.add_argument("--device", default=None, help="cuda, cpu або auto")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()

    if not DEFAULT_PARQUET.exists():
        sys.exit(f"Не знайдено {DEFAULT_PARQUET}. Спочатку запустіть 01_prepare_data.py.")
    if not DEFAULT_EMBEDDINGS.exists():
        sys.exit(f"Не знайдено {DEFAULT_EMBEDDINGS}. Спочатку запустіть 02_embed.py.")

    df = pd.read_parquet(DEFAULT_PARQUET)
    embeddings = np.load(DEFAULT_EMBEDDINGS)
    index = get_index(INDEX_NAME)
    model = SentenceTransformer(MODEL_NAME, device=args.device)

    matches = semantic_search(index, model, args.query, top_k=args.top_k)
    print_matches(matches, df, f"Семантичний пошук: {args.query}")

    current_year = datetime.now().year
    # Останні 5 років включно з поточним: 2022–2026 для 2026 року.
    filter_a = {"year": {"$gte": current_year - 4}, "category": {"$eq": "cs.LG"}}
    filter_b = {"year": {"$lt": 2015}}

    matches_a = semantic_search(index, model, FILTER_QUERY, top_k=args.top_k, filter=filter_a)
    print_matches(matches_a, df, f"Фільтр A: {FILTER_QUERY}, останні 5 років, cs.LG")

    matches_b = semantic_search(index, model, FILTER_QUERY, top_k=args.top_k, filter=filter_b)
    print_matches(matches_b, df, f"Фільтр B: {FILTER_QUERY}, до 2015 року")

    query_vec = encode_query(model, args.query)
    compare_local_metrics(df, embeddings, query_vec, top_k=args.top_k)


if __name__ == "__main__":
    main()
