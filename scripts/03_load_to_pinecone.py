# scripts/03_load_to_pinecone.py
"""Крок 3: створюємо індекс Pinecone і завантажуємо ембеддинги з метаданими.

Запуск:
    python scripts/03_load_to_pinecone.py
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
DEFAULT_EMBEDDINGS = ROOT / "embeddings" / "embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200
CLOUD = "aws"
REGION = "us-east-1"


def get_client() -> Pinecone:
    api_key = os.environ.get("PINECONE_API_KEY", "")
    if not api_key or api_key == "your-api-key-here":
        sys.exit("Вкажіть реальний PINECONE_API_KEY у файлі .env.")
    return Pinecone(api_key=api_key)


def ensure_index(pc: Pinecone, name: str) -> None:
    """Створюємо індекс, якщо його ще немає. create_index чекає готовності."""
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )


def build_vectors(df: pd.DataFrame, embeddings: np.ndarray) -> list[dict]:
    vectors = []
    for i, row in df.iterrows():
        vectors.append(
            {
                "id": f"paper_{i}",
                "values": embeddings[i].tolist(),
                "metadata": {
                    "arxiv_id": str(row["id"]),
                    "title": str(row["title"]),
                    "abstract": str(row["abstract"])[:500],
                    "authors": str(row["authors"])[:200],
                    "year": int(row["year"]),
                    "category": str(row["category"]),
                },
            }
        )
    return vectors


def main() -> None:
    parser = argparse.ArgumentParser(description="Завантаження ембеддингів у Pinecone.")
    parser.add_argument("--parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--index", default=INDEX_NAME)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    if not args.parquet.exists():
        sys.exit(f"Не знайдено {args.parquet}. Спочатку запустіть 01_prepare_data.py.")
    if not args.embeddings.exists():
        sys.exit(f"Не знайдено {args.embeddings}. Спочатку запустіть 02_embed.py.")

    df = pd.read_parquet(args.parquet)
    embeddings = np.load(args.embeddings)
    if len(df) != len(embeddings):
        sys.exit("Кількість записів у parquet і embeddings.npy не збігається.")

    pc = get_client()
    ensure_index(pc, args.index)
    index = pc.Index(args.index)

    vectors = build_vectors(df, embeddings)
    index.upsert(vectors=vectors, batch_size=args.batch_size, show_progress=True)

    stats = index.describe_index_stats()
    print(f"\nВекторів в індексі {args.index}: {stats.total_vector_count}")


if __name__ == "__main__":
    main()
