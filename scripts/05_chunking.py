# scripts/05_chunking.py
"""Крок 5: розбиваємо довгі анотації на чанки двома стратегіями та шукаємо по них.

Запуск:
    python scripts/05_chunking.py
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
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_PARQUET = ROOT / "data" / "arxiv_subset.parquet"
MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
FIXED_INDEX = "arxiv-chunks-fixed"
SEMANTIC_INDEX = "arxiv-chunks-semantic"
CHUNK_SIZE = 100
OVERLAP = 20
MAX_WORDS = 120
N_PAPERS = 30
BATCH_SIZE = 200
TOP_K = 5
CLOUD = "aws"
REGION = "us-east-1"
TEST_QUERIES = [
    "gamma-ray burst afterglow emission",
    "Mars rotation and orientation angles",
    "protoplanetary disk gravitational instabilities",
]


def get_client() -> Pinecone:
    api_key = os.environ.get("PINECONE_API_KEY", "")
    if not api_key or api_key == "your-api-key-here":
        sys.exit("Вкажіть реальний PINECONE_API_KEY у файлі .env.")
    return Pinecone(api_key=api_key)


def ensure_index(pc: Pinecone, name: str) -> None:
    if name not in pc.list_indexes().names():
        pc.create_index(
            name=name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )


def fixed_size_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = OVERLAP) -> list[str]:
    """Фіксована кількість слів з перекриттям між сусідніми чанками."""
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += step
    return chunks


def semantic_chunks(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Об'єднуємо цілі речення, доки не досягнемо ліміту слів."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks = []
    current: list[str] = []
    count = 0
    for sentence in sentences:
        words = len(sentence.split())
        if current and count + words > max_words:
            chunks.append(" ".join(current))
            current = []
            count = 0
        current.append(sentence)
        count += words
    if current:
        chunks.append(" ".join(current))
    return chunks


def collect_chunks(df_subset: pd.DataFrame, strategy: str) -> list[dict]:
    records = []
    for _, row in df_subset.iterrows():
        text = str(row["abstract"])
        chunks = fixed_size_chunks(text) if strategy == "fixed" else semantic_chunks(text)
        safe_id = str(row["id"]).replace(".", "_")
        for j, chunk in enumerate(chunks):
            records.append(
                {
                    "id": f"{strategy}_{safe_id}_{j}",
                    "text": chunk,
                    "metadata": {
                        "arxiv_id": str(row["id"]),
                        "title": str(row["title"]),
                        "chunk": chunk,
                        "chunk_index": j,
                        "year": int(row["year"]),
                        "category": str(row["category"]),
                        "strategy": strategy,
                    },
                }
            )
    return records


def encode_and_upsert(index, model: SentenceTransformer, records: list[dict], batch_size: int) -> int:
    texts = [r["text"] for r in records]
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    vectors = [
        {"id": r["id"], "values": embeddings[i].tolist(), "metadata": r["metadata"]}
        for i, r in enumerate(records)
    ]
    index.upsert(vectors=vectors, batch_size=batch_size, show_progress=True)
    return len(vectors)


def search_chunks(index, model: SentenceTransformer, query: str, top_k: int = TOP_K):
    vec = model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]
    res = index.query(vector=vec.tolist(), top_k=top_k, include_metadata=True)
    return res.matches


def print_chunk_matches(matches, label: str) -> None:
    print(f"\n{label}")
    for m in matches:
        meta = m.metadata
        print(f"  score={m.score:.4f} | {meta.get('title')}")
        print(f"    chunk #{int(meta.get('chunk_index', 0))}: {meta.get('chunk', '')[:200]}...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunking і пошук по чанках.")
    parser.add_argument("--device", default=None, help="cuda, cpu або auto")
    parser.add_argument("--papers", type=int, default=N_PAPERS)
    args = parser.parse_args()

    if not DEFAULT_PARQUET.exists():
        sys.exit(f"Не знайдено {DEFAULT_PARQUET}. Спочатку запустіть 01_prepare_data.py.")

    df = pd.read_parquet(DEFAULT_PARQUET)
    df["abstract_words"] = df["abstract"].astype(str).str.split().str.len()
    subset = df.nlargest(args.papers, "abstract_words")

    pc = get_client()
    model = SentenceTransformer(MODEL_NAME, device=args.device)

    indexes = {}
    for strategy, index_name in [("fixed", FIXED_INDEX), ("semantic", SEMANTIC_INDEX)]:
        ensure_index(pc, index_name)
        index = pc.Index(index_name)
        records = collect_chunks(subset, strategy)
        count = encode_and_upsert(index, model, records, BATCH_SIZE)
        indexes[strategy] = index
        print(f"\n{strategy}: завантажено {count} чанків у {index_name}")

    for query in TEST_QUERIES:
        print(f"\n=== Запит: {query} ===")
        for strategy, index in indexes.items():
            matches = search_chunks(index, model, query)
            print_chunk_matches(matches, f"{strategy} chunking")


if __name__ == "__main__":
    main()
