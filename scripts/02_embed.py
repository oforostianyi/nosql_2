# scripts/02_embed.py
"""Крок 2: кодуємо title + [SEP] + abstract моделлю allenai/specter2_base.

Запуск:
    python scripts/02_embed.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "arxiv_subset.parquet"
DEFAULT_OUTPUT = ROOT / "embeddings" / "embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64


def shown_path(path: Path) -> str:
    """Шлях для виводу: відносно кореня проєкту, без особистих папок."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def build_texts(df: pd.DataFrame) -> list[str]:
    """SPECTER2 очікує формат title + " [SEP] " + abstract."""
    return (df["title"].astype(str) + " [SEP] " + df["abstract"].astype(str)).tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерація ембеддингів наукових статей.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default=None, help="cuda, cpu або auto (за замовчуванням auto)")
    args = parser.parse_args()

    if not args.input.exists():
        sys.exit(f"Не знайдено {args.input}. Спочатку запустіть 01_prepare_data.py.")

    df = pd.read_parquet(args.input)
    texts = build_texts(df)

    model = SentenceTransformer(args.model, device=args.device)
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings)

    print(f"\nОброблено текстів: {len(texts)}")
    print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
    print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.6f}")
    print(f"Збережено в {shown_path(args.output)}")


if __name__ == "__main__":
    main()
