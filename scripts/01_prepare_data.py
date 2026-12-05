# scripts/01_prepare_data.py
"""Крок 1: читаємо JSONL-датасет arXiv, чистимо дані та зберігаємо parquet.

Запуск:
    python scripts/01_prepare_data.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "arxiv-metadata-oai-snapshot.json"
DEFAULT_OUTPUT = ROOT / "data" / "arxiv_subset.parquet"
MAX_RECORDS = 10_000


def shown_path(path: Path) -> str:
    """Шлях для виводу: відносно кореня проєкту, без особистих папок."""
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path)


def clean_text(value: str) -> str:
    """Прибираємо переноси рядків і зайві пробіли."""
    return " ".join(value.replace("\n", " ").split())


def extract_year(paper: dict) -> int:
    """Рік публікації беремо з першої версії статті на arXiv."""
    try:
        versions = paper.get("versions", [])
        if versions:
            created = versions[0]["created"]  # "Mon, 2 Apr 2007 19:18:42 GMT"
            return int(created.split()[3])
    except (IndexError, ValueError, KeyError, TypeError):
        pass
    # Запасний варіант: update_date у форматі "YYYY-MM-DD"
    return int(paper.get("update_date", "2000-01-01")[:4])


def format_authors(paper: dict) -> str:
    """Збираємо авторів у читабельний рядок "Прізвище І., Прізвище І."."""
    parsed = paper.get("authors_parsed", [])
    if parsed:
        parts = []
        for entry in parsed[:10]:  # не більше 10 авторів
            last = entry[0].strip() if len(entry) > 0 else ""
            first = entry[1].strip() if len(entry) > 1 else ""
            if last:
                parts.append(f"{last} {first}".strip())
        if parts:
            return ", ".join(parts)
    return clean_text(paper.get("authors", ""))


def prepare(input_path: Path, output_path: Path, max_records: int, seed: int = 42) -> pd.DataFrame:
    if not input_path.exists():
        sys.exit(
            f"Не знайдено {input_path}.\n"
            "Спочатку завантажте датасет:\n"
            "  kaggle datasets download -d Cornell-University/arxiv\n"
            "  unzip arxiv.zip"
        )

    # Випадкова вибірка по всьому датасету (reservoir sampling), щоб підмножина
    # охоплювала різні роки та категорії, а не лише перші записи файлу.
    rng = random.Random(seed)
    records = []
    seen = 0
    with input_path.open("r", encoding="utf-8") as f:
        for line in tqdm(f, desc="Читаємо датасет"):
            line = line.strip()
            if not line:
                continue
            paper = json.loads(line)

            abstract = paper.get("abstract", "").strip()
            title = paper.get("title", "").strip()
            if not abstract or not title:
                continue

            # categories може містити кілька категорій через пробіл: "cs.LG cs.AI"
            categories_raw = paper.get("categories", "unknown")
            primary_category = categories_raw.split()[0]

            record = {
                "id": paper["id"],
                "title": clean_text(title),
                "abstract": clean_text(abstract),
                "authors": format_authors(paper),
                "year": extract_year(paper),
                "category": primary_category,
            }

            seen += 1
            if len(records) < max_records:
                records.append(record)
            else:
                j = rng.randint(0, seen - 1)
                if j < max_records:
                    records[j] = record

    rng.shuffle(records)
    df = pd.DataFrame(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Підготовка підмножини arXiv у parquet.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-records", type=int, default=MAX_RECORDS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = prepare(args.input, args.output, args.max_records, seed=args.seed)

    print(f"\nЗавантажено статей: {len(df)}")
    print("\nРозподіл за категоріями (топ-10):")
    print(df["category"].value_counts().head(10))
    print("\nРозподіл за роками:")
    print(df["year"].value_counts().sort_index().tail(10))
    print("\nПриклад запису:")
    print(df.iloc[0].to_dict())
    print(f"\nЗбережено в {shown_path(args.output)}")


if __name__ == "__main__":
    main()
