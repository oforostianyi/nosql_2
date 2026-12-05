# scripts/03_load_to_pinecone.py
# Крок 3: створюємо індекс Pinecone і завантажуємо ембеддинги з метаданими.
# Запуск: python scripts/03_load_to_pinecone.py
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Створюємо індекс (якщо не існує)
# TODO: створити індекс arxiv-papers, якщо його немає:
#       - dimension=VECTOR_DIM, metric="cosine"
#       - ServerlessSpec(cloud="aws", region="us-east-1")
# TODO: прочитати INPUT_PARQUET і INPUT_EMBEDDINGS.
# TODO: зібрати вектори батчами по BATCH_SIZE:
#       - id: "paper_<номер>"
#       - values: ембеддинг
#       - metadata: arxiv_id, title, abstract[:500], authors[:200], year, category
# TODO: виконати index.upsert(vectors=batch) і показати прогрес.
# TODO: вивести index.describe_index_stats()["total_vector_count"].
