# scripts/06_hybrid_search.py
# Крок 6 (додатково): гібридний пошук BM25 + векторний через RRF.
# Запуск: python scripts/06_hybrid_search.py
import os
import math
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 10   # беремо ширше, щоб RRF міг переранжувати

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet").reset_index(drop=True)

# TODO: побудувати BM25-індекс за заголовками і анотаціями.
# TODO: реалізувати RRF для об'єднання двох ранжованих списків.
# TODO: реалізувати bm25_search, vector_search і hybrid_search.
# TODO: виконати три тестові запити та вивести топ-5 для кожного методу.
