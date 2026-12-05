# scripts/04_search.py
# Крок 4: семантичний пошук, пошук з фільтрами та порівняння метрик.
# Запуск: python scripts/04_search.py
import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract

# TODO: реалізувати функцію encode_query(text) -> np.ndarray.
# TODO: виконати чистий семантичний пошук топ-5 для тестового запиту
#       і вивести назву, категорію, рік та частину абстракту.
# TODO: виконати пошук з фільтрами:
#       - A: reinforcement learning, останні 5 років, category="cs.LG"
#       - B: year < 2015, будь-яка категорія
# TODO: порівняти cosine, dot product і L2 на локальних ембеддингах.
