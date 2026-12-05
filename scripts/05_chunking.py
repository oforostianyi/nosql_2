# scripts/05_chunking.py
# Крок 5: розбиваємо довгі анотації на чанки двома стратегіями.
# Запуск: python scripts/05_chunking.py
import os
import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME)
df = pd.read_parquet("data/arxiv_subset.parquet")

# TODO: вибрати 30 статей із найдовшими анотаціями.
# TODO: реалізувати fixed-size chunking з невеликим перекриттям.
# TODO: реалізувати semantic chunking з об'єднанням речень.
# TODO: створити індекси arxiv-chunks-fixed і arxiv-chunks-semantic.
# TODO: закодувати чанки та завантажити їх батчами.
# TODO: реалізувати пошук по чанках для тестових запитів.
