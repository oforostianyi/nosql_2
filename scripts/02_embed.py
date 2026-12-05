# scripts/02_embed.py
# Крок 2: кодуємо тексти статей моделлю allenai/specter2_base.
# Запуск: python scripts/02_embed.py
import os

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_PARQUET = "data/arxiv_subset.parquet"
OUTPUT_DIR = "embeddings"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME = "allenai/specter2_base"
BATCH_SIZE = 64

# TODO: завантажити датасет із INPUT_PARQUET.
# TODO: зібрати тексти у форматі title + " [SEP] " + abstract.
# TODO: закодувати тексти моделлю MODEL_NAME батчами по BATCH_SIZE
#       з normalize_embeddings=True і показом прогресу.
# TODO: вивести кількість текстів, розмірність (768) і норму першого вектора.
# TODO: створити OUTPUT_DIR, якщо його немає, і зберегти масив у OUTPUT_FILE.
