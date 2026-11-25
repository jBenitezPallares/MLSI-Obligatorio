"""Utilidades para la clasificación multiclase del género (`main_genre_top10`) a partir de texto + metadatos.

- `prepare(df)` crea, de forma *stateless*, las variantes de texto: crudo (solo minúsculas), sin stopwords y
  sin stopwords + stemming (Snowball). Se calculan fila a fila, sin aprender nada de los datos.
- `make_pipeline(...)` arma el `Pipeline` (TF-IDF de `overview` y `keywords` + metadatos opcionales + clasificador).
  El vocabulario y los IDF se ajustan solo con el fold de entrenamiento.
"""
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from nltk.stem import SnowballStemmer
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .features import engineer

_TOKEN = re.compile(r"[a-z]+")
_STEMMER = SnowballStemmer("english")
META_NUM = ["budget_nz", "revenue_nz", "runtime_nz", "popularity", "vote_count", "release_year",
            "budget_missing", "revenue_missing", "runtime_missing"]
META_CAT = ["lang_group"]


@lru_cache(maxsize=None)
def _stem(token):
    return _STEMMER.stem(token)


def clean_text(text, stopwords=True, stem=True):
    """Minúsculas, solo letras (quita números y puntuación), tokeniza; opcionalmente quita stopwords y aplica stemming."""
    tokens = _TOKEN.findall(str(text).lower())
    if stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOP_WORDS and len(t) > 2]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return " ".join(tokens)


def prepare(df):
    out = engineer(df)
    for col, src in [("overview", "overview_clean"), ("keywords", "keywords_clean")]:
        out[f"{col}_raw"] = out[src].str.lower()
        out[f"{col}_stop"] = out[src].map(lambda s: clean_text(s, stopwords=True, stem=False))
        out[f"{col}_stem"] = out[src].map(lambda s: clean_text(s, stopwords=True, stem=True))
    return out


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


def make_pipeline(model, variant="stem", use_keywords=True, use_meta=False, ngram=(1, 2), min_df=3, max_features=None):
    """variant: 'raw' | 'stop' | 'stem' (qué versión del texto usar)."""
    tf = lambda: TfidfVectorizer(ngram_range=ngram, min_df=min_df, max_df=0.8, sublinear_tf=True, max_features=max_features)
    parts = [("overview", tf(), f"overview_{variant}")]
    if use_keywords:
        parts.append(("keywords", tf(), f"keywords_{variant}"))
    if use_meta:
        parts.append(("meta_num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                            ("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")),
                                            ("sc", StandardScaler())]), META_NUM))
        parts.append(("meta_cat", OneHotEncoder(handle_unknown="ignore"), META_CAT))
    return Pipeline([("features", ColumnTransformer(parts)), ("model", model)])
