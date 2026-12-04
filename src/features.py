"""Preprocesamiento y feature engineering para la tarea binaria (`opinion`).

Diseño:
- `engineer(df)` es *stateless*: solo deriva columnas a partir de cada fila (no aprende nada de los datos),
  por lo que se puede aplicar a train y test sin riesgo de fuga.
- `make_preprocessor(...)` arma un `ColumnTransformer` con los pasos que SÍ aprenden de los datos
  (imputación, escalado, encodings, TF-IDF). Se usa dentro de un `Pipeline`, de modo que en validación
  cruzada se ajusta únicamente con el fold de entrenamiento.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

REFERENCE_YEAR = 2017  # último año presente en los datos
MAIN_LANGS = ["en", "fr", "es"]

# Grupos de features (usados en la ablación)
GROUPS = ["zero_nan", "date", "text_stats", "categorical", "director", "ratios", "tfidf"]
# Conjunto final elegido tras la ablación (02_preprocesamiento_features.ipynb): `text_stats` no aporta
FINAL_GROUPS = [g for g in GROUPS if g != "text_stats"]


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Deriva columnas nuevas fila a fila. No aprende parámetros de los datos."""
    out = df.copy()

    # 1) Ceros -> NaN (en budget/revenue/runtime el 0 significa "dato desconocido") + indicadores
    for c in ["budget", "revenue", "runtime"]:
        out[f"{c}_nz"] = out[c].replace(0, np.nan)
        out[f"{c}_missing"] = (out[c] == 0).astype(int)

    # 2) Fecha
    date = pd.to_datetime(out["release_date"], errors="coerce")
    out["release_year"] = date.dt.year
    out["release_month"] = date.dt.month

    # 3) Estadísticas de texto
    out["keywords_clean"] = out["keywords"].fillna("")
    out["overview_clean"] = out["overview"].fillna("")
    out["n_keywords"] = out["keywords_clean"].str.split().str.len()
    out["overview_len"] = out["overview_clean"].str.split().str.len()
    out["title_len"] = out["original_title"].fillna("").str.split().str.len()
    out["keywords_missing"] = df["keywords"].isna().astype(int)

    # 4) Categóricas de baja cardinalidad: idioma agrupado (en/fr/es/otros)
    out["lang_group"] = np.where(out["original_language"].isin(MAIN_LANGS), out["original_language"], "other")

    # 5) Director (el encoding se aprende dentro del pipeline)
    out["director_clean"] = out["director"].fillna("unknown")

    # 6) Ratios
    out["roi"] = out["revenue_nz"] / out["budget_nz"]
    age = (REFERENCE_YEAR - out["release_year"]).clip(lower=0)
    out["votes_per_year"] = out["vote_count"] / (age + 1)
    out["popularity_per_vote"] = out["popularity"] / (out["vote_count"] + 1)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Reemplaza cada categoría por su frecuencia en el conjunto de entrenamiento (0 si no se vio)."""

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.counts_ = {c: X[c].value_counts() for c in X.columns}
        self.columns_ = list(X.columns)
        return self

    def transform(self, X):
        X = pd.DataFrame(X, columns=self.columns_)
        return np.column_stack([X[c].map(self.counts_[c]).fillna(0).to_numpy(float) for c in self.columns_])

    def get_feature_names_out(self, names=None):
        return np.array([f"{c}_freq" for c in self.columns_])


def _log1p(x):
    return np.log1p(np.clip(x, 0, None))


class Winsorizer(BaseEstimator, TransformerMixin):
    """Recorta cada columna a los cuantiles [lower, upper] aprendidos en el conjunto de entrenamiento (los NaN se conservan)."""

    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def make_preprocessor(model_type="tree", groups=(), log_transform=None, winsor=None):
    """ColumnTransformer según el tipo de modelo.

    model_type: 'tree' (deja NaN, sin escalar; para LightGBM/XGBoost) o 'linear' (imputa, log1p y estandariza).
    groups: subconjunto de GROUPS a incluir sobre la base (popularity y vote_count + budget/revenue/runtime).
    log_transform: None (por defecto: log1p solo en 'linear'), True o False para forzarlo (se usa en 02b para medir su efecto).
    winsor: None (sin recorte) o (lower, upper) con los cuantiles a los que se recortan las numéricas (se usa en 02b).
    """
    groups = set(groups)
    linear = model_type == "linear"

    skewed = ["popularity", "vote_count"]
    other_num = []
    if "zero_nan" in groups:
        skewed += ["budget_nz", "revenue_nz"]
        other_num += ["runtime_nz", "budget_missing", "revenue_missing", "runtime_missing"]
    else:
        skewed += ["budget", "revenue"]
        other_num += ["runtime"]
    if "date" in groups:
        other_num += ["release_year", "release_month"]
    if "text_stats" in groups:
        other_num += ["n_keywords", "overview_len", "title_len", "keywords_missing"]
    if "ratios" in groups:
        skewed += ["roi", "votes_per_year", "popularity_per_vote"]

    def num_pipe(skew):
        use_log = skew and (linear if log_transform is None else log_transform)
        steps = []
        if linear:
            steps.append(("imp", SimpleImputer(strategy="median")))
        if winsor:
            steps.append(("win", Winsorizer(*winsor)))
        if use_log:
            steps.append(("log", FunctionTransformer(_log1p, feature_names_out="one-to-one")))
        if linear:
            steps.append(("sc", StandardScaler()))
        return Pipeline(steps) if steps else "passthrough"

    transformers = [("skew", num_pipe(True), skewed), ("num", num_pipe(False), other_num)]

    if "categorical" in groups:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                             ["lang_group", "main_genre_top10"]))
    if "director" in groups:
        transformers.append(("dir_freq", Pipeline([("f", FrequencyEncoder()), ("sc", StandardScaler())]) if linear
                             else FrequencyEncoder(), ["director_clean"]))
        te = TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=42)
        transformers.append(("dir_te", Pipeline([("te", te), ("sc", StandardScaler())]) if linear else te,
                             ["director_clean"]))
    if "tfidf" in groups:
        for name, col in [("kw", "keywords_clean"), ("ov", "overview_clean")]:
            transformers.append((name, Pipeline([
                ("tfidf", TfidfVectorizer(min_df=5, max_df=0.5, stop_words="english", sublinear_tf=True)),
                ("svd", TruncatedSVD(n_components=20, random_state=42)),
            ]), col))

    return ColumnTransformer(transformers, verbose_feature_names_out=True)
