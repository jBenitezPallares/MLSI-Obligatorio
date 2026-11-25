"""Catálogo de modelos e hiperparámetros para la tarea binaria (`opinion`).

Cada entrada: nombre -> (tipo de preprocesador, estimador, distribución de hiperparámetros, n_iter).
Los hiperparámetros llevan el prefijo `model__` porque se buscan sobre un Pipeline(pre -> model).
"""
from lightgbm import LGBMClassifier
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .features import FINAL_GROUPS, make_preprocessor

SEED = 42


def model_zoo():
    return {
        "Logistic Regression": ("linear", LogisticRegression(max_iter=5000), {
            "model__C": loguniform(1e-3, 1e2)}, 20),
        "KNN": ("linear", KNeighborsClassifier(), {
            "model__n_neighbors": randint(5, 80), "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]}, 20),
        "Naive Bayes": ("linear", GaussianNB(), {
            "model__var_smoothing": loguniform(1e-9, 1e-1)}, 15),
        "Decision Tree": ("tree", DecisionTreeClassifier(random_state=SEED), {
            "model__max_depth": randint(2, 12), "model__min_samples_leaf": randint(5, 60),
            "model__criterion": ["gini", "entropy"]}, 25),
        "Random Forest": ("tree", RandomForestClassifier(random_state=SEED, n_jobs=1), {
            "model__n_estimators": randint(200, 500), "model__max_depth": [None, 6, 10, 15],
            "model__min_samples_leaf": randint(1, 15), "model__max_features": ["sqrt", 0.3, 0.5]}, 20),
        "Extra Trees": ("tree", ExtraTreesClassifier(random_state=SEED, n_jobs=1), {
            "model__n_estimators": randint(200, 500), "model__max_depth": [None, 8, 12, 20],
            "model__min_samples_leaf": randint(1, 15), "model__max_features": ["sqrt", 0.3, 0.5]}, 20),
        "SVM (RBF)": ("linear", SVC(kernel="rbf", probability=True, random_state=SEED), {
            "model__C": loguniform(0.1, 100), "model__gamma": loguniform(1e-4, 1e-1)}, 12),
        "MLP": ("linear", MLPClassifier(max_iter=600, early_stopping=True, random_state=SEED), {
            "model__hidden_layer_sizes": [(32,), (64,), (64, 32)], "model__alpha": loguniform(1e-5, 1e-1),
            "model__learning_rate_init": loguniform(1e-4, 1e-2)}, 12),
        "LightGBM": ("tree", LGBMClassifier(random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1), {
            "model__n_estimators": randint(100, 600), "model__learning_rate": loguniform(0.01, 0.1),
            "model__num_leaves": randint(4, 40), "model__min_child_samples": randint(5, 60),
            "model__subsample": uniform(0.6, 0.4), "model__colsample_bytree": uniform(0.5, 0.5),
            "model__reg_lambda": loguniform(1e-3, 10)}, 30),
        "XGBoost": ("tree", XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss"), {
            "model__n_estimators": randint(100, 600), "model__learning_rate": loguniform(0.01, 0.1),
            "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
            "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 10),
            "model__reg_lambda": loguniform(1e-3, 10)}, 30),
    }


def dummy_baseline():
    return Pipeline([("pre", make_preprocessor("tree", FINAL_GROUPS)),
                     ("model", DummyClassifier(strategy="prior"))])


def build_pipeline(kind, estimator):
    return Pipeline([("pre", make_preprocessor(kind, FINAL_GROUPS)), ("model", estimator)])


def tuned_pipeline(name, params_path="../results/best_params_binary.json"):
    """Reconstruye el pipeline de `name` con los mejores hiperparámetros guardados por 03_modelos_binarios."""
    import json
    kind, est, _, _ = model_zoo()[name]
    params = json.load(open(params_path))[name]
    if "hidden_layer_sizes" in params:  # JSON guarda tuplas como listas
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
    return build_pipeline(kind, est.set_params(**params))
