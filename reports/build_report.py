"""Genera el informe en PDF.

Uso (desde la raíz del repo, con el entorno activado):
    python reports/build_report.py

Pasos: (1) extrae las figuras de los notebooks ya ejecutados a reports/figures/, (2) arma las tablas a partir de results/,
(3) completa reports/informe_template.html -> reports/informe.html, (4) imprime a PDF con Chrome/Edge (headless).
El texto del informe se edita en `informe_template.html`.
"""
import base64
import html
import json
import subprocess
import sys
from pathlib import Path

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REP = ROOT / "reports"
RES = ROOT / "results"

# (notebook, índice de celda, nombre de archivo)
FIGURES = [
    ("01_eda", 10, "fig1_objetivo_genero.png"),
    ("01_eda", 33, "fig2_correlacion.png"),
    ("02_preprocesamiento_features", 5, "fig3_ablacion.png"),
    ("02_preprocesamiento_features", 9, "fig4_permutacion.png"),
    ("03_modelos_binarios", 12, "fig5_roc.png"),
    ("03_modelos_binarios", 13, "fig6_confusion_10modelos.png"),
    ("04_stacking", 8, "fig7_stacking_folds.png"),
    ("04_stacking", 12, "fig8_confusion_stacking.png"),
    ("05_nlp_genero", 17, "fig9_confusion_genero.png"),
    ("05_nlp_genero", 22, "fig10_recall_desbalance.png"),
    ("02b_transformaciones_atipicos", 8, "fig11_transformaciones.png"),
    ("03b_modelos_adicionales", 6, "fig12_confusion_extra.png"),
]
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]


def extract_figures():
    (REP / "figures").mkdir(exist_ok=True)
    for nb_name, idx, fname in FIGURES:
        nb = nbformat.read(ROOT / "notebooks" / f"{nb_name}.ipynb", 4)
        for out in nb.cells[idx].outputs:
            if "image/png" in out.get("data", {}):
                (REP / "figures" / fname).write_bytes(base64.b64decode(out["data"]["image/png"]))
                break
        else:
            sys.exit(f"No se encontró imagen en {nb_name} celda {idx}")


def table(df, fmt=None, cls=""):
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            cells.append(f"<td>{fmt[c](v) if c in fmt else html.escape(str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


dc = lambda s: str(s).replace(".", ",")  # coma decimal (convención del informe)
f4 = lambda v: dc(f"{v:.4f}")
f3 = lambda v: dc(f"{v:.3f}")


def t_ablation():
    a = pd.read_csv(RES / "feature_ablation_cumulative.csv")
    p = a.pivot(index="paso", columns="modelo", values="auc")
    order = ["base"] + [i for i in p.index if i != "base"]
    steps = ["base", "+zero_nan", "+date", "+text_stats", "+categorical", "+director", "+ratios", "+tfidf"]
    p = p.reindex(steps)
    d = pd.read_csv(RES / "feature_ablation_drop_one.csv").pivot(index="sin_grupo", columns="modelo", values="delta")
    d.columns = [c.encode("latin1", "ignore").decode("latin1") if "Log" in c else c for c in d.columns]
    out = pd.DataFrame({"Paso (grupo agregado)": steps,
                        "AUC LightGBM": p["LightGBM"].values,
                        "Δ LightGBM": p["LightGBM"].diff().values,
                        "AUC Reg. Log.": p[[c for c in p.columns if "Log" in c][0]].values,
                        "Δ Reg. Log.": p[[c for c in p.columns if "Log" in c][0]].diff().values})
    sgn = lambda v: "" if pd.isna(v) else dc(f"{v:+.4f}").replace("-", "−")
    return table(out, {"AUC LightGBM": f4, "AUC Reg. Log.": f4, "Δ LightGBM": sgn, "Δ Reg. Log.": sgn})


def t_transf():
    r = pd.read_csv(RES / "transformations_effect.csv")
    rows = []
    for m in r["modelo"].unique():
        g = r[r["modelo"] == m].set_index("configuración")
        row = {"Modelo": m, "A: AUC": f4(g.loc["A.", "auc_cv"])}
        for k in "BCD":
            key = f"{k}."
            if key not in g.index:
                row[k] = "—"
                continue
            x = g.loc[key]
            star = "*" if pd.notna(x["p_wilcoxon"]) and x["p_wilcoxon"] < 0.05 else ""
            row[f"{k}: Δ AUC"] = dc(f"{x['dif_vs_A']:+.4f}").replace("-", "−") + f" ({int(x['folds_mejor_que_A (de 10)'])}){star}"
        rows.append(row)
    out = pd.DataFrame(rows).fillna("—")
    out = out[["Modelo", "A: AUC", "B: Δ AUC", "C: Δ AUC", "D: Δ AUC"]]
    return table(out)


def t_models():
    h = pd.concat([pd.read_csv(RES / "binary_models_holdout.csv"),
                   pd.read_csv(RES / "binary_models_extra_holdout.csv").assign(extra=True)], ignore_index=True)
    h["extra"] = h["extra"].fillna(False).astype(bool)
    h = h.sort_values("cv_auc", ascending=False).reset_index(drop=True)
    h["modelo"] = [m + " †" if e else m for m, e in zip(h["modelo"], h["extra"])]
    out = h[["modelo", "cv_auc", "cv_std", "auc_holdout", "accuracy", "precision", "recall", "f1"]]
    out.columns = ["Modelo", "AUC CV", "± std", "AUC hold-out", "Accuracy", "Precision", "Recall", "F1"]
    return table(out, {c: f3 for c in out.columns[1:]})


def t_stack():
    c = pd.read_csv(RES / "stacking_cv.csv")[["modelo", "auc_cv", "std"]]
    h = pd.read_csv(RES / "stacking_holdout.csv")
    m = c.merge(h, on="modelo")
    out = m[["modelo", "auc_cv", "std", "auc_holdout", "accuracy", "precision", "recall", "f1"]]
    out.columns = ["Modelo", "AUC CV 5x2", "± std", "AUC hold-out", "Accuracy", "Precision", "Recall", "F1"]
    return table(out, {c: f3 for c in out.columns[1:]})


def t_genre():
    h = pd.read_csv(RES / "genre_models_holdout.csv")
    out = h[["modelo", "f1_macro_cv", "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]]
    out.columns = ["Modelo", "Macro-F1 CV", "Accuracy", "Precision macro", "Recall macro", "Macro-F1 hold-out", "F1 ponderado"]
    return table(out, {c: f3 for c in out.columns[1:]})


def t_genre_class():
    r = pd.read_csv(RES / "genre_per_class.csv", index_col=0)
    r = r.drop(["accuracy", "weighted avg"], errors="ignore")
    out = r.reset_index()
    out.columns = ["Clase", "Precision", "Recall", "F1", "Soporte"]
    return table(out, {"Precision": f3, "Recall": f3, "F1": f3, "Soporte": lambda v: str(int(v))})


def annex_tables(files, with_train):
    parts = []
    for title, fname in files:
        d = pd.read_csv(RES / "hparams" / fname).sort_values("rank_test_score").head(5)
        pcols = [c for c in d.columns if c.startswith("param_")]
        out = d[pcols].copy()
        out.columns = [c.replace("param_model__", "").replace("param_features__overview__", "ov_") for c in pcols]
        for c in out.columns:
            out[c] = out[c].map(lambda v: "None" if pd.isna(v) else (dc(f"{v:.4g}") if isinstance(v, float) else str(v)))
        out["media CV"] = d["mean_test_score"].map(f4).values
        out["std CV"] = d["std_test_score"].map(f4).values
        if with_train:
            out["media train"] = d["mean_train_score"].map(f4).values
        rng = pd.read_csv(RES / "hparams" / fname).mean_test_score
        parts.append(f"<h4>{html.escape(title)} <span class='small'>(rango en {len(rng)} configuraciones: {dc(f"{rng.min():.3f}")} a {dc(f"{rng.max():.3f}")})</span></h4>" + table(out, cls="small"))
    return "\n".join(parts)


def main():
    extract_figures()
    binary = [("Regresión Logística", "Logistic_Regression.csv"), ("KNN", "KNN.csv"), ("Naive Bayes", "Naive_Bayes.csv"),
              ("Árbol de decisión", "Decision_Tree.csv"), ("Random Forest", "Random_Forest.csv"), ("Extra Trees", "Extra_Trees.csv"),
              ("SVM (RBF)", "SVM_RBF.csv"), ("MLP", "MLP.csv"), ("LightGBM", "LightGBM.csv"), ("XGBoost", "XGBoost.csv"),
              ("AdaBoost †", "extra_AdaBoost.csv"), ("Gradient Boosting †", "extra_Gradient_Boosting.csv"),
              ("Hist Gradient Boosting †", "extra_Hist_Gradient_Boosting.csv"), ("LDA †", "extra_LDA.csv"), ("Bagging †", "extra_Bagging.csv")]
    genre = [("Regresión Logística (género)", "genre_Logistic_Regression.csv"), ("SVM lineal (género)", "genre_Linear_SVM.csv"),
             ("Complement NB (género)", "genre_Complement_NB.csv"), ("LightGBM (género)", "genre_LightGBM.csv")]
    subs = {"{{T_ABL}}": t_ablation(), "{{T_MODELS}}": t_models(), "{{T_TRANSF}}": t_transf(), "{{T_STACK}}": t_stack(), "{{T_GENRE}}": t_genre(),
            "{{T_GENRE_CLASS}}": t_genre_class(), "{{ANNEX_BINARY}}": annex_tables(binary, True),
            "{{ANNEX_GENRE}}": annex_tables(genre, False)}
    text = (REP / "informe_template.html").read_text(encoding="utf-8")
    for k, v in subs.items():
        text = text.replace(k, v)
    out_html = REP / "informe.html"
    out_html.write_text(text, encoding="utf-8")
    pdf = REP / "informe.pdf"
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if not browser:
        sys.exit("No se encontró Chrome ni Edge; abrí reports/informe.html y usá Imprimir > Guardar como PDF.")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", out_html.as_uri()],
                   check=True, capture_output=True, timeout=180)
    print("PDF generado:", pdf)


if __name__ == "__main__":
    main()
