"""Genera la documentación del obligatorio en PDF (estilo del documento de Edison, contenido de MLSI).

Uso (desde la raíz del repo, con el entorno activado):
    python reports/build_documentacion.py

Reutiliza las tablas y figuras de build_report.py. Arma el índice con los números de página reales
(construye el PDF, mide en qué página cae cada título y lo vuelve a construir).
El texto se edita en `documentacion_template.html`.
"""
import html
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_report as br  # noqa: E402

REP = br.REP
TEMPLATE = REP / "documentacion_template.html"
OUT_HTML = REP / "documentacion.html"
OUT_PDF = REP / "documentacion.pdf"

BOX = 'fill="#ffffc8" stroke="#555" stroke-width="1"'
FONT = 'font-family="Calibri, Carlito, Arial, sans-serif"'


def box(x, y, w, h, lines, bold_first=True, size=11):
    out = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" {BOX}/>']
    n = len(lines)
    top = y + h / 2 - (n - 1) * (size + 2) / 2 + size / 3
    for i, t in enumerate(lines):
        weight = ' font-weight="700"' if (bold_first and i == 0) else ""
        out.append(f'<text x="{x + w / 2}" y="{top + i * (size + 2)}" text-anchor="middle" font-size="{size}"{weight} {FONT}>{html.escape(t)}</text>')
    return "\n".join(out)


def arrow(points, dashed=False, label=None, lx=0, ly=0):
    pts = " ".join(f"{x},{y}" for x, y in points)
    dash = ' stroke-dasharray="4,3"' if dashed else ""
    s = f'<polyline points="{pts}" fill="none" stroke="#222" stroke-width="1.1"{dash} marker-end="url(#ah)"/>'
    if label:
        s += f'<text x="{lx}" y="{ly}" font-size="10" {FONT} fill="#222">{html.escape(label)}</text>'
    return s


DEFS = '<defs><marker id="ah" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#222"/></marker></defs>'


def fig_arquitectura():
    nbs = ["01_eda", "02_preprocesamiento", "02b_transformaciones", "03_modelos", "03b_adicionales", "04_stacking", "05_nlp_genero"]
    parts = [f'<svg viewBox="0 0 770 330" xmlns="http://www.w3.org/2000/svg" width="100%">{DEFS}',
             '<rect x="2" y="2" width="766" height="326" fill="none" stroke="#333"/>',
             f'<text x="10" y="17" font-size="10.5" font-weight="700" {FONT}>cmp Código, datos y resultados</text>',
             '<rect x="8" y="28" width="754" height="62" fill="none" stroke="#777" stroke-dasharray="3,3"/>',
             f'<text x="14" y="42" font-size="10" {FONT} fill="#333">notebooks/ (se ejecutan en orden)</text>']
    centers = []
    for i, n in enumerate(nbs):
        x = 14 + i * 106
        parts.append(box(x, 50, 100, 34, [n], bold_first=False, size=10))
        centers.append(x + 50)
    mods = {"features": (60, 190), "modeling": (290, 190), "nlp": (520, 190)}
    names = {"features": ["src/features.py", "engineer, preprocesador"], "modeling": ["src/modeling.py", "modelos y búsqueda"], "nlp": ["src/nlp.py", "texto del género"]}
    for k, (x, w) in mods.items():
        parts.append(box(x, 140, w, 44, names[k], size=10.5))
    link = {1: "features", 2: "features", 3: "modeling", 4: "modeling", 5: "modeling", 6: "nlp"}
    for i, m in link.items():
        x, w = mods[m]
        tx = x + w / 2 + (i % 3 - 1) * 40
        parts.append(arrow([(centers[i], 84), (tx, 140)], dashed=True))
    parts.append(box(10, 250, 200, 50, ["data/raw/", "movies_train.csv, movies_test.csv"], size=10.5))
    parts.append(box(290, 250, 200, 50, ["results/", "tablas y envíos de Kaggle"], size=10.5))
    parts.append(box(540, 250, 220, 56, ["reports/", "build_report.py → informe.pdf", "make_zip.py → zip de entrega"], size=10))
    parts.append(arrow([(30, 250), (30, 90)], label="leen", lx=34, ly=210))
    parts.append(arrow([(272, 90), (272, 250)], label="escriben", lx=276, ly=215))
    parts.append(arrow([(490, 275), (540, 275)], label="tablas", lx=494, ly=268))
    parts.append("</svg>")
    return "\n".join(parts)


def fig_protocolo():
    p = [f'<svg viewBox="0 0 780 270" xmlns="http://www.w3.org/2000/svg" width="100%">{DEFS}',
         '<rect x="2" y="2" width="776" height="266" fill="none" stroke="#333"/>',
         f'<text x="10" y="17" font-size="10.5" font-weight="700" {FONT}>act Validación y selección (tarea binaria)</text>']
    p.append(box(14, 40, 140, 46, ["movies_train.csv", "3602 películas"], size=10.5))
    p.append(box(190, 40, 170, 46, ["Separar 80% / 20%", "estratificado, semilla 42"], size=10.5))
    p.append(box(570, 40, 170, 46, ["Hold-out: 721", "se usa una vez por modelo"], size=10.5))
    p.append(box(190, 120, 170, 46, ["Desarrollo: 2881", "elige modelos e hiperparámetros"], size=10.5))
    p.append(box(395, 120, 150, 46, ["RandomizedSearchCV", "5 folds, AUC, Pipeline"], size=10.5))
    p.append(box(570, 120, 170, 46, ["Mejor configuración", "de cada algoritmo"], size=10.5))
    p.append(box(570, 205, 170, 50, ["Evaluación en hold-out", "accuracy, precision, recall,", "F1, AUC y matriz"], size=10))
    p.append(box(380, 205, 165, 50, ["Elección del modelo final", "por CV y comparación", "fold a fold (Wilcoxon)"], size=10))
    p.append(box(190, 205, 150, 50, ["Reentrenar con todo", "el train, predecir test", "y enviar a Kaggle"], size=10))
    p.append(arrow([(154, 63), (190, 63)]))
    p.append(arrow([(360, 63), (570, 63)], label="20%", lx=455, ly=57))
    p.append(arrow([(275, 86), (275, 120)], label="80%", lx=280, ly=107))
    p.append(arrow([(360, 143), (395, 143)]))
    p.append(arrow([(545, 143), (570, 143)]))
    p.append(arrow([(655, 166), (655, 205)]))
    p.append(arrow([(740, 63), (762, 63), (762, 230), (740, 230)]))
    p.append(arrow([(570, 230), (545, 230)]))
    p.append(arrow([(380, 230), (340, 230)]))
    p.append("</svg>")
    return "\n".join(p)


def headings():
    """(nivel, texto) de los títulos que van al índice."""
    text = TEMPLATE.read_text(encoding="utf-8")
    text = text[text.index("<!-- ============ 1 ============ -->"):]
    out = []
    for m in re.finditer(r"<h([12])>(.*?)</h\1>", text):
        lvl, t = int(m.group(1)), re.sub(r"<[^>]+>", "", m.group(2))
        t = html.unescape(t)
        if lvl == 2 and not t[0].isdigit():
            continue
        out.append((lvl, t))
    return out


def toc_html(pages):
    rows = []
    for lvl, t in headings():
        cls = "" if lvl == 1 else " sub"
        pg = pages.get(t, "")
        rows.append(f'<div class="{cls.strip()}"><span class="t">{html.escape(t)}</span><span class="d"></span><span class="n">{pg}</span></div>')
    return "\n".join(rows)


def build_pdf(pages, body_pages):
    text = TEMPLATE.read_text(encoding="utf-8")
    binary = [("Regresión Logística", "Logistic_Regression.csv"), ("KNN", "KNN.csv"), ("Naive Bayes", "Naive_Bayes.csv"),
              ("Árbol de decisión", "Decision_Tree.csv"), ("Random Forest", "Random_Forest.csv"), ("Extra Trees", "Extra_Trees.csv"),
              ("SVM (RBF)", "SVM_RBF.csv"), ("MLP", "MLP.csv"), ("LightGBM", "LightGBM.csv"), ("XGBoost", "XGBoost.csv"),
              ("AdaBoost †", "extra_AdaBoost.csv"), ("Gradient Boosting †", "extra_Gradient_Boosting.csv"),
              ("Hist Gradient Boosting †", "extra_Hist_Gradient_Boosting.csv"), ("LDA †", "extra_LDA.csv"), ("Bagging †", "extra_Bagging.csv")]
    genre = [("Regresión Logística (género)", "genre_Logistic_Regression.csv"), ("SVM lineal (género)", "genre_Linear_SVM.csv"),
             ("Complement NB (género)", "genre_Complement_NB.csv"), ("LightGBM (género)", "genre_LightGBM.csv")]
    subs = {"{{TOC}}": toc_html(pages), "{{BODY_PAGES}}": str(body_pages), "{{FIG_ARQ}}": fig_arquitectura(), "{{FIG_PROT}}": fig_protocolo(),
            "{{T_TRANSF}}": br.t_transf(), "{{T_ABL}}": br.t_ablation(), "{{T_MODELS}}": br.t_models(), "{{T_STACK}}": br.t_stack(),
            "{{T_GENRE}}": br.t_genre(), "{{T_GENRE_CLASS}}": br.t_genre_class(),
            "{{ANNEX_BINARY}}": br.annex_tables(binary, True), "{{ANNEX_GENRE}}": br.annex_tables(genre, False)}
    for k, v in subs.items():
        text = text.replace(k, v)
    # las tablas numéricas se centran (clase "num"); la de transformaciones y las de resultados usan el mismo estilo
    text = text.replace('<table class="">', '<table class="num">')
    OUT_HTML.write_text(text, encoding="utf-8")
    browser = next((b for b in br.BROWSERS if Path(b).exists()), None)
    if not browser:
        sys.exit("No se encontró Chrome ni Edge.")
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()],
                   check=True, capture_output=True, timeout=180)


def measure():
    """Devuelve ({título: página}, cantidad de páginas del cuerpo, total de páginas)."""
    raw = subprocess.run(["pdftotext", "-layout", "-enc", "UTF-8", str(OUT_PDF), "-"], check=True, capture_output=True).stdout.decode("utf-8")
    pages_txt = raw.split("\f")
    if pages_txt and not pages_txt[-1].strip():
        pages_txt = pages_txt[:-1]
    found, start = {}, 2  # se saltan carátula e índice (páginas 1 y 2)
    for lvl, t in headings():
        key = t[:28]
        for i in range(start, len(pages_txt)):
            if any(l.strip().startswith(key) for l in pages_txt[i].splitlines()):
                found[t] = i + 1
                start = i
                break
    annex = next((found[t] for lvl, t in headings() if t.startswith("Anexo A")), len(pages_txt) + 1)
    return found, annex - 3, len(pages_txt)


def main():
    br.extract_figures()
    pages, body = {}, "?"
    for _ in range(3):
        build_pdf(pages, body)
        new_pages, new_body, total = measure()
        if new_pages == pages and str(new_body) == str(body):
            break
        pages, body = new_pages, new_body
    print(f"PDF generado: {OUT_PDF} ({total} páginas; cuerpo de {body}; títulos sin ubicar: "
          f"{[t for _, t in headings() if t not in pages]})")


if __name__ == "__main__":
    main()
