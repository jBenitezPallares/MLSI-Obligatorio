"""Arma el zip de entrega (desde la raíz del repo): python reports/make_zip.py
Incluye informe.pdf, README, notebooks, src, results y requirements.txt. Excluye .venv, data, .git y caches."""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "entrega" / "MLSI_Obligatorio_2026S2_324592_JuanPabloBenitez.zip"
INCLUDE_DIRS = ["notebooks", "src", "results", "reports"]
INCLUDE_FILES = ["README.md", "requirements.txt"]
SKIP_PARTS = {"__pycache__", ".ipynb_checkpoints", "figures"}
SKIP_NAMES = {".gitkeep", "informe.html", "guia_defensa.md", "informe.pdf", "documentacion.html", "documentacion.pdf"}

OUT.parent.mkdir(exist_ok=True)
with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(ROOT / "reports" / "informe.pdf", "informe.pdf")
    for f in INCLUDE_FILES:
        z.write(ROOT / f, f)
    for d in INCLUDE_DIRS:
        for p in sorted((ROOT / d).rglob("*")):
            if p.is_file() and not (SKIP_PARTS & set(p.parts)) and p.name not in SKIP_NAMES:
                z.write(p, p.relative_to(ROOT).as_posix())
print("Zip:", OUT, f"{OUT.stat().st_size / 1e6:.2f} MB")
