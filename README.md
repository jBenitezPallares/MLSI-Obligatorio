# Obligatorio MLSI 2026 S2 — Juan Pablo Benitez (324592), grupo M6B

Clasificación de películas: `opinion` (binaria, competencia Kaggle) y `main_genre_top10` (multiclase, NLP).

## Contenido
- `informe.pdf` — informe (el cuerpo no supera las 12 páginas).
- `notebooks/` — código con las celdas ya ejecutadas, en orden:
  1. `01_eda.ipynb` — análisis exploratorio y calidad de datos
  2. `02_preprocesamiento_features.ipynb` — preprocesamiento, feature engineering y ablaciones
  3. `02b_transformaciones_atipicos.ipynb` — efecto medido de `log1p` y del recorte de atípicos
  4. `03_modelos_binarios.ipynb` — 10 modelos, búsqueda de hiperparámetros, evaluación y envío a Kaggle
  5. `03b_modelos_adicionales.ipynb` — 5 algoritmos más (AdaBoost, Gradient Boosting, Histogram Gradient Boosting, LDA, Bagging)
  6. `04_stacking.ipynb` — componente de investigación (Stacking Classifier)
  7. `05_nlp_genero.ipynb` — clasificación multiclase del género
- `src/` — código reutilizable (`features.py`, `modeling.py`, `nlp.py`).
- `results/` — tablas de resultados y archivos de envío a Kaggle (`submission_binary_SVM_(RBF).csv`, `submission_binary_stacking_x3.csv`).
- `reports/` — plantilla del informe y script que lo genera (`build_report.py`).
- `requirements.txt` — versiones exactas de las librerías (Python 3.12).

## Cómo reproducir
1. Crear un entorno con Python 3.12 e instalar: `pip install -r requirements.txt`.
2. Descargar `movies_train.csv` y `movies_test.csv` de la competencia de Kaggle (`mlsi-segundo-semestre-2026`) y colocarlos en `data/raw/`.
3. Ejecutar los notebooks en orden desde la carpeta `notebooks/` (las semillas están fijadas).

Resultados principales: modelo final = Stacking (regresión logística + SVM RBF + LightGBM), score público de Kaggle 0,82924.
