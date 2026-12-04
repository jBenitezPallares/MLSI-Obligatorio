# Guía para la defensa oral (10/12/2026)

> Objetivo: que puedan explicar **con sus palabras** cada decisión del trabajo. La defensa es obligatoria y eliminatoria.
> Esta guía resume qué se hizo, por qué, cómo se verificó y qué preguntas son probables. Úsenla para estudiar el código y los notebooks, no para recitarla.

## 1. El trabajo en 1 minuto

- Dos tareas sobre películas: **binaria** (`opinion`, evaluada en Kaggle con AUC) y **multiclase** (`main_genre_top10`, con NLP).
- Se exploraron los datos, se limpiaron y se crearon variables; se compararon 10 algoritmos con búsqueda de hiperparámetros; se hizo un **Stacking** como componente de investigación; se resolvió el género con TF-IDF.
- Resultados: binaria AUC ≈ 0,84 en validación (Kaggle público del SVM: 0,821); género macro-F1 ≈ 0,32.
- Lo más honesto que pueden decir: **las diferencias entre los mejores modelos son chicas, menores que el ruido de la validación.**

## 2. Qué hicimos en cada etapa (y por qué)

### EDA (`01_eda.ipynb`)
- **Ceros en `budget`/`revenue`/`runtime` = dato desconocido**, no cero real. Se tratan como faltantes y se agrega un indicador, porque el hecho de que falten también se asocia con la opinión.
- **Variables con cola larga** → `log1p` en modelos sensibles a la escala. Los atípicos no se eliminan: son éxitos de taquilla reales.
- **`director` tiene 1942 valores** (66% aparece una vez; solo 55% de los de test están en train) → no se puede usar one-hot.
- `opinion` está balanceada; el género no (por eso macro-F1).

### Preprocesamiento y features (`02_...`)
- Todo lo que aprende de los datos está **dentro del `Pipeline`** → en CV se ajusta solo con el fold de entrenamiento (sin fuga).
- **Ablación**: se agrega (o quita) un grupo de features a la vez y se mira el AUC en CV. Lo que más ayudó: género + idioma (+0,025), fecha, y tratar los ceros como faltantes (en la logística).
- `text_stats` no ayudó y se descartó.

### Transformaciones y atípicos (`02b_...`)
- Se midió el efecto de `log1p` y del recorte p1–p99 (CV 5×2, mismos folds, Wilcoxon pareado). Conclusión honesta: `log1p` solo ayuda claramente al MLP; neutra en logística/SVM/KNN y nula en árboles. El recorte de atípicos mejora un poco logística y SVM (+0,005 y +0,003), pero son ganancias menores que el desvío entre folds, por eso no se rehízo el pipeline. Limitación: los hiperparámetros se tunearon con la configuración original.

### Modelos (`03_...` y `03b_...`)
- 10 algoritmos en el 03 y 5 más en el 03b (AdaBoost, GB, HistGB, LDA, Bagging) con el mismo protocolo; ninguno supera al top 3, así que los modelos base del stacking no cambian.
- 10 algoritmos, `RandomizedSearchCV` de 5 folds con AUC, 12–30 configuraciones cada uno.
- Hold-out del 20% que se usa **una sola vez** por modelo.
- SVM, XGBoost y LightGBM empatan (≈0,84). Se eligió por la regla "mejor AUC de CV", no por el hold-out.
- Los boosting sobreajustan (AUC de train ≈0,999 vs 0,84 de validación).

### Stacking (`04_...`)
- Combina LR + SVM + LightGBM con un meta-modelo logístico entrenado sobre predicciones *out-of-fold*.
- Mejora +0,0075 AUC en CV (gana en los 10 folds) pero en el hold-out el intervalo de confianza de la diferencia incluye el cero.
- Casi toda la ganancia viene de **combinar** (el promedio simple ya da +0,006), no de **aprender a combinar**.

### Género (`05_...`)
- TF-IDF (unigramas y bigramas) de `overview` y `keywords` + metadatos; regresión logística con `class_weight='balanced'`.
- Macro-F1 como métrica de selección. Balancear baja la accuracy (0,461 → 0,442) pero sube el macro-F1 (0,276 → 0,317).
- Romance y Fantasy casi no se detectan; Drama↔Comedy se confunden mucho.

## 3. Preguntas probables y cómo responderlas

**¿Qué es el AUC y por qué se sube la probabilidad y no la clase?**
Es la probabilidad de que el modelo ponga un positivo por encima de un negativo elegidos al azar. Solo depende del *orden* de las probabilidades; si subís 0/1 se pierde información de ranking y el AUC baja.

**¿Qué es la fuga de datos (data leakage) y cómo la evitaron?**
Que información del conjunto de validación influya en el entrenamiento. Se evitó metiendo imputación, escalado, encodings y TF-IDF dentro del `Pipeline`, que se ajusta por fold. El `TargetEncoder` además usa CV interna.

**¿Por qué CV y además hold-out?**
La CV elige y ajusta; el hold-out es una verificación final que no se usó para decidir. Con una sola partición el resultado es ruidoso (la logística dio 0,825 en CV y 0,808 en hold-out).

**¿Por qué el score de Kaggle (0,821) es menor que el de validación (0,84)?**
El score público se calcula sobre una parte del test y es ruidoso; 0,821 cae dentro del intervalo de confianza del hold-out ([0,819; 0,873]). No hay señal de fuga.

**¿Por qué eligieron ese modelo final y no el que tuvo mejor número en otro lado?**
Porque se fijó la regla antes de mirar el hold-out (mejor AUC de CV), y las diferencias son del orden del ruido. Hay que decir explícitamente que la elección entre SVM, boosting y stacking descansa en diferencias pequeñas.

**¿Para qué sirve el stacking y por qué mejora poco?**
Combina modelos de familias distintas; mejora si cometen errores distintos. Sus probabilidades tienen correlaciones de 0,86–0,96 (poca diversidad), por eso la ganancia es chica. El x5 no mejora al x3.

**¿Qué es el overfitting y cómo lo vieron?**
Que el modelo memorice el entrenamiento. Se ve en la brecha entre el AUC de train (≈0,999 en LightGBM/XGBoost) y el de validación (≈0,84). Se mitiga con regularización, menos profundidad o menos árboles.

**¿Qué hace `class_weight='balanced'`?**
Pondera cada clase inversamente a su frecuencia, para que los errores en clases chicas pesen más. Sube el recall de las minoritarias a costa de algo de accuracy.

**¿Por qué macro-F1 en el género y no accuracy?**
La accuracy premia acertar las clases grandes (siempre predecir "Drama" da 0,25 de accuracy pero 0,04 de macro-F1). El macro-F1 promedia el F1 de las 11 clases por igual.

**¿Qué es TF-IDF?**
Pondera cada palabra por cuán frecuente es en el documento y cuán rara es en el corpus: las palabras comunes pesan poco, las distintivas pesan más.

**¿Qué es el target encoding y por qué es riesgoso?**
Reemplaza una categoría por el promedio de la variable objetivo en esa categoría. Es riesgoso porque "filtra" la etiqueta; por eso se suaviza y se calcula con CV interna.

**¿Qué es una ablación?**
Medir cuánto cambia el desempeño al agregar o quitar una parte del sistema (aquí, grupos de variables).

**¿Qué hace C y gamma en el SVM?**
C: cuánto se penalizan los errores (alto → frontera más ajustada, más sobreajuste). Gamma: alcance del kernel RBF (alto → frontera más local). En la búsqueda el AUC varió de 0,73 a 0,84 según la combinación.

## 4. Debilidades que deben conocer (y admitir si preguntan)

1. **Diferencias chicas.** SVM/XGBoost/LightGBM/Stacking están dentro del ruido de la validación. No se puede afirmar que uno sea realmente mejor.
2. **La selección de grupos de features usó todo el train**, incluidas las filas que después fueron hold-out (notebook 02). El efecto esperado es pequeño, pero existe.
3. **Hiperparámetros tuneados en el mismo 80%** que se usó para comparar modelos: optimismo leve, común a todos.
4. **Pocas configuraciones por modelo** (12–30): puede haber margen de mejora.
5. **Importancia por permutación** de un solo hold-out: orientativa.
6. **Género:** el texto aporta señal limitada (macro-F1 ≈0,32). No se probaron *embeddings* preentrenados ni `director`.
7. **Se usaron las etiquetas de `movies_test.csv`** solo para evaluar el modelo de género, sin tomar decisiones con ellas. Confirmar con los docentes.
8. **Uso de IA:** el código y el borrador fueron generados con ayuda de Claude Code. Tienen que poder explicar todo y completar el Anexo B con su propia verificación.

## 5. Qué estudiar antes de la defensa

- Leer **cada notebook de arriba a abajo** y poder explicar cada celda con sus palabras.
- Abrir `src/features.py` y entender `engineer()` y `make_preprocessor()`: qué aprende de los datos y qué no.
- Repasar: AUC-ROC, validación cruzada, hold-out, overfitting, leakage, regularización, stacking, TF-IDF, macro/micro-F1, matriz de confusión.
- Correr un notebook completo (por ejemplo el 02) para ver que reproducen los números.
- Estimar qué modelo les gustaría defender como final y por qué.

## 6. Checklist de entrega (9/12 hasta las 21:00)

- [ ] Completar nombres y números de estudiante en la carátula.
- [ ] Subir el CSV del stacking a Kaggle y poner el score en el informe (sección 4.3 y 6).
- [ ] Completar la verificación y la revisión de referencias en el Anexo B.
- [ ] Regenerar el PDF: `python reports/build_report.py`.
- [ ] Los 7 notebooks (01, 02, 02b, 03, 03b, 04, 05), ejecutados y sin errores.
- [ ] Zip < 40 MB con: `informe.pdf`, `notebooks/`, `src/`, `results/`, `requirements.txt`. **No** incluir `.venv/`. Los datos (`data/`) son opcionales: pesan poco, pero conviene revisar si las reglas de la competencia permiten redistribuirlos.
- [ ] Un solo archivo por grupo, subido a Gestión antes de las 21:00 (se recomienda hacerlo con margen).
