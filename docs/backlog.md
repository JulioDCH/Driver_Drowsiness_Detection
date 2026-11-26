# Backlog del proyecto

Sistema de detección de somnolencia en conductores mediante Deep Learning, organizado en cinco sprints secuenciales.

**Estado actual:** los cinco sprints están completados.

## Resumen de sprints

| Sprint | Objetivo | Estado |
|---|---|---|
| 1 | Entorno reproducible, auditoría de datos y splits sin fuga | Completado |
| 2 | Etapa A: preprocesado y clasificación de ojos/boca | Completado |
| 3 | Etapa B: extracción de features faciales y baseline EAR/MAR | Completado |
| 4 | Modelos temporales y ablaciones de features | Completado |
| 5 | Generalización, evaluación final, demo y documentación | Completado |

## Sprint 1 - Entorno, datos y splits (COMPLETADO)

**Objetivo:** dejar un entorno reproducible y un conjunto de datos auditado con particiones libres de fuga.

| ID | Tarea | Estado | Evidencia |
|---|---|---|---|
| S1-01 | Crear entorno virtual con Python 3.12 y dependencias fijadas | Hecho | `requirements.txt`, `venv/` |
| S1-02 | Configurar exclusiones de control de versiones | Hecho | `.gitignore` |
| S1-03 | Descargar ambos datasets en `data/raw/` | Hecho | 2.900 imágenes, 126 videos |
| S1-04 | Verificar compatibilidad de la API de MediaPipe (Tasks) | Hecho | `models/face_landmarker.task`, 478 landmarks detectados |
| S1-05 | Auditar imágenes: conteos, resoluciones, corruptos, duplicados | Hecho | `scripts/audit_data.py`, `docs/data_audit.md` |
| S1-06 | Auditar videos: fps, resolución, duración, solapamiento de sujetos | Hecho | `docs/data_audit.md` |
| S1-07 | Detectar conflictos de etiqueta entre `yawn` y `no_yawn` | Hecho | 8 clústeres, 73 archivos |
| S1-08 | Generar splits agrupados por similitud para imágenes | Hecho | `scripts/build_splits.py`, `data/processed/splits/` |
| S1-09 | Generar splits por video y ventanas deslizantes | Hecho | `windows_{train,val,test}.csv` |
| S1-10 | Añadir pruebas de las invariantes de partición | Hecho | `tests/test_build_splits.py`, 6 tests |

**Resultados obtenidos**

- Imágenes: 2.900, cuatro clases balanceadas (Open 726, Closed 726, no_yawn 725, yawn 723).
- Splits de imagen: 2.029 / 436 / 435 con proporciones por clase intactas y 0 clústeres atravesando splits.
- Videos: 126 (Microsleep 19, Yawning 107), 1280x720, 25 fps, 97,7 minutos en total.
- Ventanas temporales de 30 frames con stride 15: 6.409 / 1.701 / 1.479.
- Conflictos de etiqueta identificados y agrupados para no contaminar las particiones.

**Criterios de aceptación (cumplidos)**

- [x] El entorno instala las dependencias declaradas sin conflictos.
- [x] Cada imagen y cada video aparece exactamente en un split.
- [x] Ningún clúster de similitud cruza splits.
- [x] La auditoría queda documentada y es reproducible desde un script.

**Deuda técnica asumida**

- `scripts/audit_data.py` y `scripts/build_splits.py` comparten lógica mediante import directo; si crece, conviene moverla a `src/utils/`.
- La máscara/recorte facial de la Etapa B aún no está implementada; solo se validó la detección de landmarks.

## Sprint 2 - Etapa A: preprocesado y clasificación (COMPLETADO)

**Objetivo:** entrenar y comparar los clasificadores de estado de ojos y boca sobre los splits ya construidos.

**Alcance**

- Estructura de paquete en `src/` (`stage1_image_classification`, `pipeline`, `utils`) con configuración centralizada en `configs/`.
- Carga de datos desde los CSV de split, redimensionado a 224x224 y normalización.
- Aumento de datos coherente con el dominio (flip horizontal, brillo/contraste, rotaciones leves).
- Transfer learning con MobileNetV2 y ResNet50V2, cabezas de clasificación y `Dropout`.
- Dos formulaciones: cuatro clases y dos binarios independientes (ojos, boca).
- Entrenamiento con Adam, early stopping y pesos de clase si aparece desbalance.
- Evaluación: accuracy, precision, recall, F1, matriz de confusión, Cohen's kappa, FPR y FNR.
- Registro de experimentos y artefactos en `models/` y `results/`.

**Entregables**

- `src/stage1_image_classification/dataset.py`, `models.py`, `train.py`, `evaluate.py`.
- `configs/stage1_*.yaml` (o JSON) por experimento.
- Modelos entrenados y curvas/ métricas en `results/`.
- Comparativa MobileNetV2 vs. ResNet50V2 (Experimento 2).

**Criterios de aceptación**

- [x] Cada entrenamiento registra semilla, configuración, versiones y hash de los splits (`run.json`). Repetición exacta verificada en `mobilenetv2_eyes`.
- [x] Las métricas se calculan sobre `val` y se reportan una sola vez sobre `test`.
- [x] No se usan imágenes de `test` durante el ajuste de hiperparámetros.

**Resultados obtenidos (test)**

- Ojos: MobileNetV2 99,54 %, ResNet50V2 100 % (FNR 0 % en ambos).
- Boca (tuned): MobileNetV2 92,63 % (FNR 6,48 %), ResNet50V2 97,70 % (FNR 1,85 %).
- Cuatro clases: MobileNetV2 96,32 %, ResNet50V2 97,24 %.
- Detalle en `docs/stage1_results.md`; interpretación en `docs/stage1_notes.md`.

**Deuda técnica asumida**

- Los splits no separan por persona; las métricas de boca son probablemente optimistas.
- Una sola semilla: falta estimar la varianza.
- El modelo de cuatro clases no recibió el ajuste extra de los binarios de boca.

## Sprint 3 - Etapa B: extracción de features y baseline (COMPLETADO)

Resultados e interpretación: `docs/sprint3_temporal_features.md` y `docs/stage4_results.md`.

**Objetivo:** convertir los videos en series temporales de features faciales y establecer el baseline tradicional.

**Alcance**

- Wrapper del `FaceLandmarker` (Tasks API) con el modelo `face_landmarker.task`.
- Detección de landmarks sobre los frames de las ventanas definidas en Sprint 1.
- Cálculo de EAR (Eye Aspect Ratio), MAR (Mouth Aspect Ratio), pose de cabeza y PERCLOS.
- Estimación de frecuencia de bostezo y duración de cierre ocular.
- Almacenamiento de features por frame y agregados por ventana.
- Baseline por umbrales de EAR/MAR (Experimento 1).
- Definición explícita de la etiqueta temporal (`Alert` / `Drowsy`) a partir de las categorías del dataset.

**Entregables**

- `src/stage2_temporal_analysis/landmarks.py`, `features.py`, `extract.py`.
- Features procesadas en `data/processed/features/`.
- Baseline por umbrales y métricas en `results/`.
- Documento con la decisión de etiquetado temporal.

**Criterios de aceptación**

- Tasa de detección de rostro reportada por video.
- Las features cubren el 100% de las ventanas o justifican los descartes.
- El baseline y los futuros modelos usan exactamente la misma definición de etiqueta y los mismos splits.

**Bloqueante:** el mapeo `Alert`/`Drowsy` debe cerrarse al inicio de este sprint; condiciona el Sprint 4.

## Sprint 4 - Modelos temporales y ablaciones (COMPLETADO)

Resultados e interpretación: `docs/sprint4_temporal_models.md` y `docs/stage4_results.md`.

**Objetivo:** comparar arquitecturas secuenciales y medir el aporte de cada grupo de features.

**Alcance**

- Dataset de secuencias a partir de las features y los índices de split.
- Implementación de 1D-CNN, LSTM, BiLSTM y CNN-Transformer ligero.
- Comparativa de arquitecturas (Experimento 4).
- Ablaciones de features: ojos, ojos+boca, ojos+boca+pose (Experimento 3) y con/sin PERCLOS (Experimento 5).
- Validación a nivel de video para evitar sobreajuste.
- Medición de latencia por ventana y tamaño de modelo.

**Entregables**

- `src/stage2_temporal_analysis/models.py`, `train.py`, `evaluate.py`.
- Configuraciones por arquitectura en `configs/`.
- Tabla comparativa y curvas en `results/`.
- Registro de ablaciones.

**Criterios de aceptación**

- Todos los modelos comparten splits, ventana y etiquetas.
- Se reportan FPR y FNR además de las métricas estándar.
- La validación es por video, no por ventana.

## Sprint 5 - Generalización, demo y documentación (COMPLETADO)

**Objetivo:** evaluar la transferencia entre dominios y entregar el prototipo y la documentación final.

| ID | Tarea | Estado | Evidencia |
|---|---|---|---|
| S5-01 | Experimento 6: generalización imágenes → NITYMED | Hecho | `scripts/run_experiment6.py`, `docs/experiment6_cross_dataset.md` |
| S5-02 | Prototipo de demo con tres niveles | Hecho | `demo/README.md`, `scripts/run_demo.py`, `src/pipeline/demo.py` |
| S5-03 | Informe técnico final | Hecho | `docs/report.md` |
| S5-04 | Revisión de reproducibilidad | Hecho | `docs/reproducibility.md`, splits regenerados idénticos byte a byte |

**Resultado del Experimento 6:** no hay transferencia utilizable. En ojos el AUC global es 0,60 (val 0,92, test 0,52) y el umbral produce FPR 74 %; en boca el AUC queda en 0,48-0,57 y la predicción no sigue al MAR. La señal de ojos conserva el orden (correlación -0,66 con EAR) pero se sesga hacia `Closed`. El demo debe apoyarse en la Etapa B.


**Alcance**

- Evaluación cruzada Dataset de imágenes → NITYMED (Experimento 6).
- Análisis del salto de dominio (imágenes controladas vs. conducción nocturna).
- Prototipo de demo con tres niveles: Normal, Precaución, Peligro.
- Informe técnico con resultados, limitaciones y conclusiones.
- Revisión de reproducibilidad: semillas, versiones y configuraciones documentadas.

**Entregables**

- `demo/` funcional sobre video o cámara.
- `docs/report.md` con resultados finales.
- Resumen de experimentos y métricas de seguridad (FNR como métrica prioritaria).

**Criterios de aceptación**

- El demo usa los modelos y umbrales congelados del Sprint 4.
- Las conclusiones distinguen resultados en dominio y fuera de dominio.
- Toda cifra del informe es reproducible desde los scripts del repositorio.

## Mapa de experimentos

| Experimento | Sprint |
|---|---|
| 1. Baseline EAR/MAR por umbrales | 3 |
| 2. MobileNetV2 vs. ResNet50V2 | 2 |
| 3. Combinaciones de features faciales | 4 |
| 4. 1D-CNN vs. BiLSTM vs. CNN-Transformer | 4 |
| 5. Con y sin PERCLOS | 4 |
| 6. Generalización entre datasets | 5 |

## Riesgos y decisiones abiertas

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Sin clase `Alert` en NITYMED | La tarea real es microsueño vs. bostezo, no alerta vs. somnolencia | Documentado en Sprint 3; requiere datos de alerta o anotación por intervalos |
| Conflictos de etiqueta `yawn`/`no_yawn` | Ruido de entrenamiento | Revisados por muestreo en Sprint 2: casi todos correctos; 2 imágenes dudosas en el grupo 791 |
| Resoluciones heterogéneas en ojos | Preprocesado inestable | Redimensionado único a 224x224 |
| Fuga entre frames de un mismo video | Métricas infladas | Splits por video ya implementados |
| Dominio nocturno distinto al de las imágenes | Baja generalización | Experimento 6 y análisis de dominio |
