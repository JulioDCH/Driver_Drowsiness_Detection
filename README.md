# Detección de somnolencia en conductores mediante Deep Learning

Sistema de visión por computadora que detecta signos de somnolencia a partir de la cara del
conductor. En cada fotograma mide la apertura de ojos y boca, y un modelo temporal decide si
el conductor está **despierto**, **bostezando** o en **microsueño**, con tres niveles de alerta:
**Normal**, **Precaución** y **Peligro**.

**[Probar la página web](https://juliodch.github.io/Driver_Drowsiness_Detection/)**: datos,
resultados y el modelo ejecutándose en el navegador, con videos de prueba, un simulador y la
cámara.

> Prototipo de investigación. No sustituye a ningún sistema certificado de seguridad vial.

## Resultados principales

| Componente | Resultado |
|---|---|
| Ojos abiertos/cerrados (imágenes, test) | 99,5 % (MobileNetV2) y 100 % (ResNet50V2) |
| Bostezo (imágenes, test) | 92,6 % (MobileNetV2) y 97,7 % (ResNet50V2), FNR 1,9 % |
| Microsueño frente a bostezo (video, validación cruzada) | 95,2 % de balanced accuracy (BiLSTM, ojos + boca + PERCLOS) |
| Despierto / bostezo / microsueño (video, test) | 86,4 % de balanced accuracy; 3/3 microsueños detectados |
| Sistema completo en test (modelo + regla de evidencia) | 95-100 % del tiempo en Normal con conductores despiertos; 87 % en Peligro con microsueños |
| Transferencia de imagen a video nocturno (Exp. 6) | No funciona: AUC 0,48-0,60 |

## Cómo funciona

```
Video ──► MediaPipe Face Landmarker (478 puntos) ──► EAR, MAR, PERCLOS por fotograma
     ──► ventanas de 30 fotogramas (1,2 s) ──► BiLSTM de 3 clases
     ──► media de ~12 s + regla de evidencia ──► Normal / Precaución / Peligro
```

1. **Etapa A, imágenes.** Clasificadores de ojos (abiertos/cerrados) y boca (bostezo/no
   bostezo) con transfer learning (MobileNetV2 y ResNet50V2, 224×224, ajuste fino en dos fases).
2. **Etapa B, video.** Se calculan EAR (apertura de ojos), MAR (apertura de boca) y pose a
   partir de los puntos faciales. Se compararon 1D-CNN, LSTM, BiLSTM y CNN-Transformer, más
   ablaciones de features. El modelo final es una BiLSTM de 11 075 parámetros que distingue
   despierto, bostezo y microsueño.
3. **Regla de evidencia.** Cada nivel exige ver en la cara la evidencia que le corresponde en
   el último minuto:
   - **Peligro:** el modelo dice microsueño **y** hay un cierre de ojos ≥ 0,5 s o PERCLOS ≥ 10 %.
   - **Precaución:** el modelo dice bostezo o microsueño **y** se vio la boca muy abierta ≥ 1 s.
   - **Normal:** en cualquier otro caso. Así, una sonrisa no se confunde con un bostezo.

## Datos

| Dataset | Uso | Contenido |
|---|---|---|
| [Drowsiness Dataset](https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset) (Kaggle) | Etapa A | 2 900 imágenes: Open, Closed, no_yawn, yawn |
| [NITYMED](https://www.kaggle.com/datasets/nikospetrellis/nitymed) (Kaggle) | Etapa B | 126 videos nocturnos (1280×720, 25 fps): 19 de microsueño y 107 de bostezo |
| [YawDD](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset) (IEEE DataPort) | Etapa B, clase despierto | 307 videos diurnos de 90 personas conduciendo en silencio, hablando o bostezando |

- **Particiones sin fuga.** Las imágenes se agrupan por similitud, NITYMED se separa por
  video y YawDD por persona, de modo que ningún grupo, video o persona aparece en dos splits.
- **Datos fuera de git.** Los datasets, features y modelos no están en el repositorio por
  tamaño y licencia.

## Página web

La página [`web/`](web/) ejecuta el modelo en el navegador: un BiLSTM reescrito en JavaScript
cuyos resultados coinciden con Keras (diferencia < 1e-5 en 2 895 ventanas). Tiene tres modos:

- **Videos de prueba:** features reales de los 58 videos de test.
- **Simulador:** señales sintéticas calibradas con los datos.
- **Cámara o video propio:** MediaPipe en el navegador; nada sale del equipo.

Se publica automáticamente en GitHub Pages con cada push a `main`
([`.github/workflows/pages.yml`](.github/workflows/pages.yml)). También se puede generar en
un único archivo HTML para compartirlo:

```
python scripts/build_web_single.py   # web/deteccion_somnolencia.html
```

## Estructura

```
configs/          Configuración de cada experimento (JSON con herencia)
data/             raw/ y processed/ (fuera de git)
docs/             Informe final, resultados por sprint, auditoría, reproducibilidad
paper/            Artículo en formato IEEE (LaTeX)
scripts/          Auditoría, splits, entrenamiento, evaluación, informes y web
src/
  stage1_image_classification/   Etapa A: dataset, modelos, entrenamiento, evaluación
  stage2_temporal_analysis/       Etapa B: landmarks, features, modelos temporales, 3 clases
  pipeline/                       Demo, experimento 6 y regla de niveles de alerta
  utils/                          Configuración y reproducibilidad
tests/            Pruebas (pytest)
web/              Página web del simulador
```

## Instalación y reproducción

Requisitos: Python 3.12 o 3.13 (en CPU es suficiente). Node.js es opcional y solo se usa para
verificar el modelo web.

```bash
python -m venv venv
venv\Scripts\activate            # Windows (en Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python scripts/download_landmarker.py
```

Coloca los datos en `data/raw/` (ver [docs/reproducibility.md](docs/reproducibility.md)) y ejecuta:

```bash
# Sprint 1: auditoría y splits
python scripts/audit_data.py
python scripts/build_splits.py
# Sprint 2: Etapa A
python scripts/run_stage1.py train && python scripts/run_stage1.py val && python scripts/run_stage1.py test
python scripts/report_stage1.py
# Sprints 3-4: features, baseline y modelos temporales
python scripts/run_stage3.py --workers 8
python scripts/report_stage3.py
python scripts/run_stage4.py train && python scripts/run_stage4.py test
python scripts/report_stage4.py
# Sprint 5: experimento 6 y demo
python scripts/run_experiment6.py && python scripts/report_experiment6.py
python scripts/run_demo.py --list
# Clase despierto (YawDD) y modelo de 3 clases
python scripts/build_yawdd_splits.py
python -m src.stage2_temporal_analysis.extract --windows-prefix yawdd_windows --output-dir data/processed/features_yawdd --target-fps 25 --workers 8
python -m src.stage2_temporal_analysis.multiclass --config configs/threeclass_bilstm.json
python -m src.stage2_temporal_analysis.multiclass --config configs/threeclass_bilstm.json --test
# Página web
python scripts/export_web.py && node web/verify.js
# Pruebas
python -m pytest -q
```

El conjunto de test se evalúa una sola vez: los scripts se niegan a repetirlo salvo con
`--force` o `--force-test`. Todos los experimentos usan la semilla 42.

## Documentación

| Documento | Contenido |
|---|---|
| [docs/report.md](docs/report.md) | Informe técnico final |
| [docs/threeclass_awake.md](docs/threeclass_awake.md) | Clase despierto, modelo de 3 clases y regla de evidencia |
| [docs/stage1_results.md](docs/stage1_results.md), [docs/stage1_notes.md](docs/stage1_notes.md) | Etapa A |
| [docs/sprint3_temporal_features.md](docs/sprint3_temporal_features.md), [docs/sprint4_temporal_models.md](docs/sprint4_temporal_models.md), [docs/stage4_results.md](docs/stage4_results.md) | Etapa B |
| [docs/experiment6_cross_dataset.md](docs/experiment6_cross_dataset.md) | Generalización de imagen a video |
| [docs/reproducibility.md](docs/reproducibility.md) | Entorno, semillas y comandos |
| [docs/backlog.md](docs/backlog.md) | Backlog y evidencias de los 5 sprints |
| [paper/](paper/) | Artículo en formato IEEE |

## Limitaciones

- **Día frente a noche.** Los conductores despiertos vienen de YawDD (de día) y los
  microsueños de NITYMED (de noche). Parte de lo que separa ambas clases puede deberse al
  dataset y no al estado del conductor.
- **Etiquetas por video.** No hay anotaciones por intervalo: cada ventana hereda la etiqueta
  de su video.
- **Pocos microsueños.** Hay 19 videos (3 en test), así que un solo video mueve mucho las
  métricas.
- **Posible fuga en la Etapa A.** NITYMED y el Drowsiness Dataset no identifican a las
  personas, así que puede haber la misma persona en varios splits.
- **Gafas de sol** impiden medir bien la apertura de los ojos.

## Equipo

Universidad Nacional Mayor de San Marcos

- Adriano Jesús Medrano Garay — adriano.medrano@unmsm.edu.pe
- Julio Daniel Chavez Huamani — julio.chavezh@unmsm.edu.pe
- Oder Pedro Quincho Cordova — oder.quincho@unmsm.edu.pe

## Referencias

1. A.-C. Phan, N.-H.-Q. Nguyen, T.-N. Trieu y T.-C. Phan, "An efficient approach for detecting
   driver drowsiness based on deep learning," *Applied Sciences*, vol. 11, no. 18, 8441, 2021.
   https://doi.org/10.3390/app11188441
2. Rahmawati et al., estudio de somnolencia basado en features faciales (MediaPipe, EAR/MAR,
   1D-CNN/LSTM/BiLSTM), *Communications in Science and Technology*, 2025.
3. Bouyer et al., detección de somnolencia con CNN-Transformer, 2026.
   https://doi.org/10.1007/s44163-026-01575-8
4. S. Abtahi, M. Omidyeganeh, S. Shirmohammadi y B. Hariri, "YawDD: A yawning detection
   dataset," en *Proc. ACM Multimedia Systems Conf. (MMSys)*, 2014.
