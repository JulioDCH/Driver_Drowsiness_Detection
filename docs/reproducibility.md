# Reproducibilidad

Estado del entorno, semillas, comandos y artefactos necesarios para repetir los resultados del proyecto. Informe: `docs/report.md`.

## Entorno

Versiones verificadas en la máquina de comprobación (Windows, CPU, sin CUDA):

| Componente | Versión |
|---|---|
| Python | 3.12.10 (el Sprint 2 se documentó con 3.13.13; ambos son compatibles) |
| TensorFlow | 2.21.0 |
| Keras | 3.15.1 |
| MediaPipe | 0.10.35 (Tasks API; ya no incluye `mp.solutions`) |
| OpenCV | 5.1.0 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| pytest | 9.2.0 |

`requirements.txt` fija todas las versiones. Python 3.14 no se usa porque solo ofrece TensorFlow en release candidate.

## Semillas

- `seed = 42` en todos los experimentos de Etapa A y Etapa B.
- Particiones: `scripts/build_splits.py --seed 42`.
- Validación cruzada: pliegues estratificados por video con `random_state=42`.
- Puntos de parada temprana y aumentos de datos usan derivados de la misma semilla.

## Datos de entrada

Ambos datasets se descargan de Kaggle y no están en git:

```
data/raw/train/{Open,Closed,no_yawn,yawn}/*.jpg      # 2.900 imágenes
data/raw/nitymed/versions/1/DSM_Dataset-HDTV720/{Microsleep,Yawning}/{Female,Male}/HDTV720/*.mp4   # 126 videos
models/face_landmarker.task                          # scripts/download_landmarker.py
```

## Orden de ejecución

```bash
python scripts/audit_data.py
python scripts/build_splits.py
python scripts/run_stage1.py train
python scripts/run_stage1.py val
python scripts/run_stage1.py test
python scripts/report_stage1.py
python scripts/run_stage3.py --workers 4
python scripts/report_stage3.py
python scripts/run_stage4.py train
python scripts/run_stage4.py test
python scripts/report_stage4.py
python scripts/run_experiment6.py
python scripts/report_experiment6.py
python scripts/run_demo.py --list
python -m pytest tests -q
```

Los scripts `run_stage1 test`, `run_stage4 test` y `report_stage3` se niegan a repetir la evaluación de test salvo `--force` o `--force-test`, porque el test se reporta una sola vez.

## Verificaciones realizadas

| Comprobación | Resultado |
|---|---|
| Repetición de `build_splits.py` en un directorio temporal | Los 9 CSV de splits salen **idénticos byte a byte** |
| `mobilenetv2_eyes` entrenado dos veces | Historial idéntico |
| `stage4_cnn` ejecutado dos veces en paralelo | Resultados idénticos |
| Suite de pruebas | 53 tests en verde |
| Preprocesado de Etapa A aplicado a las imágenes de val | 100 % ojos y 94 % boca (coincide con lo documentado) |

## Artefactos no versionados

`models/`, `results/`, `data/processed/` y `demo/outputs/` están en `.gitignore` por tamaño. Se regeneran con los comandos anteriores o se obtienen del paquete de artefactos de los Sprints 1-4.

Hashes de los artefactos usados en este informe (prefijo SHA-256):

| Artefacto | Prefijo |
|---|---|
| `images_train.csv` | `15B282C06D3CAF61` |
| `images_val.csv` | `23BD183784DB408D` |
| `images_test.csv` | `80B938642751D183` |
| `videos_train.csv` | `054BAF7ACC730862` |
| `videos_val.csv` | `494CF3CA07957895` |
| `videos_test.csv` | `EC365284A2B394CD` |
| `windows_train.csv` | `F66290DE756D6250` |
| `windows_val.csv` | `0D278EAF6CC45539` |
| `windows_test.csv` | `691737F8EB9726D1` |
| `frame_features.csv` | `AAE553D7E279AABE` |
| `window_features.csv` | `6FE48EE4197247E4` |
| `video_detection.csv` | `4BE85251CF7A6AF7` |

## Límites de determinismo

- TensorFlow en CPU no garantiza resultados bit a bit entre máquinas distintas: oneDNN y el número de hilos pueden alterar los últimos decimales. Las comparaciones anteriores se hicieron en la misma máquina.
- MediaPipe puede variar entre versiones; la versión está fijada.
- El orden de los archivos afecta al muestreo aleatorio; los splits se generan con `sorted()` antes de cualquier barajado.

## Estructura de resultados

```
results/stage1/<experimento>/{run,metrics_val,metrics_test,predictions_*,confusion_*,curves.png}
results/stage3/baseline.json
results/stage4/<experimento>/{cv.json,test.json,cv_window_predictions.csv}
results/experiment6/{frame_predictions.csv,video_predictions.csv,summary.json}
models/stage1/<experimento>/model.keras
models/stage4/<experimento>/{model.keras,scaler.npz}
```
