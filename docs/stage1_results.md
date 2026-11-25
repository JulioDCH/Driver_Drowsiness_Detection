# Etapa A - Resultados

Generado por `scripts/report_stage1.py`; no editar.

## Métricas globales en val (%, kappa sin escalar)

| Experimento | N | Accuracy | Precision | Recall | F1 macro | Kappa |
|---|---|---|---|---|---|---|
| mobilenetv2_eyes | 218 | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| mobilenetv2_four_class | 436 | 95.18 | 95.57 | 95.18 | 95.16 | 0.9358 |
| mobilenetv2_mouth | 218 | 75.23 | 81.95 | 75.23 | 73.85 | 0.5046 |
| mobilenetv2_mouth_tuned | 218 | 94.95 | 95.05 | 94.95 | 94.95 | 0.8991 |
| resnet50v2_eyes | 218 | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| resnet50v2_four_class | 436 | 98.39 | 98.40 | 98.39 | 98.39 | 0.9786 |
| resnet50v2_mouth | 218 | 96.79 | 96.79 | 96.79 | 96.79 | 0.9358 |
| resnet50v2_mouth_tuned | 218 | 98.17 | 98.18 | 98.17 | 98.16 | 0.9633 |

## Métricas de seguridad en val

| Tarea | Experimento | Positiva | Accuracy | FPR | FNR | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| eyes | mobilenetv2_eyes | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| eyes | mobilenetv2_four_class | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| eyes | resnet50v2_eyes | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| eyes | resnet50v2_four_class | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| mouth | mobilenetv2_four_class | yawn | 90.37 | 2.75 | 16.51 | 106 | 3 | 18 | 91 |
| mouth | mobilenetv2_mouth | yawn | 75.23 | 1.83 | 47.71 | 107 | 2 | 52 | 57 |
| mouth | mobilenetv2_mouth_tuned | yawn | 94.95 | 2.75 | 7.34 | 106 | 3 | 8 | 101 |
| mouth | resnet50v2_four_class | yawn | 96.79 | 3.67 | 2.75 | 105 | 4 | 3 | 106 |
| mouth | resnet50v2_mouth | yawn | 96.79 | 3.67 | 2.75 | 105 | 4 | 3 | 106 |
| mouth | resnet50v2_mouth_tuned | yawn | 98.17 | 0.92 | 2.75 | 108 | 1 | 3 | 106 |

## Métricas globales en test (%, kappa sin escalar)

| Experimento | N | Accuracy | Precision | Recall | F1 macro | Kappa |
|---|---|---|---|---|---|---|
| mobilenetv2_eyes | 218 | 99.54 | 99.55 | 99.54 | 99.54 | 0.9908 |
| mobilenetv2_four_class | 435 | 96.32 | 96.47 | 96.30 | 96.31 | 0.9510 |
| mobilenetv2_mouth | 217 | 80.65 | 81.73 | 80.60 | 80.46 | 0.6126 |
| mobilenetv2_mouth_tuned | 217 | 92.63 | 92.64 | 92.63 | 92.63 | 0.8525 |
| resnet50v2_eyes | 218 | 100.00 | 100.00 | 100.00 | 100.00 | 1.0000 |
| resnet50v2_four_class | 435 | 97.24 | 97.27 | 97.23 | 97.23 | 0.9632 |
| resnet50v2_mouth | 217 | 94.93 | 94.96 | 94.94 | 94.93 | 0.8986 |
| resnet50v2_mouth_tuned | 217 | 97.70 | 97.70 | 97.70 | 97.70 | 0.9539 |

## Métricas de seguridad en test

| Tarea | Experimento | Positiva | Accuracy | FPR | FNR | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|
| eyes | mobilenetv2_eyes | Closed | 99.54 | 0.92 | 0.00 | 108 | 1 | 0 | 109 |
| eyes | mobilenetv2_four_class | Closed | 99.54 | 0.92 | 0.00 | 108 | 1 | 0 | 109 |
| eyes | resnet50v2_eyes | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| eyes | resnet50v2_four_class | Closed | 100.00 | 0.00 | 0.00 | 109 | 0 | 0 | 109 |
| mouth | mobilenetv2_four_class | yawn | 93.09 | 2.75 | 11.11 | 106 | 3 | 12 | 96 |
| mouth | mobilenetv2_mouth | yawn | 80.65 | 10.09 | 28.70 | 98 | 11 | 31 | 77 |
| mouth | mobilenetv2_mouth_tuned | yawn | 92.63 | 8.26 | 6.48 | 100 | 9 | 7 | 101 |
| mouth | resnet50v2_four_class | yawn | 94.47 | 3.67 | 7.41 | 105 | 4 | 8 | 100 |
| mouth | resnet50v2_mouth | yawn | 94.93 | 6.42 | 3.70 | 102 | 7 | 4 | 104 |
| mouth | resnet50v2_mouth_tuned | yawn | 97.70 | 2.75 | 1.85 | 106 | 3 | 2 | 106 |

## Coste

| Experimento | Parámetros | Tamaño (MB) | Latencia CPU (ms) | Entrenamiento (min) | Épocas | Mejor época | Mejor val_loss |
|---|---|---|---|---|---|---|---|
| mobilenetv2_eyes | 2,422,210 | 25.4 | 10.1 | 9.2 | 25 | 25 | 0.0008 |
| mobilenetv2_four_class | 2,422,468 | 25.4 | 10.1 | 16.5 | 22 | 18 | 0.1378 |
| mobilenetv2_mouth | 2,422,210 | 25.4 | 10.4 | 4.9 | 15 | 11 | 0.4951 |
| mobilenetv2_mouth_tuned | 2,422,210 | 25.4 | 10.1 | 11.0 | 35 | 27 | 0.1733 |
| resnet50v2_eyes | 23,827,330 | 235.6 | 29.8 | 35.1 | 23 | 19 | 0.0000 |
| resnet50v2_four_class | 23,827,588 | 235.6 | 30.2 | 46.9 | 17 | 13 | 0.0434 |
| resnet50v2_mouth | 23,827,330 | 235.6 | 30.1 | 12.9 | 25 | 21 | 0.1011 |
| resnet50v2_mouth_tuned | 23,827,330 | 235.6 | 30.0 | 27.5 | 34 | 26 | 0.0479 |

Entorno: Python 3.13.13, TensorFlow 2.21.0, Keras 3.15.1, solo CPU. Semilla 42.
