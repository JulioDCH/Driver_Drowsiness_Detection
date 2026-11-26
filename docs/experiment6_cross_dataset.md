# Experimento 6 - Generalización entre datasets

Generado: 2026-11-26T10:25:06

Los clasificadores de Etapa A, entrenados con imágenes controladas de ojos y boca, se aplican a fotogramas de los videos nocturnos de NITYMED. Las etiquetas son la categoría del video, no el estado real por frame: miden si la señal separa videos de microsueño de videos de bostezo.

## Protocolo

- Videos procesados: 126 ({'train': 88, 'val': 19, 'test': 19}).
- Muestreo: un frame cada 25 (máximo 80 por video).
- Frames evaluados: 4883, con cara detectada 4790 (98.1 %).
- Entrada de los clasificadores: 224x224, normalización dentro del modelo.
- Ojos: recorte independiente de cada ojo a partir de landmarks, probabilidad media.
- Boca: dos variantes, recorte de cara con margen y frame completo redimensionado.

## Resultados a nivel de video

| Señal | Split | Videos | Positivos | AUC | Bal. acc. | FNR | FPR |
|---|---|---|---|---|---|---|---|
| p_closed | train | 88 | 13 | 0.542 | 56.8 | 7.7 | 78.7 |
| p_closed | val | 19 | 3 | 0.917 | 65.6 | 0.0 | 68.8 |
| p_closed | test | 19 | 3 | 0.521 | 55.2 | 33.3 | 56.2 |
| p_closed | all | 126 | 19 | 0.595 | 57.8 | 10.5 | 73.8 |
| p_yawn_face | train | 88 | 75 | 0.610 | 66.3 | 21.3 | 46.2 |
| p_yawn_face | val | 19 | 16 | 0.229 | 40.6 | 18.8 | 100.0 |
| p_yawn_face | test | 19 | 16 | 0.625 | 63.5 | 6.2 | 66.7 |
| p_yawn_face | all | 126 | 107 | 0.571 | 61.7 | 18.7 | 57.9 |
| p_yawn_frame | train | 88 | 75 | 0.518 | 63.7 | 18.7 | 53.8 |
| p_yawn_frame | val | 19 | 16 | 0.188 | 37.5 | 25.0 | 100.0 |
| p_yawn_frame | test | 19 | 16 | 0.479 | 60.4 | 12.5 | 66.7 |
| p_yawn_frame | all | 126 | 107 | 0.482 | 59.1 | 18.7 | 63.2 |

El umbral de cada señal se elige en `train` maximizando balanced accuracy (empates: el más cercano a 0,5); `val`, `test` y `all` usan ese mismo umbral.

## Medias por categoría

| Categoría | Videos | P(Closed) media | P(yawn) cara media | P(yawn) frame media |
|---|---|---|---|---|
| Microsleep | 19 | 0.905 | 0.503 | 0.655 |
| Yawning | 107 | 0.861 | 0.594 | 0.699 |

## Lectura

- **Ojos:** AUC global 0.595, val 0.917, test 0.521. El umbral elegido en train deja FNR 10.5 % y FPR 73.8 %.
  La probabilidad media de ojo cerrado es 0.87 en todos los videos, así que el clasificador se sesga hacia `Closed` fuera de su dominio.
- **Ojos vs EAR:** correlación -0.66 a nivel de video; el orden se conserva aunque el umbral no.
- **Boca (cara):** AUC global 0.571; val 0.229, test 0.625.
- **Boca (frame):** AUC global 0.482; val 0.188, test 0.479.
  La predicción de boca no sigue al MAR (correlación 0.04).
- **Conclusión:** los clasificadores de Etapa A no son directamente usables sobre NITYMED. El demo debe apoyarse en la Etapa B y presentarse como microsueño vs bostezo, no como alerta vs somnolencia.

## Contraste con el dominio original (test de Etapa A)

| Tarea | Experimento | Accuracy | Bal. acc. | FNR | FPR |
|---|---|---|---|---|---|
| eyes | mobilenetv2_eyes | 99.5 | 99.5 | 0.0 | 0.9 |
| mouth | mobilenetv2_mouth_tuned | 92.6 | 92.6 | 6.5 | 8.3 |

## Acuerdo con la heurística EAR

- Frames comparados: 4789 (P(Closed) >= 0,5 frente a EAR < 0.21).
- Acuerdo: 27.6 %.
- Cohen's kappa: 0.043.
- Correlación P(Closed) vs EAR: -0.419.
- Referencia no independiente: el umbral EAR se fijó con estos mismos videos.

## Correlaciones a nivel de video

- `mean_p_closed_vs_mean_ear`: -0.659
- `mean_p_yawn_face_vs_mean_mar`: 0.045
- `mean_p_yawn_frame_vs_mean_mar`: -0.055

## Limitaciones

- Las etiquetas de video (microsueño vs bostezo) no son el estado ocular o bucal por frame.
- Los ojos de NITYMED son recortes de una cámara nocturna; el dataset original son primeros planos diurnos.
- Un solo umbral por señal, elegido en train; val y test contienen pocos videos positivos.
- La comparación con EAR no es una validación independiente.
