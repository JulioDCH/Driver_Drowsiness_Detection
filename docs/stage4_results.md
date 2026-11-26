# Etapa B - Resultados (Sprints 3 y 4)

Generado por `scripts/report_stage4.py`; no editar. Métricas a nivel de video, en %.
Positivo = video `Microsleep` (`Drowsy`); negativo = video `Yawning` (`Alert`).

## Validación cruzada (5 pliegues estratificados por video, train+val)

| Experimento | Modelo | Features | Bal. acc. | FNR | FPR | F1 Drowsy | AUC | Drowsy detectados |
|---|---|---|---|---|---|---|---|---|
| baseline (Exp. 1) | umbrales | EAR/MAR/PERCLOS | 60.2 | 50.0 | 29.7 | 31.4 | 0.637 | 8/16 |
| stage4_ablation_eyes | bilstm | eyes | 67.1 | 43.8 | 22.0 | 40.0 | 0.793 | 9/16 |
| stage4_ablation_eyes_mouth | bilstm | eyes_mouth | 94.1 | 6.2 | 5.5 | 83.3 | 0.978 | 15/16 |
| stage4_ablation_eyes_mouth_perclos | bilstm | eyes_mouth + PERCLOS | 95.2 | 6.2 | 3.3 | 88.2 | 0.982 | 15/16 |
| stage4_ablation_eyes_perclos | bilstm | eyes + PERCLOS | 73.0 | 37.5 | 16.5 | 48.8 | 0.828 | 10/16 |
| stage4_ablation_no_perclos | bilstm | eyes_mouth_pose | 84.2 | 25.0 | 6.6 | 70.6 | 0.929 | 12/16 |
| stage4_bilstm | bilstm | eyes_mouth_pose + PERCLOS | 92.1 | 12.5 | 3.3 | 84.8 | 0.963 | 14/16 |
| stage4_cnn | cnn | eyes_mouth_pose + PERCLOS | 90.5 | 12.5 | 6.6 | 77.8 | 0.951 | 14/16 |
| stage4_cnn_transformer | cnn_transformer | eyes_mouth_pose + PERCLOS | 91.6 | 12.5 | 4.4 | 82.4 | 0.930 | 14/16 |
| stage4_lstm | lstm | eyes_mouth_pose + PERCLOS | 87.9 | 18.8 | 5.5 | 76.5 | 0.959 | 13/16 |

## Test (evaluado una sola vez)

| Experimento | Modelo | Features | Bal. acc. | FNR | FPR | F1 Drowsy | AUC | Drowsy detectados |
|---|---|---|---|---|---|---|---|---|
| baseline (Exp. 1) | umbrales | EAR/MAR/PERCLOS | 81.2 | 0.0 | 37.5 | 50.0 | 0.958 | 3/3 |
| stage4_ablation_eyes | bilstm | eyes | 51.0 | 66.7 | 31.2 | 22.2 | 0.729 | 1/3 |
| stage4_ablation_eyes_mouth | bilstm | eyes_mouth | 100.0 | 0.0 | 0.0 | 100.0 | 1.000 | 3/3 |
| stage4_ablation_eyes_mouth_perclos | bilstm | eyes_mouth + PERCLOS | 100.0 | 0.0 | 0.0 | 100.0 | 1.000 | 3/3 |
| stage4_ablation_eyes_perclos | bilstm | eyes + PERCLOS | 84.4 | 0.0 | 31.2 | 54.5 | 0.750 | 3/3 |
| stage4_ablation_no_perclos | bilstm | eyes_mouth_pose | 66.7 | 66.7 | 0.0 | 50.0 | 0.958 | 1/3 |
| stage4_bilstm | bilstm | eyes_mouth_pose + PERCLOS | 83.3 | 33.3 | 0.0 | 80.0 | 0.979 | 2/3 |
| stage4_cnn | cnn | eyes_mouth_pose + PERCLOS | 83.3 | 33.3 | 0.0 | 80.0 | 1.000 | 2/3 |
| stage4_cnn_transformer | cnn_transformer | eyes_mouth_pose + PERCLOS | 83.3 | 33.3 | 0.0 | 80.0 | 1.000 | 2/3 |
| stage4_lstm | lstm | eyes_mouth_pose + PERCLOS | 80.2 | 33.3 | 6.2 | 66.7 | 0.958 | 2/3 |

## Coste

| Experimento | Parámetros | Tamaño (KB) | Latencia por ventana (ms) | Entrenamiento CV + final (min) |
|---|---|---|---|---|
| stage4_ablation_eyes | 10,529 | 171 | 1.22 | 2.1 |
| stage4_ablation_eyes_mouth | 10,785 | 174 | 1.15 | 2.1 |
| stage4_ablation_eyes_mouth_perclos | 11,041 | 178 | 1.22 | 2.5 |
| stage4_ablation_eyes_perclos | 10,785 | 174 | 1.35 | 2.0 |
| stage4_ablation_no_perclos | 11,553 | 184 | 1.35 | 1.9 |
| stage4_bilstm | 11,809 | 187 | 1.14 | 2.0 |
| stage4_cnn | 4,545 | 93 | 0.48 | 1.1 |
| stage4_cnn_transformer | 10,945 | 215 | 0.89 | 2.3 |
| stage4_lstm | 5,921 | 105 | 0.85 | 2.0 |

Reglas finales del baseline (elegidas con train+val): EAR desactivado, MAR desactivado, PERCLOS > 0.20; video Drowsy si la fracción de ventanas marcadas es >= 0.30.

Interpretación y limitaciones: [sprint4_temporal_models.md](sprint4_temporal_models.md).
