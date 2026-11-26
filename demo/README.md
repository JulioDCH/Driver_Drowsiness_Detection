# Demo de tres niveles

Prototipo que presenta el estado del conductor en tres niveles a partir del modelo temporal del Sprint 4.

## Uso

```bash
python scripts/run_demo.py --list
python scripts/run_demo.py --video data/raw/nitymed/versions/1/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043106_720.mp4
```

Opciones: `--config` (por defecto `configs/stage4_ablation_eyes_mouth_perclos.json`),
`--features-dir`, `--models-dir`, `--out` y `--no-video` para omitir el video anotado.

## Salidas

En `demo/outputs/`:

- `<video>_timeline.csv`: probabilidad por ventana, media rodante y nivel.
- `<video>_summary.json`: ventanas, probabilidad media, nivel final y reparto de niveles.
- `<video>_demo.mp4`: video con borde de color y etiqueta de nivel.

## Reglas de nivel

- Modelo: `stage4_ablation_eyes_mouth_perclos` (BiLSTM, ojos + boca + PERCLOS).
- Probabilidad por ventana de 30 frames (stride 15, ~1,2 s).
- Media rodante de 20 ventanas (~12 s) para evitar parpadeos de nivel.
- `Normal` < 0,25, `Precaucion` entre 0,25 y 0,50, `Peligro` >= 0,50.

Los cortes son una capa de presentación, no umbrales calibrados: el modelo es binario.

## Limitaciones

- Solo procesa videos con features ya extraídas en `data/processed/features/`.
- El modelo distingue microsueño de bostezo, no alerta de somnolencia.
- Es un prototipo de investigación, no un sistema de seguridad certificado.
