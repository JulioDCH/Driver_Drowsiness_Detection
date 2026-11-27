# Clase "despierto": YawDD y modelo de 3 clases

## Problema

Al probar la demo con un video de un conductor despierto (`data/raw/awake_tests/`),
el sistema marcaba **Peligro**. Python daba lo mismo que la página (probabilidad media 0,54),
así que no era un error de la web: el modelo del Sprint 4 solo vio videos de microsueño y
de bostezo de NITYMED. Sin una clase "despierto", un conductor que no bosteza se parece más
a un microsueño.

## Solución

### 1. Regla de evidencia (`src/pipeline/alert_levels.py`, igual en `web/model.js`)

No es aprendida. En el último minuto busca:

- **Ojos:** un cierre de ojos ≥ 0,5 s con EAR < 0,18, o PERCLOS ≥ 10 % con al menos 10 s
  de historia.
- **Boca:** un bostezo, es decir MAR > 0,5 durante ≥ 1 s.

Cada nivel exige la evidencia que le corresponde:

| Nivel | Condición |
|---|---|
| Peligro | El modelo dice microsueño **y** hay evidencia en los ojos |
| Precaución | El modelo dice bostezo o microsueño **y** se vio un bostezo |
| Normal | En cualquier otro caso |

Medianas de referencia que guiaron los umbrales (train+val):

| | PERCLOS | Cierres ≥ 0,5 s/min | Bostezos/min |
|---|---|---|---|
| Video despierto | 4 % | 0 | 0 |
| Microsueño (NITYMED) | 26 % | 9,6 | 0 |
| Bostezo (NITYMED) | 15 % | 3,8 | 5,9 |

**Por qué cada nivel exige su propia evidencia.** Con la primera versión de la regla
(cualquier signo dejaba decidir al modelo, y EAR < 0,21), un conductor que sonríe
(`data/raw/awake_tests/WhatsApp Video 2026-11-27 at 14.11.20.mp4`) marcaba Precaución en la página.
Al sonreír entrecierra los ojos (EAR < 0,21 en el 9,4 % de los fotogramas, justo bajo el
umbral de PERCLOS) y el modelo, que duda (despierto 0,32, bostezo 0,41, microsueño 0,27),
elegía bostezo. Bastaba que el navegador midiera el EAR 0,01-0,02 más bajo que Python para
pasar a Precaución el 7-27 % del tiempo. Pero la boca no se abre (MAR máximo 0,02), así que
no hay ningún bostezo. Con la regla actual ese video, y los otros siete videos de
`Awake`, dan Normal el 100 % del tiempo incluso con el EAR 0,03 más bajo.

Variantes comparadas en train+val (predicciones de validación cruzada por ventana):

| % del tiempo | Anterior | Cada nivel con su evidencia | + cierre ≥ 1 s da Precaución |
|---|---|---|---|
| Despierto en silencio → Normal | 83 % | 89 % | 80 % |
| Despierto hablando → Normal | 99 % | 99 % | 80 % |
| Microsueño → Peligro | 69 % | 69 % | 69 % |

La tercera columna descarta usar los ojos solos como alarma: al hablar o reír, los ojos
se entrecierran más de 1 s. El umbral de ojo cerrado de la regla se fijó después en 0,18:

| % del tiempo (train+val) | EAR < 0,21 | EAR < 0,18 | EAR < 0,15 |
|---|---|---|---|
| Despierto en silencio → Peligro | 11 % | 7 % | 3 % |
| Microsueño → Peligro | 69 % | 67 % | 60 % |

0,18 reduce las falsas alarmas sin perder apenas microsueños, que son la prioridad (FNR).
El modelo sigue usando 0,21 para su PERCLOS interno, que es con lo que se entrenó.

### 2. Datos de conductores despiertos: YawDD

[YawDD](https://ieee-dataport.org/open-access/yawdd-yawning-detection-dataset)
(Abtahi et al., 2014) contiene videos grabados en coches reales con la cámara bajo el
espejo, a 640×480 y 30 fps.

| Archivos | Clase | Videos |
|---|---|---|
| `*-Normal.avi` (conduce en silencio) | Awake | 105 |
| `*-Talking.avi` (conduce hablando) | Awake | 100 |
| `*-Yawning.avi` | Yawning | 102 |
| `*-Talking&Yawning.avi` | descartados (mezclan estados) | 13 |

- **Splits por persona:** `scripts/build_yawdd_splits.py` asigna 64 / 13 / 13 personas a
  train / val / test, estratificadas por género. Ninguna persona aparece en dos splits.
- **Features:** se extraen igual que las de NITYMED y se remuestrean a 25 fps (cara
  detectada en el 99,3 % de los fotogramas).

### 3. Modelo de 3 clases

`src/stage2_temporal_analysis/multiclass.py`, con la configuración
`configs/threeclass_bilstm.json`:

- **Arquitectura y features:** las del mejor binario del Sprint 4 (BiLSTM; ojos + boca +
  PERCLOS), con salida softmax de 3 clases.
- **Validación cruzada:** `StratifiedGroupKFold` de 5 pliegues. El grupo es la persona en
  YawDD (sus videos normal, hablando y bostezando nunca se reparten entre pliegues) y el
  video en NITYMED.
- **Entrenamiento:** pesos de clase balanceados y early stopping sobre personas distintas
  de las del pliegue.
- **Test:** evaluado una sola vez.

## Resultados (decisión por video, solo el modelo)

| | Videos | Bal. acc. | Acierto despierto | Acierto bostezo | Acierto microsueño |
|---|---|---|---|---|---|
| Validación cruzada | 375 | 78,8 % | 73,7 % | 87,8 % | 75,0 % (12/16) |
| Test | 58 | 86,4 % | 73,1 % (19/26) | 86,2 % (25/29) | 100 % (3/3) |

**Sistema completo** (regla + modelo; reparto del tiempo por nivel en los videos de test,
evaluado tras fijar la regla en train+val):

| Videos de test | Normal | Precaución | Peligro |
|---|---|---|---|
| Despierto en silencio (YawDD) | 95 % | 0 % | 5 % |
| Despierto hablando (YawDD) | 100 % | 0 % | 0 % |
| Bostezo (NITYMED / YawDD) | 39 % / 52 % | 59 % / 48 % | 2 % / 1 % |
| Microsueño (NITYMED) | 13 % | 0 % | 87 % |
| 8 videos `Awake` del equipo | 100 % | 0 % | 0 % |

## Limitaciones

- **Día frente a noche.** Los despiertos son todos de YawDD (de día) y los microsueños
  todos de NITYMED (de noche). Con solo videos de bostezo, un clasificador adivina el
  dataset con AUC 0,91 por video, sobre todo por el ruido del EAR (0,028 de noche frente
  a 0,021 de día). Parte de la separación despierto/microsueño puede deberse al dominio.
  Falta un conductor despierto grabado de noche para comprobarlo.
- **Boca quieta.** El modelo confunde a veces a un conductor callado y quieto con un
  microsueño: en validación cruzada, 20 de 52 videos en silencio sin gafas. Hablar, en
  cambio, se reconoce casi siempre como despierto. La regla de evidencia corrige la
  mayoría de estos casos.
- **Sonrisas y ojos entrecerrados.** El modelo no distingue una sonrisa de un bostezo; lo
  evita la regla, que exige ver la boca abierta para dar Precaución.
- **Gafas de sol:** impiden medir bien el EAR (12 personas de YawDD las llevan).
- **Una sola semilla y un solo video despierto externo.**

## Reproducción

```
python scripts/build_yawdd_splits.py
python -m src.stage2_temporal_analysis.extract --windows-prefix yawdd_windows \
    --output-dir data/processed/features_yawdd --target-fps 25 --workers 8
python -m src.stage2_temporal_analysis.multiclass --config configs/threeclass_bilstm.json
python -m src.stage2_temporal_analysis.multiclass --config configs/threeclass_bilstm.json --test
python scripts/export_web.py
node web/verify.js
```

YawDD se descarga de IEEE DataPort (cuenta gratuita) o de
`http://skuld.cs.umass.edu/traces/mmsys/2014/user06.tar` (5,3 GB) y se descomprime en
`data/raw/yawdd/`. Su licencia permite el uso en investigación y restringe publicar
capturas de los videos.

## Videos externos de prueba

Los videos de conductores despiertos grabados o reunidos por el equipo están en
`data/raw/awake_tests/`, fuera de las carpetas de NITYMED y YawDD, para que ningún script
de splits o de entrenamiento los incluya. Se usan solo como prueba externa, por ejemplo
en el modo "Cámara o video propio" de la página.
