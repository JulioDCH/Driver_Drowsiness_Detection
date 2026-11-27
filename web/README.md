# Página web del proyecto

Simulador del proyecto en una sola página con cuatro pestañas: **Proyecto**, **Datos**,
**Resultados** y **Probar**. No necesita instalación ni servidor propio: el modelo temporal
de 3 clases (`threeclass_bilstm`: despierto, bostezo y microsueño) se ejecuta en el
navegador.

## Abrir

- **Rápido:** doble clic en `web/index.html`. Funcionan todas las pestañas y los modos
  "Videos de prueba" y "Simulador".
- **Con cámara o video propio:** el navegador solo permite la cámara desde un servidor.
  Desde la carpeta `web/`:

  ```
  python -m http.server 8000
  ```

  Abre http://localhost:8000. La primera vez descarga MediaPipe (~10 MB), así que
  necesita internet.

Enlaces directos: `index.html#data`, `#results`, `#replay`, `#simulate`, `#live`.

## Modos de prueba

| Modo | Qué hace |
|---|---|
| Videos de prueba | Reproduce las features reales de los 58 videos de test (19 de NITYMED y 39 de YawDD), que el modelo no vio al entrenar, y compara la decisión con la clase real. |
| Simulador | Genera 60 s de señal (parpadeos, microsueños, bostezos) calibrada con los videos reales y la pasa por el sistema. |
| Cámara o video propio | Calcula EAR y MAR en vivo con MediaPipe y aplica el sistema cada 15 fotogramas. Nada sale del navegador. |

## Niveles

El modelo da la clase más probable en las últimas 20 ventanas (~12 s), y cada nivel
exige además ver la evidencia que le corresponde en el último minuto:

- **Peligro:** el modelo dice microsueño **y** hay un cierre de ojos ≥ 0,5 s (EAR < 0,18)
  o PERCLOS ≥ 10 % (con al menos 10 s de historia).
- **Precaución:** el modelo dice bostezo o microsueño **y** se vio un bostezo (MAR > 0,5
  durante ≥ 1 s).
- **Normal:** en cualquier otro caso. Una sonrisa (ojos entrecerrados, boca cerrada) queda
  en Normal.

La misma regla está en Python (`src/pipeline/alert_levels.py`); un test comprueba que ambas
dan los mismos niveles.

Reparto del tiempo por nivel en los videos de test, con el sistema completo:

| Caso | Normal | Precaución | Peligro |
|---|---|---|---|
| 8 videos `Awake` del equipo (incluida la sonrisa) | 100 % | 0 % | 0 % |
| Despierto en silencio (YawDD) | 95 % | 0 % | 5 % |
| Despierto hablando (YawDD) | 100 % | 0 % | 0 % |
| Bostezo (NITYMED / YawDD) | 39 % / 52 % | 59 % / 48 % | 2 % / 1 % |
| Microsueño (NITYMED) | 13 % | 0 % | 87 % |

Detalle del modelo, sus datos y sus limitaciones: [docs/threeclass_awake.md](../docs/threeclass_awake.md).

## Archivos

| Archivo | Contenido |
|---|---|
| `index.html`, `style.css`, `app.js` | Página e interfaz |
| `model.js` | BiLSTM, preprocesado y regla de signos en JavaScript (mismo cálculo que `src/stage2_temporal_analysis`) |
| `simulate.js` | Generador de señales del simulador |
| `data.js` | Pesos del modelo, features de test y cifras del proyecto (generado) |
| `reference.json`, `verify.js` | Comprobación del modelo JavaScript frente a Keras |

## Regenerar y verificar

Requiere los artefactos de los Sprints 1-4 y del modelo de 3 clases (`models/`,
`data/processed/`, `results/`):

```
python scripts/export_web.py
node web/verify.js
```

`verify.js` compara las 2.895 ventanas de test con las probabilidades de Keras. La
diferencia máxima actual es 7,9e-6, y el script falla si alguna supera 1e-4. Un video de
YawDD tiene una ventana extra al final en la página: los splits estiman los fotogramas
tras pasar de 30 a 25 fps y la página usa los reales.

## Limitaciones

- Los conductores despiertos vienen de YawDD (de día) y los microsueños de NITYMED (de
  noche), así que el modelo puede apoyarse en parte en el día o la noche. La regla de
  evidencia no es aprendida; se probó con ocho videos despiertos externos.
- En el modo cámara, EAR y MAR salen de MediaPipe para navegador. En la prueba con un
  video de NITYMED se acercaron a los de Python sin ser idénticos (EAR 0,095 frente a 0,085).
- Si el equipo procesa menos de 25 fotogramas por segundo, cada ventana abarca más tiempo
  real que en el entrenamiento.
- Es un prototipo de investigación, no un sistema de seguridad.
