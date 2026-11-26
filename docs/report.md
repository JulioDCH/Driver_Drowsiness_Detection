# Detección de somnolencia en conductores mediante Deep Learning

Informe técnico final. Cifras detalladas por etapa en `docs/stage1_results.md`, `docs/stage4_results.md` y `docs/experiment6_cross_dataset.md`. Entorno y comandos en `docs/reproducibility.md`.

## Resumen ejecutivo

El proyecto implementa un pipeline de dos etapas: clasificación de ojos y boca sobre imágenes (Etapa A) y análisis temporal de videos nocturnos (Etapa B). En el dominio de cada dataset los resultados son sólidos: 99,5-100 % en ojos y 92,6-97,7 % en boca, y 95,2 % de balanced accuracy en validación cruzada para el mejor modelo temporal. Sin embargo, la etiqueta temporal disponible no es "alerta vs somnolencia" sino **microsueño vs bostezo**, y la transferencia de los modelos de imagen a los videos falla (AUC 0,48-0,60). El prototipo de tres niveles funciona como demostración, no como sistema de seguridad.

## Objetivo

Detectar signos de somnolencia combinando:

1. Un clasificador ligero de estado ocular (abierto/cerrado) y bucal (bostezo/no bostezo).
2. Un modelo temporal sobre features faciales (EAR, MAR, pose, PERCLOS) extraídas de video nocturno.

## Datos

| Dataset | Uso | Contenido |
|---|---|---|
| Drowsiness Dataset (Kaggle) | Etapa A | 2.900 imágenes: Open 726, Closed 726, no_yawn 725, yawn 723 |
| NITYMED (Kaggle) | Etapa B | 126 videos, 1280x720, 25 fps, 97,7 min: Microsleep 19, Yawning 107 |

- La auditoría (`docs/data_audit.md`) encontró 0 imágenes corruptas y 1.040 resoluciones distintas; los ojos van de 50x45 a 1.625x1.625 y la boca es fija 640x480.
- Se detectaron 8 clústeres de similitud que mezclan `yawn` y `no_yawn` (73 archivos). La revisión visual indica que son la misma persona con y sin bostezo, no etiquetas contradictorias.
- NITYMED no tiene grabaciones de conductor alerta: sus dos categorías son eventos de somnolencia.

## Particiones

- Imágenes: agrupadas por similitud (dHash Hamming ≤ 6 y NCC ≥ 0,98) y asignadas por clúster; 2.029 / 436 / 435 sin ningún clúster cruzando splits.
- Videos: split a nivel de video, estratificado por categoría y género; 88 / 19 / 19.
- Ventanas: 30 frames con stride 15; 6.409 / 1.701 / 1.479.
- Semilla 42 en todo el pipeline. Detalle en `docs/splits.md`.

## Etapa A - Clasificación de imagen

Transfer learning con MobileNetV2 y ResNet50V2, entrada 224x224, dos fases (cabeza y ajuste fino del 30 % superior), Adam, early stopping y aumento de datos.

**Test (una sola evaluación por modelo)**

| Tarea | Modelo | Accuracy | FNR | FPR |
|---|---|---|---|---|
| Ojos | MobileNetV2 | 99,54 | 0,00 | 0,92 |
| Ojos | ResNet50V2 | 100,00 | 0,00 | 0,00 |
| Boca (tuned) | MobileNetV2 | 92,63 | 6,48 | 8,26 |
| Boca (tuned) | ResNet50V2 | 97,70 | 1,85 | 2,75 |
| Cuatro clases | MobileNetV2 | 96,32 | - | - |
| Cuatro clases | ResNet50V2 | 97,24 | - | - |

- MobileNetV2 (25 MB, ~10 ms por imagen) basta para ojos; ResNet50V2 (236 MB, ~30 ms) es mejor en boca.
- La formulación de cuatro clases puede separar los pares por encuadre (ojos en primer plano, boca en cabina), lo que infla su accuracy global.

## Etapa B - Features y baseline

Extracción con MediaPipe Face Landmarker (Tasks API) sobre los 146.484 frames.

| Medida | Valor |
|---|---|
| Frames con cara | 98,1 % |
| Ventanas con al menos un frame detectado | 9.573 de 9.589 (99,8 %) |
| Peor video | 80,3 % (`P1042776`) |
| Videos con pasajero en algún frame | 13 |

Baseline por umbrales, con reglas EAR/MAR/PERCLOS y decisión por fracción de ventanas marcadas:

| Split | Bal. acc. | FNR | FPR |
|---|---|---|---|
| Validación cruzada | 60,2 | 50,0 | 29,7 |
| Test | 81,2 | 0,0 | 37,5 |

La regla final conserva solo PERCLOS > 0,20 con fracción de ventanas ≥ 0,30.

## Modelos temporales

Protocolo: validación cruzada de 5 pliegues sobre 107 videos de train+val, decisión por media de probabilidades por video, pesos de clase balanceados, test evaluado una vez.

**Validación cruzada (16 microsueño / 91 bostezo)**

| Configuración | Features | Bal. acc. | FNR | FPR | AUC |
|---|---|---|---|---|---|
| Baseline | EAR/MAR/PERCLOS | 60,2 | 50,0 | 29,7 | 0,637 |
| BiLSTM | ojos | 67,1 | 43,8 | 22,0 | 0,793 |
| BiLSTM | ojos + boca | 94,1 | 6,2 | 5,5 | 0,978 |
| BiLSTM | ojos + boca + PERCLOS | **95,2** | 6,2 | 3,3 | **0,982** |
| BiLSTM | ojos + boca + pose | 84,2 | 25,0 | 6,6 | 0,929 |
| BiLSTM | todo + PERCLOS | 92,1 | 12,5 | 3,3 | 0,963 |
| 1D-CNN | todo + PERCLOS | 90,5 | 12,5 | 6,6 | 0,951 |
| CNN-Transformer | todo + PERCLOS | 91,6 | 12,5 | 4,4 | 0,930 |
| LSTM | todo + PERCLOS | 87,9 | 18,8 | 5,5 | 0,959 |

**Test (19 videos, 3 de microsueño)**

- Ojos + boca, con o sin PERCLOS: 19/19 correctos, FNR 0 %.
- Las cuatro arquitecturas con todas las features fallan 1 de los 3 microsueños (FNR 33 %).
- Baseline: detecta los 3 microsueños con 6 falsas alarmas de 16.

**Lectura**

- La boca es la feature decisiva (94-95 % frente a 67 % solo ojos). Es esperable: la clase negativa son videos de bostezo.
- La pose de cabeza empeora el resultado con ~100 videos.
- PERCLOS aporta en los tres grupos de features (+1,1 a +7,9 puntos).
- Las diferencias entre arquitecturas son menores que el efecto de un solo video; no deben leerse como ranking.
- Coste: el 1D-CNN es el más barato (4.545 parámetros, 0,48 ms por ventana); el BiLSTM, 11.809 parámetros y 1,14 ms.

## Experimento 6 - Generalización imagen → NITYMED

Los modelos de Etapa A se aplicaron a 4.883 frames muestreados de los 126 videos (98,1 % con cara), con recortes de ojos y de boca/cara.

| Señal | AUC global | AUC val | AUC test | FNR | FPR |
|---|---|---|---|---|---|
| Ojos P(Closed) | 0,595 | 0,917 | 0,521 | 10,5 | 73,8 |
| Boca sobre cara | 0,571 | 0,229 | 0,625 | 18,7 | 57,9 |
| Boca sobre frame | 0,482 | 0,188 | 0,479 | 18,7 | 63,2 |

- La señal de ojos conserva el orden (correlación −0,66 con EAR a nivel de video) pero se sesga a `Closed`: P media 0,87 en todos los videos y FPR 74 %.
- La señal de boca no sigue al MAR (correlación 0,04).
- Conclusión: no hay transferencia utilizable; es un fallo de dominio, no de preprocesado (el mismo pipeline reproduce 100 % en ojos y 94 % en boca sobre las imágenes de validación de Etapa A).

## Demo de tres niveles

`scripts/run_demo.py` aplica el modelo `stage4_ablation_eyes_mouth_perclos` a las ventanas de un video y suaviza la probabilidad con una media rodante de 20 ventanas (~12 s).

| Nivel | Regla | Presentación |
|---|---|---|
| Normal | p < 0,25 | verde |
| Precaución | 0,25 ≤ p < 0,50 | amarillo |
| Peligro | p ≥ 0,50 | rojo |

Resultados de ejemplo:

| Video | Ventanas | p media | Nivel final | Reparto |
|---|---|---|---|---|
| Microsueño (P1043106) | 205 | 0,60 | Peligro | 100 % Peligro |
| Bostezo (P1042778) | 98 | 0,45 | Precaución | 69 % Precaución, 31 % Peligro |

Los cortes son una capa de presentación, no umbrales calibrados.

## Discusión

- El pipeline de dos etapas funciona dentro de cada dominio: la clasificación de imagen es casi perfecta en ojos y alta en boca; los modelos temporales separan microsueño de bostezo con 94-95 % de balanced accuracy en validación cruzada.
- La ganancia de los modelos sobre el baseline (95,2 % frente a 60,2 %) proviene sobre todo de la boca, lo que revela que la tarea aprendida es "reconocer bostezos".
- La generalización entre datasets no se sostiene. El dominio de NITYMED (cabina nocturna, otra cámara, otra iluminación) es demasiado distinto de los recortes de imagen.
- El demo es útil como pieza de comunicación del pipeline, pero su salida no debe interpretarse como un juicio de alerta.

## Limitaciones

- **La tarea no es alerta vs somnolencia.** No hay datos de conductor alerta ni anotaciones por intervalo; cada ventana hereda la etiqueta del video, incluidas las ventanas sin eventos.
- **Posible solapamiento de sujetos.** Los nombres de NITYMED son identificadores de grabación, no de conductor; los pliegues y el test podrían compartir personas.
- **Test pequeño.** Solo 3 videos de microsueño; un video mueve la FNR 33 puntos. La evidencia principal es la validación cruzada.
- **Etapa A con posible fuga por persona.** No hay identificador de sujeto; las métricas de boca son probablemente optimistas.
- **PERCLOS de 1,2 s.** Muy por debajo de la definición habitual de un minuto.
- **Una sola semilla.** Se reporta la varianza entre pliegues, no entre semillas.
- **Resoluciones heterogéneas.** Los ojos se redimensionan a 224x224 desde tamaños muy distintos.
- **Demo limitado a videos con features ya extraídas.**

## Conclusiones

1. Es viable entrenar clasificadores ligeros y precisos de ojos y boca con transfer learning.
2. Las features temporales de MediaPipe permiten separar microsueño de bostezo con alta exactitud en validación cruzada, muy por encima del baseline por umbrales.
3. La combinación ojos + boca es suficiente; la pose no aporta y PERCLOS suma poco.
4. Los modelos de imagen no transfieren al video nocturno: cualquier uso del demo sobre escenas nuevas exige reentrenar o adaptar el dominio.
5. Para avanzar hacia un detector de alerta real hacen falta datos de conductores alertas, anotaciones por intervalo e identificadores de sujeto.

## Referencias

- Phan et al. (2021). *An Efficient Approach for Detecting Driver Drowsiness Based on Deep Learning*. https://doi.org/10.3390/app11188441
- Rahmawati et al. (2025). Facial-feature-based driver drowsiness research (MediaPipe, EAR/MAR/pose, 1D-CNN/LSTM/BiLSTM).
- Bouyer et al. (2026). CNN-Transformer-based driver drowsiness detection. https://doi.org/10.1007/s44163-026-01575-8
