# Etapa A - Interpretación y limitaciones

Cifras completas en [stage1_results.md](stage1_results.md).

## Protocolo

- Hiperparámetros y parada temprana se deciden solo con `val`. `test` se evaluó una vez por modelo, con todos los modelos ya entrenados.
- Entrenamiento en dos fases: cabeza con el backbone congelado y ajuste fino del 30 % superior (BatchNorm congelado).
- `mobilenetv2_eyes` se entrenó dos veces en la misma máquina con un historial idéntico. Los demás no se repitieron.
- Única iteración de ajuste: `mobilenetv2_mouth` paró tras 4 épocas de ajuste fino. Los `*_mouth_tuned` (lr 3e-5, hasta 30 épocas, paciencia 8) se aplicaron a ambos backbones. Los originales se conservan.
- Sin pesos de clase: los splits están balanceados. La lógica existe y se activa con ratio > 1,2.

## Experimento 2: MobileNetV2 vs. ResNet50V2 (test)

| Tarea | MobileNetV2 | ResNet50V2 |
|---|---|---|
| Ojos: accuracy / FNR | 99,54 % / 0,00 % | 100,00 % / 0,00 % |
| Boca (tuned): accuracy / FNR / FPR | 92,63 % / 6,48 % / 8,26 % | 97,70 % / 1,85 % / 2,75 % |
| Cuatro clases: accuracy | 96,32 % | 97,24 % |
| Tamaño / latencia CPU | 25 MB / ~10 ms | 236 MB / ~30 ms |

- **Ojos:** empate práctico; difieren en una imagen de 218. MobileNetV2 basta.
- **Boca:** ResNet50V2 es mejor (5 errores frente a 16 de 217).
- **Binarios vs. cuatro clases:** en boca, los binarios ajustados tienen menor FNR en test que el de cuatro clases (MobileNetV2 6,48 % vs. 11,11 %; ResNet50V2 1,85 % vs. 7,41 %). La comparación no es limpia: solo los binarios de boca recibieron el ajuste extra.
- **Selección por `val`:** binarios de ResNet50V2 si prima la FNR; MobileNetV2 (ojos + boca tuned) si prima el coste.

## Limitaciones

- **Posible fuga por persona.** No hay identificador de sujeto y los splits solo agrupan casi duplicados. El 69 % de los `yawn` y el 46 % de los `no_yawn` de test tienen en train un archivo con número contiguo, lo que sugiere (no demuestra) el mismo conductor en ambos. Las cifras de boca son probablemente optimistas.
- **Muestra pequeña y una semilla.** Unas 109 imágenes por clase en test: un error mueve la FNR 0,9 puntos. Con 0 errores de 109, la cota superior del 95 % es aproximadamente 3 %. No se estimó la varianza entre semillas.
- **Dominio.** Los ojos son primeros planos y la boca es la cabina completa a 224x224. El modelo de cuatro clases puede separar ambos pares por encuadre, lo que infla su accuracy global. En NITYMED habrá que recortar ojos antes de usar estos modelos.
- **Latencia.** Mediana de 50 pasadas con batch 1 en una máquina de escritorio, sin decodificación. Medida bajo carga subía 2-3 veces.
- **Python.** Se usó 3.13.13 porque 3.12 no estaba instalado; el Sprint 1 declaraba 3.12.

## Conflictos `yawn`/`no_yawn`

Se revisó visualmente una muestra (hasta 4 imágenes por clase) de los 8 clústeres, todos en train. Corresponden a la misma persona con y sin bostezo, no a etiquetas contradictorias. Excepción: en el grupo 791, dos de las tres imágenes `yawn` muestran la boca cerrada. No se modificó ninguna etiqueta.

## Reproducción

```
python scripts/run_stage1.py train
python scripts/run_stage1.py val
python scripts/run_stage1.py test    # se niega a repetir si ya hay informe
python scripts/report_stage1.py
```

Los modelos y resultados quedan en `models/stage1/` y `results/stage1/`, ambos fuera de git.
