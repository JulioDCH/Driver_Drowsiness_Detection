// Builds the IEEE-format Word version of the paper (paper/articulo_ieee.docx).
//   npm install docx@9     (once, anywhere on NODE_PATH)
//   node paper/build_docx.js
// Same content as paper/main.tex. Figures come from paper/figures/*.png
// (python paper/make_figures.py).
const fs = require("fs");
const path = require("path");
const {
  AlignmentType, BorderStyle, Document, ImageRun, LevelFormat, Math: OMath, MathFraction, MathRun,
  MathSubScript, MathSum, Packer, Paragraph, SectionType, Tab, TabStopType, Table, TableCell,
  TableRow, TextRun, VerticalAlign, WidthType,
} = require("docx");

const DIR = __dirname;
const FONT = "Times New Roman";
const COL = 5040;            // column width in DXA (3.5 in)
const COL_PX = 336;          // same width in pixels at 96 dpi

// ---------- inline helpers ----------
const t = (text, o = {}) => new TextRun({ text, font: FONT, ...o });
const i = (text, o = {}) => t(text, { italics: true, ...o });
const b = (text, o = {}) => t(text, { bold: true, ...o });
const sub = (base, index, o = {}) => [i(base, o), i(index, { subScript: true, ...o })];
const runs = (parts) => parts.flat().map((p) => (typeof p === "string" ? t(p) : p));

// ---------- block helpers ----------
const body = (...parts) => new Paragraph({
  alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 245 },
  spacing: { after: 0, line: 240 },
  children: runs(parts),
});

const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"];
let sectionNumber = 0;
let subNumber = 0;
const h1 = (title, numbered = true) => {
  subNumber = 0;
  const label = numbered ? `${ROMAN[sectionNumber++]}. ` : "";
  return new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { before: 200, after: 100 },
    keepNext: true,
    children: [t(label + title, { smallCaps: true, size: 20 })],
  });
};
const h2 = (title) => new Paragraph({
  spacing: { before: 120, after: 60 },
  keepNext: true,
  children: [i(`${String.fromCharCode(65 + subNumber++)}. ${title}`)],
});

const bullet = (...parts) => new Paragraph({
  numbering: { reference: "bullets", level: 0 },
  alignment: AlignmentType.JUSTIFIED,
  spacing: { after: 0 },
  children: runs(parts),
});

// Display equation centred in the column with its number on the right. A
// borderless two-cell table keeps the equation alone in its paragraph, which
// Word renders in display (full-size) style.
let equationNumber = 0;
const equation = (mathChildren) => {
  const cellBorders = { top: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
    bottom: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
    left: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" },
    right: { style: BorderStyle.NONE, size: 0, color: "FFFFFF" } };
  return [
    new Table({
      columnWidths: [4440, 600],
      width: { size: COL, type: WidthType.DXA },
      rows: [new TableRow({ children: [
        new TableCell({ width: { size: 4440, type: WidthType.DXA }, borders: cellBorders,
          verticalAlign: VerticalAlign.CENTER,
          children: [new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 60 },
            children: [new OMath({ children: mathChildren })] })] }),
        new TableCell({ width: { size: 600, type: WidthType.DXA }, borders: cellBorders,
          verticalAlign: VerticalAlign.CENTER,
          children: [new Paragraph({ alignment: AlignmentType.RIGHT,
            children: [t(`(${++equationNumber})`)] })] }),
      ] })],
    }),
  ];
};

let figureNumber = 0;
const figure = (file, caption, widthShare = 1) => {
  const png = fs.readFileSync(path.join(DIR, "figures", file));
  const width = png.readUInt32BE(16), height = png.readUInt32BE(20);
  const w = Math.round(COL_PX * widthShare);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER,
      spacing: { before: 120, after: 40 },
      keepNext: true,
      children: [new ImageRun({ type: "png", data: png, transformation: { width: w, height: Math.round(w * height / width) } })],
    }),
    new Paragraph({
      alignment: AlignmentType.JUSTIFIED,
      spacing: { after: 160 },
      children: [t(`Fig. ${++figureNumber}. `, { size: 16 }), t(caption, { size: 16 })],
    }),
  ];
};

let tableNumber = 0;
const line = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const table = (caption, widths, rows, numericFrom = 1) => {
  const n = ++tableNumber;
  const cell = (text, r, c) => new TableCell({
    width: { size: widths[c], type: WidthType.DXA },
    verticalAlign: VerticalAlign.CENTER,
    margins: { top: 20, bottom: 20, left: 60, right: 60 },
    borders: {
      top: r === 0 ? line : none,
      bottom: r === 0 || r === rows.length - 1 ? line : none,
      left: none, right: none,
    },
    children: [new Paragraph({
      alignment: c >= numericFrom && r > 0 ? AlignmentType.RIGHT : AlignmentType.LEFT,
      children: [t(text, { size: 16, bold: false })],
    })],
  });
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { before: 160, after: 0 }, keepNext: true,
      children: [t(`Tabla ${ROMAN[n - 1]}`, { smallCaps: true, size: 16 })],
    }),
    new Paragraph({
      alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
      children: [t(caption, { smallCaps: true, size: 16 })],
    }),
    new Table({
      alignment: AlignmentType.CENTER,
      columnWidths: widths,
      width: { size: widths.reduce((a, x) => a + x, 0), type: WidthType.DXA },
      rows: rows.map((row, r) => new TableRow({ children: row.map((text, c) => cell(text, r, c)) })),
    }),
    new Paragraph({ spacing: { after: 120 }, children: [] }),
  ];
};

// ---------- math ----------
const norm = (a, ai, bb, bi) => [
  new MathRun("‖"), new MathSubScript({ children: [new MathRun(a)], subScript: [new MathRun(ai)] }),
  new MathRun("−"), new MathSubScript({ children: [new MathRun(bb)], subScript: [new MathRun(bi)] }),
  new MathRun("‖"),
];
const earEquation = [
  new MathRun("EAR="),
  new MathFraction({
    numerator: [...norm("p", "2", "p", "6"), new MathRun("+"), ...norm("p", "3", "p", "5")],
    denominator: [new MathRun("2"), ...norm("p", "1", "p", "4")],
  }),
];
const marEquation = [
  new MathRun("MAR="),
  new MathFraction({
    numerator: [
      new MathFraction({ numerator: [new MathRun("1")], denominator: [new MathRun("3")] }),
      new MathSum({
        children: norm("u", "k", "l", "k"),
        subScript: [new MathRun("k=1")],
        superScript: [new MathRun("3")],
      }),
    ],
    denominator: norm("c", "1", "c", "2"),
  }),
];

// ---------- references ----------
const ri = (text) => i(text, { size: 16 });
const REFERENCES = [
  ["A.-C. Phan, N.-H.-Q. Nguyen, T.-N. Trieu y T.-C. Phan, “An efficient approach for detecting driver drowsiness based on deep learning,” ", ri("Applied Sciences"), ", vol. 11, no. 18, art. 8441, 2021, doi: 10.3390/app11188441."],
  ["Rahmawati ", ri("et al."), ", estudio de detección de somnolencia basado en rasgos faciales con MediaPipe, EAR, MAR y pose, y comparación de 1D-CNN, LSTM y BiLSTM, ", ri("Communications in Science and Technology"), ", 2025."],
  ["Bouyer ", ri("et al."), ", detección de somnolencia del conductor con una arquitectura híbrida CNN-Transformer, 2026, doi: 10.1007/s44163-026-01575-8."],
  ["T. Soukupová y J. Čech, “Real-time eye blink detection using facial landmarks,” en ", ri("Proc. 21st Computer Vision Winter Workshop"), ", 2016."],
  ["D. F. Dinges y R. Grace, “PERCLOS: A valid psychophysiological measure of alertness as assessed by psychomotor vigilance,” Federal Highway Administration, Tech. Brief FHWA-MCRT-98-006, 1998."],
  ["C. Lugaresi ", ri("et al."), ", “MediaPipe: A framework for building perception pipelines,” arXiv:1906.08172, 2019."],
  ["Y. Kartynnik, A. Ablavatski, I. Grishchenko y M. Grundmann, “Real-time facial surface geometry from monocular video on mobile GPUs,” arXiv:1907.06724, 2019."],
  ["S. Abtahi, M. Omidyeganeh, S. Shirmohammadi y B. Hariri, “YawDD: A yawning detection dataset,” en ", ri("Proc. 5th ACM Multimedia Systems Conf."), ", 2014, pp. 24–28."],
  ["R. Ghoddoosian, M. Galib y V. Athitsos, “A realistic dataset and baseline temporal model for early drowsiness detection,” en ", ri("Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition Workshops"), ", 2019."],
  ["D. Perumandla, “Drowsiness Dataset,” Kaggle. [En línea]. Disponible: https://www.kaggle.com/datasets/dheerajperumandla/drowsiness-dataset"],
  ["N. Petrellis, “NITYMED,” Kaggle. [En línea]. Disponible: https://www.kaggle.com/datasets/nikospetrellis/nitymed"],
  ["M. Sandler, A. Howard, M. Zhu, A. Zhmoginov y L.-C. Chen, “MobileNetV2: Inverted residuals and linear bottlenecks,” en ", ri("Proc. IEEE Conf. Computer Vision and Pattern Recognition"), ", 2018, pp. 4510–4520."],
  ["K. He, X. Zhang, S. Ren y J. Sun, “Identity mappings in deep residual networks,” en ", ri("Proc. European Conf. Computer Vision"), ", 2016, pp. 630–645."],
  ["D. P. Kingma y J. Ba, “Adam: A method for stochastic optimization,” en ", ri("Proc. Int. Conf. Learning Representations"), ", 2015."],
  ["S. Hochreiter y J. Schmidhuber, “Long short-term memory,” ", ri("Neural Computation"), ", vol. 9, no. 8, pp. 1735–1780, 1997."],
  ["M. Schuster y K. K. Paliwal, “Bidirectional recurrent neural networks,” ", ri("IEEE Trans. Signal Processing"), ", vol. 45, no. 11, pp. 2673–2681, 1997."],
  ["A. Vaswani ", ri("et al."), ", “Attention is all you need,” en ", ri("Advances in Neural Information Processing Systems"), ", 2017, pp. 5998–6008."],
  ["F. Pedregosa ", ri("et al."), ", “Scikit-learn: Machine learning in Python,” ", ri("J. Machine Learning Research"), ", vol. 12, pp. 2825–2830, 2011."],
];
// ---------- title block (one column) ----------
const AUTHORS = [
  ["Adriano Jesús Medrano Garay", "adriano.medrano@unmsm.edu.pe"],
  ["Julio Daniel Chavez Huamani", "julio.chavezh@unmsm.edu.pe"],
  ["Oder Pedro Quincho Cordova", "oder.quincho@unmsm.edu.pe"],
];
const authorCell = ([name, mail]) => new TableCell({
  width: { size: 3480, type: WidthType.DXA },
  borders: { top: none, bottom: none, left: none, right: none },
  children: [
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t(name, { size: 22 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [i("Universidad Nacional Mayor de San Marcos", { size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t("Lima, Perú", { size: 20 })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, children: [t(mail, { size: 20 })] }),
  ],
});
const titleBlock = [
  new Paragraph({
    alignment: AlignmentType.CENTER,
    spacing: { after: 240 },
    children: [t("Detección de somnolencia en conductores mediante análisis temporal de rasgos faciales y aprendizaje profundo", { size: 48 })],
  }),
  new Table({
    alignment: AlignmentType.CENTER,
    columnWidths: [3480, 3480, 3480],
    width: { size: 10440, type: WidthType.DXA },
    rows: [new TableRow({ children: AUTHORS.map(authorCell) })],
  }),
  new Paragraph({ spacing: { after: 200 }, children: [] }),
];

// ---------- body (two columns) ----------
const abstractText = "La somnolencia al volante reduce la atención y el tiempo de reacción y puede provocar microsueños. Este trabajo presenta un sistema de dos etapas que detecta signos de somnolencia a partir de la cara del conductor. En la primera etapa, clasificadores de imagen basados en transfer learning (MobileNetV2 y ResNet50V2) reconocen el estado de ojos y boca con una exactitud de 99,5–100 % y 92,6–97,7 % en test, respectivamente. En la segunda, MediaPipe localiza 478 puntos faciales por fotograma, de los que se derivan la relación de aspecto del ojo (EAR), la de la boca (MAR) y PERCLOS; una red BiLSTM analiza ventanas de 1,2 s. Con videos nocturnos de NITYMED, el mejor modelo separa microsueño de bostezo con una exactitud balanceada de 95,2 % en validación cruzada, frente a 60,2 % de un baseline por umbrales. Como NITYMED no contiene conductores despiertos, se incorporó YawDD y se entrenó un modelo de tres clases (despierto, bostezo y microsueño) con validación agrupada por persona, que alcanza 86,4 % de exactitud balanceada en test. Una regla de evidencia exige que cada nivel de alerta se apoye en un cierre de ojos o en un bostezo observado; con ella, los conductores despiertos permanecen en el nivel Normal el 95–100 % del tiempo y los microsueños se señalan como Peligro el 87 %. El sistema se ejecuta en el navegador. Se discuten sus limitaciones, en especial la confusión entre el estado del conductor y las condiciones de grabación diurna y nocturna.";

const content = [
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 80 },
    children: [b("Resumen", { italics: true, size: 18 }), b("—" + abstractText, { size: 18 })],
  }),
  new Paragraph({
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 120 },
    children: [b("Palabras clave", { italics: true, size: 18 }), b("—detección de somnolencia, visión por computadora, aprendizaje profundo, BiLSTM, MediaPipe, EAR, PERCLOS, transfer learning.", { size: 18 })],
  }),

  h1("Introducción"),
  body("La somnolencia es un factor de riesgo reconocido en la seguridad vial: disminuye la vigilancia, alarga los tiempos de reacción y puede producir microsueños, episodios involuntarios en los que los ojos se cierran durante medio segundo o más. Los sistemas de monitorización del conductor basados en cámara son atractivos porque no requieren sensores en contacto con la persona."),
  body("Este trabajo estudia un sistema de visión por computadora en dos etapas. La primera clasifica imágenes de ojos y boca. La segunda analiza la evolución temporal de rasgos faciales en video para distinguir el estado del conductor. Las contribuciones son:"),
  bullet("una comparación de MobileNetV2 y ResNet50V2 para el estado de ojos y boca con particiones libres de fuga por similitud;"),
  bullet("un pipeline de rasgos faciales (EAR, MAR, PERCLOS, pose) sobre MediaPipe, con la corrección de errores de cálculo que distorsionaban los rasgos, y una comparación de cuatro arquitecturas temporales con ablaciones;"),
  bullet("un modelo de tres clases que añade la clase ", i("despierto"), " a partir de un segundo conjunto de datos, evaluado con validación agrupada por persona;"),
  bullet("una regla de evidencia que impide alarmas que la cara no muestra, y un prototipo que ejecuta el modelo en el navegador con resultados idénticos a los de entrenamiento."),

  h1("Trabajos relacionados"),
  body("Phan ", i("et al."), " [1] emplean transfer learning con MobileNetV2 y ResNet50V2 para clasificar el estado del conductor a partir de imágenes. Rahmawati ", i("et al."), " [2] extraen EAR, MAR y pose con MediaPipe y comparan 1D-CNN, LSTM y BiLSTM. Bouyer ", i("et al."), " [3] usan una arquitectura híbrida CNN-Transformer sobre secuencias de rasgos faciales con estudios de ablación y métricas orientadas a la seguridad."),
  body("La relación de aspecto del ojo fue propuesta por Soukupová y Čech [4] para detectar parpadeos a partir de puntos faciales, y PERCLOS, la proporción de tiempo con los ojos cerrados, es una de las medidas de somnolencia más utilizadas [5]. MediaPipe [6] y su malla facial de 478 puntos [7] permiten obtener estos rasgos en tiempo real. Entre los conjuntos de datos de video, YawDD [8] registra conducción normal, hablando y bostezando, y UTA-RLDD [9] ofrece estados alerta y somnoliento autodeclarados fuera del vehículo."),

  h1("Datos"),
  body("La Tabla I resume los tres conjuntos usados."),
  ...table("Conjuntos de datos", [1700, 900, 2440], [
    ["Conjunto", "Uso", "Contenido"],
    ["Drowsiness Dataset [10]", "Etapa A", "2.900 imágenes, 4 clases"],
    ["NITYMED [11]", "Etapa B", "126 videos nocturnos (19 microsueño, 107 bostezo)"],
    ["YawDD [8]", "Etapa B", "307 videos diurnos, 90 personas (205 despierto, 102 bostezo)"],
  ], 99),
  body(b("Drowsiness Dataset. "), "Contiene 2.900 imágenes equilibradas: ojos abiertos (726) y cerrados (726), recortados en primer plano, y bostezo (723) y no bostezo (725), con la cabina completa a 640×480. Una auditoría no encontró imágenes corruptas ni duplicados exactos, pero sí 221 grupos de casi duplicados (hash dHash con distancia de Hamming ≤ 6 y correlación normalizada ≥ 0,98), 8 de ellos con imágenes de ", i("yawn"), " y ", i("no_yawn"), " de la misma persona. Las particiones (70/15/15 %) se asignan por grupo, de modo que ningún grupo cruza splits."),
  body(b("NITYMED. "), "Son 126 videos nocturnos a 1280×720 y 25 fps (97,7 min). No incluye conductores despiertos: sus dos categorías son eventos de somnolencia. Las particiones se hacen por video, estratificadas por categoría y género (88/19/19 videos)."),
  body(b("YawDD. "), "De la cámara situada bajo el espejo se usan los videos de conducción en silencio (105) y hablando (100) como clase ", i("despierto"), ", y los de bostezo (102); se descartan 13 videos que mezclan ambos estados. Los videos (640×480, 30 fps) se remuestrean a 25 fps y se dividen por persona (64/13/13), de modo que nadie aparece en dos particiones."),

  h1("Metodología"),
  ...figure("pipeline.png", "Etapa B del sistema: de los puntos faciales a los niveles de alerta."),
  h2("Etapa A: clasificación de imágenes"),
  body("Se entrenan MobileNetV2 [12] y ResNet50V2 [13] preentrenadas en ImageNet, con entrada de 224×224, aumento de datos (volteo horizontal, rotación de ±10°, brillo y contraste), una cabeza densa con ", i("dropout"), " y dos fases: primero solo la cabeza y después el ajuste fino del 30 % superior de la red, con Adam [14] y parada temprana. Se comparan dos formulaciones: un clasificador de cuatro clases y dos binarios independientes (ojos y boca)."),
  h2("Rasgos faciales"),
  body("MediaPipe Face Landmarker procesa cada fotograma. Con los puntos del ojo ", ...sub("p", "1"), ", …, ", ...sub("p", "6"), " se calcula"),
  ...equation(earEquation),
  body("y con tres pares de puntos de los labios internos (", ...sub("u", "k"), ", ", ...sub("l", "k"), ") y las comisuras ", ...sub("c", "1"), " y ", ...sub("c", "2"), ","),
  ...equation(marEquation),
  body("PERCLOS es la fracción de fotogramas de la ventana con EAR < 0,21. La pose de la cabeza se obtiene de la matriz de transformación facial de MediaPipe."),
  body("Tres decisiones de implementación resultaron determinantes. Primero, los puntos se convierten a píxeles antes de calcular las razones: MediaPipe normaliza ", i("x"), " e ", i("y"), " por separado, lo que en un fotograma de 1280×720 estiraba las distancias verticales un factor 1,78. Segundo, una estimación de pose basada en solvePnP producía un cabeceo que saltaba entre +180° y −180°, por lo que se sustituyó. Tercero, se detectan hasta dos caras y se toma la más grande, ya que 13 videos muestran un pasajero. Los fotogramas sin cara se interpolan y se marcan con un canal adicional. La cara se detectó en el 98,1 % de los 146.484 fotogramas de NITYMED y en el 99,3 % de los 179.093 de YawDD."),
  h2("Modelos temporales"),
  body("Las secuencias son ventanas de 30 fotogramas (1,2 s) con paso de 15. Se comparan una 1D-CNN, una LSTM [15], una BiLSTM [16] y una CNN-Transformer ligera [17] con codificación posicional, todas con pesos de clase equilibrados. Como referencia se ajusta un baseline de reglas por umbrales sobre EAR, MAR y PERCLOS. Las ablaciones combinan ojos, boca y pose, con y sin PERCLOS."),
  h2("Modelo de tres clases"),
  body("El modelo final es una BiLSTM de 32 unidades por dirección, seguida de capas densas de 16 y 3 unidades (11.075 parámetros), que recibe EAR medio, izquierdo y derecho, MAR, PERCLOS y el indicador de cara detectada, y produce probabilidades para ", i("despierto"), ", ", i("bostezo"), " y ", i("microsueño"), ". La decisión de un video es la clase con mayor probabilidad media."),
  h2("Regla de evidencia y niveles de alerta"),
  body("Los niveles usan la media de las probabilidades de las 20 últimas ventanas (unos 12 s). Además, cada nivel exige observar en el último minuto la evidencia que le corresponde: ", i("Peligro"), " requiere que el modelo indique microsueño y que haya un cierre de ojos de al menos 0,5 s con EAR < 0,18, o PERCLOS ≥ 10 % con al menos 10 s de historia; ", i("Precaución"), " requiere que indique bostezo o microsueño y que se observe la boca abierta (MAR > 0,5) durante al menos 1 s; en otro caso el nivel es ", i("Normal"), ". La regla no se aprende: sus umbrales se fijaron con la definición de microsueño y con los datos de entrenamiento y validación."),
  h2("Protocolo de evaluación"),
  body("Todos los hiperparámetros y umbrales se eligen sin usar el conjunto de test, que se evalúa una sola vez. Como la validación de NITYMED solo contiene 3 videos de microsueño, los modelos temporales se comparan con validación cruzada de 5 pliegues estratificados sobre los videos de entrenamiento y validación. En el modelo de tres clases los pliegues se agrupan por persona en YawDD (StratifiedGroupKFold de scikit-learn [18]), y la parada temprana usa personas distintas de las del pliegue evaluado. Se reportan la exactitud balanceada, la tasa de falsos negativos (FNR), que se considera prioritaria por seguridad, y la de falsos positivos (FPR). La semilla es 42 en todo el trabajo."),

  h1("Resultados"),
  h2("Etapa A"),
  body("La Tabla II muestra los resultados en test. En ojos, ambas redes son prácticamente perfectas, por lo que MobileNetV2 (25 MB, ≈10 ms por imagen en CPU) basta. En boca, ResNet50V2 es mejor (5 errores de 217 frente a 16), a cambio de 236 MB y ≈30 ms. Con más paciencia en el ajuste fino, elegida en validación, MobileNetV2 pasó del 80,7 % al 92,6 %."),
  ...table("Etapa A en test (%)", [960, 1440, 1040, 800, 800], [
    ["Tarea", "Modelo", "Exactitud", "FNR", "FPR"],
    ["Ojos", "MobileNetV2", "99,54", "0,00", "0,92"],
    ["Ojos", "ResNet50V2", "100,00", "0,00", "0,00"],
    ["Boca", "MobileNetV2", "92,63", "6,48", "8,26"],
    ["Boca", "ResNet50V2", "97,70", "1,85", "2,75"],
    ["4 clases", "MobileNetV2", "96,32", "–", "–"],
    ["4 clases", "ResNet50V2", "97,24", "–", "–"],
  ], 2),
  h2("Modelos temporales: microsueño frente a bostezo"),
  ...figure("ablation.png", "Ablación de rasgos con BiLSTM y comparación con el baseline (NITYMED)."),
  body("La Fig. 2 resume la ablación en validación cruzada (16 videos de microsueño y 91 de bostezo). La boca es el rasgo decisivo: solo con los ojos se obtiene 67,1 %, y al añadir la boca, 94,1 %. La pose empeora el resultado y PERCLOS aporta en los tres grupos de rasgos. El mejor modelo (ojos, boca y PERCLOS) alcanza 95,2 % de exactitud balanceada, FNR de 6,2 % y AUC de 0,982, frente a 60,2 % del baseline. Con todos los rasgos, las cuatro arquitecturas quedan entre 87,9 % y 92,1 %, una diferencia menor que el efecto de un solo video, por lo que no se interpreta como un ranking. En test (19 videos, 3 de microsueño), el mejor modelo clasifica bien los 19."),
  h2("Modelo de tres clases"),
  ...table("Modelo de tres clases, decisión por video (%)", [1000, 640, 640, 940, 820, 1000], [
    ["Evaluación", "Videos", "Bal.", "Despierto", "Bostezo", "Microsueño"],
    ["Val. cruzada", "375", "78,8", "73,7", "87,8", "75,0"],
    ["Test", "58", "86,4", "73,1", "86,2", "100,0"],
  ]),
  ...figure("confusion.png", "Matriz de confusión del modelo de tres clases en validación cruzada (videos).", 0.72),
  body("La Tabla III y la Fig. 3 muestran el modelo sin la regla de evidencia. Su error más relevante es clasificar como microsueño a conductores despiertos (28 de 179 videos). El análisis por tipo de video revela que el modelo reconoce casi siempre a quien conduce hablando (85 de 87), pero solo a 20 de 52 conductores en silencio y sin gafas: la boca quieta de un conductor callado se parece a la de un microsueño."),
  h2("Sistema completo"),
  ...table("Sistema completo en test: tiempo en cada nivel (%)", [2520, 780, 980, 760], [
    ["Videos de test", "Normal", "Precaución", "Peligro"],
    ["Despierto en silencio (YawDD)", "95", "0", "5"],
    ["Despierto hablando (YawDD)", "100", "0", "0"],
    ["Bostezo (NITYMED)", "39", "59", "2"],
    ["Bostezo (YawDD)", "52", "48", "1"],
    ["Microsueño (NITYMED)", "13", "0", "87"],
  ]),
  body("La regla de evidencia se diseñó tras observar dos fallos con videos externos: un conductor despierto marcado como Peligro por el modelo binario, que nunca vio conductores despiertos, y un conductor que sonríe marcado como Precaución. Al sonreír se entrecierran los ojos (EAR < 0,21 en el 9,4 % de los fotogramas) mientras el modelo, indeciso, se inclina por bostezo; sin embargo, la boca no se abre (MAR máximo de 0,02). Exigir la evidencia de cada nivel resuelve ambos casos. En validación cruzada, elevó el tiempo en Normal de los conductores en silencio del 83 % al 89 % sin cambiar el 69 % de tiempo en Peligro de los microsueños; usar EAR < 0,18 como ojo cerrado redujo además las falsas alarmas de 11 % a 7 % a cambio de 2 puntos de detección. Una variante que alertaba solo por cierres largos se descartó porque hablar y reír también entrecierran los ojos."),
  body("La Tabla IV resume el sistema en test, y la Fig. 4 muestra un video de microsueño, en Peligro el 97,6 % del tiempo. Ocho videos externos de conductores despiertos, incluido el de la sonrisa, permanecen en Normal el 100 % del tiempo, incluso si su EAR se reduce artificialmente en 0,03 para simular las diferencias entre implementaciones de MediaPipe."),
  ...figure("timeline.png", "Video de microsueño de test: EAR con el umbral de ojo cerrado, probabilidades medias de cada clase y nivel de alerta resultante."),
  h2("Transferencia de imagen a video"),
  body("Los clasificadores de la Etapa A se aplicaron a 4.883 fotogramas de NITYMED con recortes de ojos y boca. La señal de ojos obtiene un AUC de 0,595 y la de boca entre 0,482 y 0,571; el clasificador de ojos se sesga hacia ", i("cerrado"), " (FPR de 73,8 %). Los modelos de imagen, casi perfectos en su dominio, no transfieren a la cabina nocturna, lo que motiva el uso de rasgos geométricos en la Etapa B."),
  h2("Prototipo"),
  body("El modelo final y su preprocesado se reimplementaron en JavaScript para una página web que reproduce los videos de test, genera señales sintéticas o analiza la cámara con MediaPipe en el propio navegador. Las probabilidades coinciden con las de Keras con una diferencia máxima de 8×10", t("−6", { superScript: true }), " en las 2.895 ventanas de test, y los niveles de alerta coinciden en todas las ventanas con la implementación de referencia en Python."),

  h1("Discusión"),
  body("Los resultados muestran que los rasgos geométricos de la cara permiten separar estados con alta exactitud dentro de cada conjunto, pero también tres matices. Primero, en NITYMED la tarea aprendida es microsueño frente a bostezo, no alerta frente a somnolencia, y la boca explica casi toda la ganancia sobre el baseline. Segundo, en el modelo de tres clases todos los conductores despiertos son diurnos y todos los microsueños nocturnos. Un clasificador que solo ve ventanas de bostezo, presentes en ambos conjuntos, distingue el conjunto de origen con un AUC de 0,91 por video, sobre todo por el mayor ruido del EAR de noche (0,028 frente a 0,021). Parte de la separación entre despierto y microsueño puede, por tanto, deberse a las condiciones de grabación. Tercero, la regla de evidencia compensa errores conocidos del modelo y hace que las alarmas sean interpretables, pero no se aprende de los datos."),

  h1("Limitaciones"),
  body("Las etiquetas son por video, sin anotación por intervalos, y cada ventana hereda la de su video. Hay pocos microsueños (19 videos, 3 en test), por lo que un video modifica notablemente las métricas. NITYMED y el Drowsiness Dataset no identifican a las personas, de modo que puede haber la misma persona en varias particiones. Las gafas de sol impiden medir la apertura de los ojos. Los resultados se obtuvieron con una sola semilla, y la regla de evidencia se validó con solo ocho videos externos de conductores despiertos."),

  h1("Conclusiones y trabajo futuro"),
  body("Se presentó un sistema de detección de somnolencia en dos etapas cuyo componente temporal distingue despierto, bostezo y microsueño a partir de rasgos faciales y se ejecuta en el navegador. La combinación de un modelo BiLSTM con una regla de evidencia mantiene en Normal a los conductores despiertos y señala los microsueños como Peligro en la mayor parte del tiempo. Como trabajo futuro se propone grabar conductores despiertos de noche para eliminar la confusión entre estado y condiciones de grabación, anotar intervalos de eventos, incorporar UTA-RLDD [9] y evaluar con varias semillas."),

  h1("Referencias", false),
];

// References in 8 pt (size is in half-points) with a hanging "[n]" label.
function refParagraph(parts, n) {
  const sized = parts.map((p) => (typeof p === "string" ? t(p, { size: 16 }) : p));
  return new Paragraph({
    tabStops: [{ type: TabStopType.LEFT, position: 400 }],
    indent: { left: 400, hanging: 400 },
    alignment: AlignmentType.JUSTIFIED,
    spacing: { after: 20 },
    children: [t(`[${n}]`, { size: 16 }), new TextRun({ children: [new Tab()], size: 16 }), ...sized],
  });
}
const finalContent = content.concat(REFERENCES.map((parts, k) => refParagraph(parts, k + 1)));

// ---------- document ----------
const doc = new Document({
  creator: "Medrano Garay, Chavez Huamani, Quincho Cordova",
  title: "Detección de somnolencia en conductores mediante análisis temporal de rasgos faciales y aprendizaje profundo",
  styles: {
    default: { document: { run: { font: FONT, size: 20 } } },
  },
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{
        level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 360, hanging: 200 } } },
      }],
    }],
  },
  sections: [
    {
      properties: {
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1080, bottom: 1440, left: 900, right: 900 },
        },
      },
      children: titleBlock,
    },
    {
      properties: {
        type: SectionType.CONTINUOUS,
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1080, bottom: 1440, left: 900, right: 900 },
        },
        column: { count: 2, space: 360, equalWidth: true },
      },
      children: finalContent,
    },
    {
      // A continuous break after the references makes Word balance the last page's columns.
      properties: {
        type: SectionType.CONTINUOUS,
        page: {
          size: { width: 12240, height: 15840 },
          margin: { top: 1080, bottom: 1440, left: 900, right: 900 },
        },
      },
      children: [new Paragraph({ children: [] })],
    },
  ],
});

Packer.toBuffer(doc).then((buffer) => {
  const out = path.join(DIR, "articulo_ieee.docx");
  fs.writeFileSync(out, buffer);
  console.log(`Wrote ${out} (${(buffer.length / 1024).toFixed(0)} KB)`);
});
