# Artículo en formato IEEE

Artículo del proyecto en español, en dos versiones con el mismo contenido:

| Archivo | Contenido |
|---|---|
| `articulo_ieee.docx` | **Versión Word**: formato IEEE de conferencia (Carta, dos columnas, Times New Roman 10 pt), 5 páginas, ecuaciones editables |
| `main.tex` | Versión LaTeX con la plantilla oficial IEEEtran (no necesita BibTeX) |
| `figures/` | Figuras en PDF (LaTeX) y PNG a 300 ppp (Word), generadas con `python paper/make_figures.py` |
| `build_docx.js` | Regenera el Word: `npm install docx@9` y después `node paper/build_docx.js` |
| `make_figures.py` | Regenera las figuras a partir de `results/` y `web/data.js` |

Si se edita el texto, hay que cambiarlo en `build_docx.js` y en `main.tex` para que ambas versiones coincidan.

## Compilar en Overleaf

1. En [overleaf.com](https://www.overleaf.com), elige **New Project → Upload Project** y sube
   `articulo_ieee_overleaf.zip` (o esta carpeta comprimida).
2. Si no compila a la primera, abre **Menu** y comprueba que el compilador sea **pdfLaTeX**.
3. Pulsa **Recompile** y descarga el PDF.

## Pendiente de completar por el equipo

- Las referencias [2] (Rahmawati *et al.*, 2025) y [3] (Bouyer *et al.*, 2026) vienen del README
  original del proyecto y no tienen título, revista ni páginas completos. Hay que completarlas antes de
  entregar.
- Revisad las afiliaciones (ciudad, facultad) si el curso pide un formato concreto.

Todas las cifras del artículo salen de los resultados del repositorio: `docs/stage1_results.md`,
`docs/stage4_results.md`, `docs/threeclass_awake.md` y `docs/experiment6_cross_dataset.md`.
