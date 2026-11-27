"""Bundle the web page into one self-contained HTML file.

    python scripts/build_web_single.py                    # web/deteccion_somnolencia.html
    python scripts/build_web_single.py --out site/x.html

The CSS, the data and the scripts are inlined, so the file opens with a double
click and can be sent by e-mail or chat. Only the camera / own-video mode needs
internet (MediaPipe is downloaded from a CDN). Standard library only, so it also
runs in the GitHub Pages workflow.
"""

import argparse
import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SCRIPTS = ("data.js", "model.js", "simulate.js", "app.js")


def inline_script(code):
    # A literal "</script" inside inline JS would end the tag early.
    return "<script>\n" + code.replace("</script", "<\\/script") + "\n</script>"


def build(web_dir=WEB):
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    css = (web_dir / "style.css").read_text(encoding="utf-8")
    html = html.replace('<link rel="stylesheet" href="style.css">', f"<style>\n{css}\n</style>")
    for name in SCRIPTS:
        tag = f'<script src="{name}"></script>'
        if tag not in html:
            raise SystemExit(f"{tag} not found in index.html")
        code = (web_dir / name).read_text(encoding="utf-8")
        if name == "data.js":
            code = "window.SINGLE_FILE = true;\n" + code
        html = html.replace(tag, inline_script(code))
    if re.search(r'<(script|link)[^>]+(src|href)="(?!https?:|data:|#)[^"]+\.(js|css)"', html):
        raise SystemExit("A local script or stylesheet was left unresolved")
    return html


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(WEB / "deteccion_somnolencia.html"))
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
