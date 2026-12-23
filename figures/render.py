"""Regenerate the README vector art from architecture.tex with pdfLaTeX and PyMuPDF."""

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.sax.saxutils import escape

import pymupdf

HERE = Path(__file__).resolve().parent
PAGES = {
    "architecture": [
        "Action-value network and nonterminal targets",
        "Two width-128 layers and a linear output yield six action values. In CQL the online network selects an action. In FQE the frozen policy selects it. A separate target network scores each choice. A terminal transition uses the reward alone.",
    ]
}


def vector(page, title, description):
    """Keep math glyphs as paths so browser font availability cannot change the layout."""
    svg = page.get_svg_image(text_as_path=True)
    width = 1200
    height = round(page.rect.height * width / page.rect.width, 2)
    header, content = svg.split(">", 1)
    header = re.sub(
        r' width="[^"]+" height="[^"]+"', f' width="{width}" height="{height}"', header
    )
    return (
        f'{header} role="img" aria-labelledby="title desc">\n'
        f'<title id="title">{escape(title)}</title>\n'
        f'<desc id="desc">{escape(description)}</desc>\n'
        '<rect width="100%" height="100%" fill="white"/>\n' + content.lstrip()
    )


def main():
    with TemporaryDirectory() as output:
        subprocess.run(
            [
                "pdflatex",
                "-no-shell-escape",
                "-halt-on-error",
                "-interaction=nonstopmode",
                f"-output-directory={output}",
                "architecture.tex",
            ],
            cwd=HERE,
            check=True,
        )
        with pymupdf.open(Path(output) / "architecture.pdf") as pdf:
            if len(pdf) != len(PAGES):
                raise ValueError("expected one page per diagram")
            for page, (name, labels) in zip(pdf, PAGES.items()):
                (HERE / f"{name}.svg").write_text(
                    vector(page, *labels), encoding="utf-8"
                )


if __name__ == "__main__":
    main()
