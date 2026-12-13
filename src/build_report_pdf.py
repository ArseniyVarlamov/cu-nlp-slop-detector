"""
Compile REPORT.md into a clean academic REPORT.pdf using pandoc + Google Chrome headless.

Styling strictly follows plain academic formatting:
  - Left-aligned black text on white paper (A4, 16mm margins)
  - Plain headings, no color banners or decorative boxes
  - Clean 1px tables with subtle #F2F2F2 header shading
  - Embedded local figures with crisp sizing so main report stays <= 10 pages + appendices
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

CSS = """
@page {
  size: A4;
  margin: 12.5mm 14mm 13mm 14mm;
  @bottom-right { content: counter(page); font-size: 8.5pt; color: #555; }
}
body {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 9.4pt;
  line-height: 1.38;
  color: #111111;
  max-width: 100%;
  margin: 0;
}
h1 { font-size: 14.5pt; margin: 0 0 6.5pt 0; font-weight: 700; border-bottom: 1px solid #333; padding-bottom: 3.5pt; }
h2 { font-size: 11.3pt; margin: 10pt 0 4pt 0; font-weight: 700; page-break-after: avoid; }
h3 { font-size: 9.8pt; margin: 7pt 0 3pt 0; font-weight: 700; page-break-after: avoid; }
p { margin: 0 0 4.8pt 0; }
ul, ol { margin: 2pt 0 5pt 16pt; padding: 0; }
li { margin-bottom: 2.2pt; }
table {
  width: 100%;
  border-collapse: collapse;
  margin: 4.5pt 0 6.5pt 0;
  font-size: 8.1pt;
  page-break-inside: avoid;
}
th, td {
  border: 0.75px solid #cccccc;
  padding: 2.6pt 4.4pt;
  text-align: left;
  vertical-align: top;
}
th { background-color: #f2f2f2; font-weight: 700; }
figure, p:has(> img) {
  margin: 4.5pt 0 6pt 0;
  text-align: center;
  page-break-inside: avoid;
}
img {
  max-width: 86%;
  max-height: 165pt;
  height: auto;
  border: 0.5px solid #e0e0e0;
}
figcaption { font-size: 8pt; color: #444444; margin-top: 2pt; }
pre, code {
  font-family: "SF Mono", Menlo, Monaco, Consolas, monospace;
  font-size: 8pt;
}
pre {
  background: #f7f7f7;
  border: 0.75px solid #dddddd;
  padding: 4.5pt 6.5pt;
  white-space: pre-wrap;
  word-break: break-word;
  margin: 4pt 0 6.5pt 0;
}
.page-break { page-break-before: always; break-before: page; }
"""


def main() -> None:
    md_path = ROOT / "REPORT.md"
    html_path = ROOT / "artifacts/report_build.html"
    css_path = ROOT / "artifacts/report_build.css"
    pdf_path = ROOT / "REPORT.pdf"

    css_path.write_text(CSS, encoding="utf-8")
    subprocess.run(
        [
            "pandoc", str(md_path),
            "--standalone",
            "--from=markdown+pipe_tables+raw_html-smart",
            "--to=html5",
            f"--css={css_path}",
            "--metadata", "pagetitle=Детектор сгенерированного текста в вебе",
            "-o", str(html_path),
        ],
        check=True,
    )
    # Rewrite relative image paths to absolute file:// URIs so Chrome loads every local PNG cleanly
    html_txt = html_path.read_text(encoding="utf-8")
    html_txt = html_txt.replace('src="artifacts/', f'src="file://{ROOT}/artifacts/')
    html_path.write_text(html_txt, encoding="utf-8")

    subprocess.run(
        [
            str(CHROME),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            f"file://{html_path}",
        ],
        check=True,
    )
    print(f"Built {pdf_path} ({pdf_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
