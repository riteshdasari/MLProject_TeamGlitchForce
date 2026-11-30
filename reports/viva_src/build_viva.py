"""Builds the viva report: numbers the figures and writes reports/viva_report.html.
Run from the project folder: python reports/viva_src/build_viva.py"""
import re
from pathlib import Path

SRC = Path(__file__).parent
body = (SRC / "viva.html").read_text(encoding="utf-8")
ids = re.findall(r'<figure id="([^"]+)"', body)
assert len(ids) == len(set(ids)), "duplicate figure id"
num = {fid: i + 1 for i, fid in enumerate(ids)}
for p in re.findall(r'<img src="([^"]+)"', body):
    assert (SRC.parent / p).exists(), f"missing image {p}"


def number(m):
    fid, inner = m.group(1), m.group(2)
    inner = inner.replace("<figcaption>", f'<figcaption><b class="fnum">Figure {num[fid]}.</b> ', 1)
    return f'<figure id="{fid}">{inner}</figure>'


body = re.sub(r'<figure id="([^"]+)">(.*?)</figure>', number, body, flags=re.S)
html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n<title>How Many Should We Stock? – Viva Report</title>\n'
        '<link rel="stylesheet" href="viva_src/viva.css">\n</head><body>\n' + body + "\n</body></html>\n")
(SRC.parent / "viva_report.html").write_text(html, encoding="utf-8")
print(f"{len(ids)} figures -> reports/viva_report.html")
