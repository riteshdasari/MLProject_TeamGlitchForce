"""Joins the final-report parts, numbers the figures, resolves [[figure-id]] references and writes the list of figures.
Run from the project folder: python reports/final_src/build_final.py  ->  reports/final_report.html"""
import re
from pathlib import Path

SRC = Path(__file__).parent
PARTS = ["p1_front_data.html", "p2_models.html", "p3_nsc.html", "p4_analysis.html", "p4b_app.html", "p5_end.html"]
body = "\n".join((SRC / p).read_text(encoding="utf-8") for p in PARTS)

ids = re.findall(r'<figure id="([^"]+)"', body)
assert len(ids) == len(set(ids)), "duplicate figure id"
num = {fid: i + 1 for i, fid in enumerate(ids)}
captions = {}


def number(m):
    fid, inner = m.group(1), m.group(2)
    cap = re.search(r"<figcaption>(.*?)</figcaption>", inner, re.S).group(1)
    captions[fid] = re.sub(r"<[^>]+>", "", cap).strip()
    inner = inner.replace("<figcaption>", f'<figcaption><b class="fnum">Figure {num[fid]}.</b> ', 1)
    return f'<figure id="{fid}">{inner}</figure>'


body = re.sub(r'<figure id="([^"]+)">(.*?)</figure>', number, body, flags=re.S)
refs = set(re.findall(r"\[\[([^\]]+)\]\]", body))
missing = refs - set(num)
assert not missing, f"unknown figure references: {missing}"
body = re.sub(r"\[\[([^\]]+)\]\]", lambda m: f"Figure {num[m.group(1)]}", body)


def short(c):
    first = re.split(r"(?<=[.!?])\s", c, maxsplit=1)[0]
    return first if len(first) < 150 else first[:147] + "…"


lof = '<ol class="lof">' + "".join(f"<li><b>Figure {num[f]}.</b> {short(captions[f])}</li>" for f in ids) + "</ol>"
body = body.replace("<!--LOF-->", lof)

html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">\n<title>How Many Should We Stock? – Detailed Report</title>\n'
        '<link rel="stylesheet" href="final_src/final.css">\n</head><body>\n' + body + "\n</body></html>\n")
(SRC.parent / "final_report.html").write_text(html, encoding="utf-8")
print(f"{len(ids)} figures, {len(refs)} distinct references -> reports/final_report.html")
