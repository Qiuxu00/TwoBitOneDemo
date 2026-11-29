"""Build an editable Table-V-aligned runtime ablation figure in the paper style.

This command rebuilds runtime.drawio only. Export with scripts/build_figures.py.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
BLACK, RED, BLUE = "#000000", "#F81717", "#0020FF"


class Figure:
    def __init__(self):
        self.doc = ET.Element("mxfile", host="app.diagrams.net", version="24.7.17")
        page = ET.SubElement(self.doc, "diagram", id="runtime", name="Runtime ablation")
        model = ET.SubElement(page, "mxGraphModel", page="1", pageWidth="1200", pageHeight="490", background="#FFFFFF")
        self.root = ET.SubElement(model, "root")
        ET.SubElement(self.root, "mxCell", id="0")
        ET.SubElement(self.root, "mxCell", id="1", parent="0")
        self.index = 1
        self.box(0, 0, 1200, 490, "#FFFFFF")

    def box(self, x, y, width, height, fill="none", stroke="none", value="", size=20, bold=False, align="center"):
        self.index += 1
        cell = ET.SubElement(self.root, "mxCell", id=str(self.index), parent="1", vertex="1", value=value,
            style=f"rounded=0;html=0;whiteSpace=wrap;fillColor={fill};strokeColor={stroke};strokeWidth=1;fontFamily=Times New Roman;fontColor=#000000;fontSize={size};fontStyle={int(bold)};align={align};verticalAlign=middle;spacing=0;")
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(width), height=str(height), **{"as": "geometry"})

    def text(self, value, x, y, width, height=28, size=20, bold=False, align="center"):
        self.box(x, y, width, height, value=value, size=size, bold=bold, align=align)

    def line(self, x1, y1, x2, y2, color=BLACK, width=1, dashed=False):
        self.index += 1
        cell = ET.SubElement(self.root, "mxCell", id=str(self.index), parent="1", edge="1",
            style=f"endArrow=none;startArrow=none;strokeColor={color};strokeWidth={width};dashed={int(dashed)};dashPattern=3 3;")
        geom = ET.SubElement(cell, "mxGeometry", relative="1", **{"as": "geometry"})
        ET.SubElement(geom, "mxPoint", x=str(x1), y=str(y1), **{"as": "sourcePoint"})
        ET.SubElement(geom, "mxPoint", x=str(x2), y=str(y2), **{"as": "targetPoint"})

    def mark(self, present, x, y):
        if present:
            self.line(x-7, y, x-2, y+6, width=1.7)
            self.line(x-2, y+6, x+9, y-8, width=1.7)
        else:
            self.line(x-6, y-6, x+6, y+6, width=1.6)
            self.line(x+6, y-6, x-6, y+6, width=1.6)


def build():
    figure = Figure()
    figure.text("(a) Optimization components", 20, 10, 370, bold=True, align="left")
    figure.text("(b) Latency (ms)", 430, 10, 345, bold=True, align="left")
    figure.text("(c) Peak allocated VRAM (GB)", 850, 10, 330, bold=True, align="left")
    columns = [20, 95, 195, 285, 390]
    labels = ["Weight", "Runtime\noptim.", "CUDA\noptim.", "LoRA\nmerged"]
    for left, right, label in zip(columns, columns[1:], labels):
        figure.text(label, left, 51, right-left, 45, size=19)
    figure.box(20, 340, 1160, 48, fill="#E6E6E6")
    for x in columns:
        figure.line(x, 50, x, 388)
    for y in (50, 100, 148, 388):
        figure.line(20, y, 390, y)
    for y in (196, 244, 292, 340):
        figure.line(95, y, 390, y)
    figure.text("BF16", 20, 110, 75, 28)
    figure.text("W2A4", 20, 254, 75, 28, bold=True)
    rows = [(0, 0, 0, 201.57, 15.832), (0, 0, 0, 738.25, 15.612),
            (0, 0, 1, 708.32, 15.465), (1, 0, 1, 418.38, 4.903),
            (1, 1, 0, 246.61, 5.151), (1, 1, 1, 225.37, 4.993)]
    panels = [(430, 320, 800, (0, 200, 400, 600, 800)),
              (850, 280, 18, (0, 4, 8, 12, 16))]
    for x, width, maximum, ticks in panels:
        for value in ticks:
            px = x + width * value / maximum
            figure.line(px, 100, px, 388, color="#A6A6A6", dashed=True, width=0.7)
            figure.line(px, 388, px, 394)
            figure.text(str(value), px-24, 398, 48, 26, size=18)
        figure.line(x, 100, x, 388)
        figure.line(x, 388, x+width, 388)
    for index, (runtime, cuda, merged, latency, memory) in enumerate(rows):
        center = 124 + 48*index
        for x, value in zip((145, 240, 337.5), (runtime, cuda, merged)):
            figure.mark(value, x, center)
        color = BLUE if index == 0 else RED
        lw = 320*latency/800
        mw = 280*memory/18
        figure.box(430, center-10, lw, 20, fill=color, stroke=BLACK)
        figure.box(850, center-10, mw, 20, fill=color, stroke=BLACK)
        label_fill = "#E6E6E6" if index == 5 else "#FFFFFF"
        figure.box(437+lw, center-14, 78, 28, fill=label_fill, value=f"{latency:.2f}", size=19, bold=index==5, align="left")
        figure.box(857+mw, center-14, 75, 28, fill=label_fill, value=f"{memory:.3f}", size=19, bold=index==3, align="left")
    figure.text("RTX 3090; one eight-action prediction. Shaded row: merged W2A4 with runtime and CUDA optimizations.", 20, 438, 1160, 24, size=18, align="left")
    figure.text("Unmerged paths use a separate BF16 LoRA branch with synthetic nonzero weights.", 20, 463, 1160, 24, size=18, align="left")
    path = ROOT / "docs/assets/source/runtime.drawio"
    ET.indent(figure.doc)
    ET.ElementTree(figure.doc).write(path, encoding="utf-8", xml_declaration=True)
    print(path)


if __name__ == "__main__":
    build()
