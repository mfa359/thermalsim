"""Orthographic drawing sheets with OpenCascade hidden-line removal."""
from xml.etree import ElementTree as ET

from thermalsim import cad, features


def save_sheet(shape, path):
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    root = ET.Element("svg", xmlns=ns, width="297mm", height="210mm", viewBox="0 0 1188 840")
    ET.SubElement(root, "rect", x="15", y="15", width="1158", height="810", fill="white", stroke="#24334b")

    def label(x, y, text, size="16"):
        ET.SubElement(root, "text", x=str(x), y=str(y), fill="#24334b",
                      **{"font-size": size, "font-family": "Arial, sans-serif"}).text = text

    lo, hi = features.bounds(cad.Shape(shape))
    dx, dy, dz = hi - lo
    label(40, 54, "THERMALSIM     /     ASSEMBLY", "21")
    label(700, 54, f"Overall   {dx:.3f} × {dy:.3f} × {dz:.3f} mm")
    views = [("TOP", (0, 0, 1)), ("ISOMETRIC", (1, -1, 1)),
             ("FRONT", (0, -1, 0)), ("RIGHT", (1, 0, 0))]
    for i, (name, direction) in enumerate(views):
        x, y = 40 + (i % 2) * 566, 80 + (i // 2) * 345
        ET.SubElement(root, "rect", x=str(x), y=str(y), width="542", height="326", fill="none", stroke="#dce1e9")
        label(x + 18, y + 28, name, "13")
        svg = cad._cq().exporters.getSVG(shape, dict(projectionDir=direction, showAxes=False, showHidden=i != 1,
                                                    width=520, height=285, marginLeft=50, marginTop=32))
        view = ET.fromstring(svg)
        view.set("x", str(x + 10))
        view.set("y", str(y + 30))
        for node in view.iter():
            node.tag = node.tag.rsplit("}", 1)[-1]
        root.append(view)
    label(40, 799, "Reference drawing    /    Views independently fitted    /    Do not scale")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
