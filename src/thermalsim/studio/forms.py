"""Property editors for Studio. One feature schema drives creation and editing."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets as W
from thermalsim import features as ft


def combo(items, value=""):
    box = W.QComboBox()
    box.addItems(list(items))
    box.setCurrentText(str(value))
    return box


def read(widget):
    if isinstance(widget, W.QComboBox):
        return widget.currentText()
    return widget.text().strip()


class Editor(W.QDialog):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(415)
        self.form = W.QFormLayout(self)
        self.form.setSpacing(9)
        self.inputs = {}

    def field(self, key, label, value, options=None, profile=False):
        widget = combo(options, value) if options is not None else W.QLineEdit(str(value))
        self.inputs[key] = widget
        if profile:
            from thermalsim.sketcher import edit_profile
            row = W.QHBoxLayout()
            row.addWidget(widget)
            button = W.QPushButton("Sketch…")
            button.setAutoDefault(False)

            def edit():
                text = edit_profile(self, widget.text(), label)
                if text:
                    widget.setText(text)

            button.clicked.connect(edit)
            row.addWidget(button)
            self.form.addRow(label, row)
        else:
            self.form.addRow(label, widget)
        return widget

    def finish(self, hint=""):
        if hint:
            text = W.QLabel(hint)
            text.setWordWrap(True)
            text.setObjectName("hint")
            self.form.addRow(text)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        self.form.addRow(buttons)

    def values(self):
        return {k: read(w) for k, w in self.inputs.items()}


def edit_feature(parent, kind, names, materials, item=None, index=None):
    base = kind in ft.PARTS
    dialog = Editor(parent, f"{'Edit' if item else 'Add'} {kind.lower()}    ·    mm")
    current = {}
    if item:
        current = item["base"] if base else item["operations"][index] if index is not None else {}
    if base:
        number = 1
        while f"{kind} {number}" in names:
            number += 1
        dialog.field("name", "Part name", item["name"] if item else f"{kind} {number}")
        dialog.field("material", "Material", item["material"] if item else "aluminum_6061", sorted(materials))
        dialog.field("power", "Power (W)", item["power"] if item else 0)
        dialog.field("contact", "Contact R (m² K/W)", item["contact"] if item else 0)
        dialog.field("cell", "Local cell (mm, 0 = auto)", item["cell"] if item else 0)
    for key, field in (ft.PARTS | ft.OPERATIONS)[kind].items():
        choices = field.choices or None
        if choices == ("@parts",):
            choices = [n for n in names if not item or n != item["name"]]
            if not choices:
                raise ValueError("Create a separate reference part first.")
        dialog.field(key, field.label, current.get(key, field.default), choices,
                     key in ("points", "top") and kind != "Sweep")
    hints = {
        "Mate": "Centre on a bounding face of the reference part. U and V shift along the remaining axes in XYZ order.",
        "Copy": "The linked copy follows changes to its source geometry. X, Y and Z give the translation.",
        "Rotate": "Angles in degrees. X, Y and Z locate the axis of rotation in world coordinates.",
        "Hole": "Cylinder starts at X, Y, Z and cuts along the positive axis. Use a depth that spans the part for a through hole.",
        "Sweep": "Enter path points in mm, for example 0,0,0 0,0,10 20,0,10.",
        "Revolve": "The horizontal axis is radius. The vertical axis is Z. Revolve about Z.",
        "Extrude": "Enter a closed sketch without repeating the first point. Positive normals are +Z for XY, −Y for XZ and +X for YZ.",
        "Fin sink": "Plate fins run along Y. Height is measured above the base.",
    }
    if kind in ft.BOOLEAN:
        hint = "The selected part keeps its material. This operation consumes the reference part as a tool."
    else:
        hint = hints.get(kind, "All positions use assembly coordinates in mm. Power applies to the entire finished part.")
    dialog.finish(hint)
    while dialog.exec():
        values = dialog.values()
        try:
            if base:
                part = dict(name=values.pop("name"), material=values.pop("material"),
                            operations=item["operations"] if item else [])
                for key in ("power", "contact", "cell"):
                    part[key] = float(values.pop(key))
                part["base"] = ft.feature(kind, **{**{k: v for k, v in current.items() if k != "kind"}, **values})
                return part
            return ft.feature(kind, **values)
        except ValueError as error:
            W.QMessageBox.warning(dialog, "Check dimensions", str(error))
    return None


def package_dialog(parent):
    from thermalsim import catalog, jedec
    dialog = Editor(parent, "Package on test board")
    kind = dialog.field("kind", "Package", "QFN", list(catalog.CATALOG))
    preset = dialog.field("preset", "Body", "", [])
    label = W.QLabel()
    dialog.form.addRow(label)

    def refresh():
        entry = catalog.CATALOG[kind.currentText()]
        label.setText(entry.title)
        preset.clear()
        preset.addItems(list(entry.presets) or ["Standard"])

    kind.currentTextChanged.connect(refresh)
    refresh()
    dialog.field("cell", "In-plane cell (mm)", 1)
    dialog.field("power", "Total die power (W)", "")
    dialog.finish("Leave power blank for the catalogue value. The package is mounted on the four-layer test board.")
    if dialog.exec():
        values = dialog.values()
        package = catalog.make(values["kind"], None if values["preset"] == "Standard" else values["preset"])
        if values["power"]:
            factor = float(values["power"]) / package.power
            if factor <= 0:
                raise ValueError("Power must be positive.")
            for obj in package.solids:
                obj.power *= factor
        return jedec.board_model(package, cell=float(values["cell"]))
    return None


def edit_cooling(parent, project, mount, apply):
    from dataclasses import replace
    from thermalsim.cooling import mounting_face

    host, direction = mounting_face(project, mount.target)
    side = "underside" if direction < 0 else "top"
    dialog = Editor(parent, f"Cooling   /   {host.name}   ·   {side}   ·   mm")
    options = ["Heat sink and pad", "Heat sink only", "Pad only"]
    index = 2 if not mount.sink else 0 if mount.pad else 1
    kind = dialog.field("kind", "Hardware", options[index], options)
    materials = sorted(project.materials)
    dialog.field("pad", "Pad thickness", mount.pad or 0.25)
    dialog.field("pad_material", "Pad material", mount.pad_material, materials)
    dialog.field("contact", "Contact R (m² K/W)", mount.contact)
    dialog.field("material", "Sink material", mount.material, materials)
    fields = {k: v for k, v in ft.PARTS["Fin sink"].items() if k not in ft.XYZ}
    for key, field in fields.items():
        dialog.field(key, "Fin height" if key == "height" else field.label, getattr(mount, key))

    def refresh():
        for key in ("pad", "pad_material"):
            dialog.form.setRowVisible(dialog.inputs[key], kind.currentIndex() != 1)
        for key in ("material", *fields):
            dialog.form.setRowVisible(dialog.inputs[key], kind.currentIndex() != 2)
        dialog.adjustSize()

    dialog.finish("Centred on the selected face. A pad fits the shared footprint. "
                  "Contact R applies at each pad interface or at the bare sink base. Fins run along Y.")
    kind.currentIndexChanged.connect(refresh)
    refresh()
    while dialog.exec():
        try:
            values = dialog.values()
            pad = float(values["pad"]) if kind.currentIndex() != 1 else 0
            if kind.currentIndex() != 1 and pad <= 0:
                raise ValueError("Enter a positive pad thickness.")
            sink = kind.currentIndex() != 2
            dimensions = {}
            if sink:
                spec = ft.feature("Fin sink", **{k: values[k] for k in fields})
                dimensions = {k: spec[k] for k in fields}
            apply(replace(mount, pad=pad, sink=sink, pad_material=values["pad_material"],
                          contact=float(values["contact"]), material=values["material"], **dimensions))
            return
        except ValueError as error:
            W.QMessageBox.warning(dialog, "Check cooling hardware", str(error))


def edit_model_object(parent, project, obj):
    import copy
    import math
    dialog = Editor(parent, f"Properties   /   {obj.name}")
    dialog.field("material", "Material", obj.material, sorted(project.materials))
    dialog.field("power", "Power (W)", obj.power)
    dialog.field("contact", "Contact R (m² K/W)", obj.contact_resistance)
    from thermalsim.objects import Component
    if isinstance(obj, Component):
        dialog.field("height", "Body height (mm)", obj.size[2] * 1000)
    dialog.finish()
    if dialog.exec():
        values = dialog.values()
        new = copy.copy(obj)
        new.material = values["material"]
        new.power = float(values["power"])
        new.contact_resistance = float(values["contact"])
        if "height" in values:
            height = float(values["height"]) / 1000
            below = any(o.name == obj.board and obj.origin[2] < o.origin[2] for o in project.objects)
            if below:
                new.origin = (*obj.origin[:2], obj.origin[2] + obj.size[2] - height)
            new.size = (*obj.size[:2], height)
        if not all(math.isfinite(x) for x in (new.power, new.contact_resistance, *new.size)):
            raise ValueError("Enter finite values.")
        new.validate()
        project._require_inside(new)
        return new
    return None
