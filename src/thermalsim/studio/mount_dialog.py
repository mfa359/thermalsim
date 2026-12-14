"""Edit cooling hardware in its mounting plane. All displayed lengths are mm."""

from dataclasses import replace
import math

from PySide6 import QtWidgets as W
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen

from thermalsim import cooling, features
from thermalsim.studio.forms import combo


class ContactView(W.QWidget):
    """To-scale U/V view. Keep the camera fixed during a drag, then fit both outlines."""

    moved = Signal(float, float)

    def __init__(self):
        super().__init__()
        self.setMinimumSize(360, 255)
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag to move the attachment in 0.1 mm steps. Hold Shift for 0.01 mm.")
        self.footprint = self.drag = None
        self.scale = 1.0
        self.origin = QPointF()

    def display(self, footprint, mount, contact=True):
        self.footprint, self.mount, self.contact = footprint, mount, contact
        self.update()

    def mousePressEvent(self, event):
        if self.footprint and event.button() == Qt.LeftButton:
            self.drag = event.position(), self.mount.offset_u, self.mount.offset_v
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if self.drag:
            pos, u, v = self.drag
            delta = (event.position() - pos) / self.scale
            digits = 2 if event.modifiers() & Qt.ShiftModifier else 1
            self.moved.emit(round(u + delta.x(), digits), round(v - delta.y(), digits))

    def mouseReleaseEvent(self, event):
        self.drag = None
        self.setCursor(Qt.OpenHandCursor)
        self.update()

    def paintEvent(self, event):
        with QPainter(self) as p:
            p.fillRect(self.rect(), QColor("#101722"))
            if not self.footprint:
                p.setPen(QColor("#aac1da"))
                p.drawText(self.rect(), Qt.AlignCenter, "Check the dimensions to preview contact")
                return
            p.setRenderHint(QPainter.Antialiasing)
            fp, mount = self.footprint, self.mount
            w, h = fp.host_size
            a, b = fp.size
            u, v = mount.offset_u, mount.offset_v
            host = QRectF(-w / 2, -h / 2, w, h)
            target = QRectF(u - a / 2, v - b / 2, a, b)
            limits = host.united(target)
            if self.drag is None:
                self.scale = min((self.width() - 112) / limits.width(), (self.height() - 58) / limits.height())
                centre = limits.center()
                self.origin = QPointF(self.width() / 2 - centre.x() * self.scale,
                                      self.height() / 2 + centre.y() * self.scale)

            def xy(x, y):
                return self.origin + QPointF(x, -y) * self.scale

            def box(rect, colour, fill, style=Qt.SolidLine):
                p.setPen(QPen(QColor(colour), 2, style))
                p.setBrush(QColor(fill))
                p.drawRect(QRectF(xy(rect.left(), rect.bottom()), xy(rect.right(), rect.top())))

            box(host, "#78baff", "#213b59")
            box(target, "#ffc474" if self.contact else "#ef8c72", "#25ffc474", Qt.DashLine)
            if self.contact:
                x0, y0, x1, y1 = fp.overlap
                box(QRectF(x0, y0, x1 - x0, y1 - y0), "#6bd6bf", "#226962")
                p.setPen(QPen(QColor("#ffc474"), 1.5, Qt.DashLine))
                p.setBrush(Qt.NoBrush)
                p.drawRect(QRectF(xy(target.left(), target.bottom()), xy(target.right(), target.top())))
            p.setPen(QPen(QColor("#cee5fa"), 1, Qt.DotLine))
            p.drawLine(xy(0, 0), xy(u, v))
            p.setPen(QPen(QColor("#c5dfff"), 2))
            p.drawLine(xy(0, 0) - QPointF(6, 0), xy(0, 0) + QPointF(6, 0))
            p.drawLine(xy(0, 0) - QPointF(0, 6), xy(0, 0) + QPointF(0, 6))
            p.setPen(QPen(QColor("#ffc474"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawEllipse(xy(u, v), 5, 5)

            p.setPen(QColor("#aac1da"))
            p.drawText(12, self.height() - 45, f"+{fp.axes[1].upper()}")
            p.drawLine(20, self.height() - 38, 20, self.height() - 18)
            p.drawLine(20, self.height() - 18, 40, self.height() - 18)
            p.drawText(45, self.height() - 13, f"+{fp.axes[0].upper()}")


class MountDialog(W.QDialog):
    def __init__(self, parent, project, mount):
        super().__init__(parent)
        self.project, self.original = project, mount
        self.inputs = {}
        self.setWindowTitle(f"Attach cooling   /   {mount.target}   ·   mm")
        self.resize(882, 515)
        self.setStyleSheet("""
            QLabel#heading {color:#89c5ff; font-size:15px; font-weight:600}
            QLabel#detail {color:#aac1da}
            QPushButton#apply:enabled {background:#2163b5; color:white; font-weight:600}
            QPushButton#apply:hover {background:#2a80e4}
        """)
        page = W.QVBoxLayout(self)
        page.setContentsMargins(18, 14, 18, 14)
        page.setSpacing(10)
        body = W.QHBoxLayout()
        body.setSpacing(24)
        page.addLayout(body, 1)
        controls = W.QVBoxLayout()
        controls.setSpacing(7)
        body.addLayout(controls, 1)
        controls.addWidget(self.label("Placement", "heading"))
        fields = W.QGridLayout()
        fields.setSpacing(7)
        controls.addLayout(fields)
        fields.setColumnStretch(1, 1)
        modes = ["Heat sink and pad", "Heat sink only", "Pad only"]
        kind = 2 if not mount.sink else 0 if mount.pad else 1
        self.field(fields, 0, 0, "kind", "Hardware", modes[kind], modes, span=3)
        self.field(fields, 1, 0, "face", "Face", mount.face, ("auto", "+x", "-x", "+y", "-y", "+z", "-z"))
        self.centre = W.QPushButton("Centre on face")
        self.centre.setAutoDefault(False)
        self.centre.clicked.connect(lambda: self.move_to(0, 0))
        fields.addWidget(self.centre, 1, 2, 1, 2)
        self.u_label = self.field(fields, 2, 0, "offset_u", "U offset", mount.offset_u)
        self.v_label = self.field(fields, 2, 2, "offset_v", "V offset", mount.offset_v)
        fields.addWidget(W.QLabel("Contact resistance (m² K/W)"), 3, 0, 1, 3)
        fields.addWidget(self.input("contact", mount.contact), 3, 3)
        materials = sorted(project.materials)

        self.pad_section = W.QWidget()
        pad = W.QGridLayout(self.pad_section)
        pad.setContentsMargins(0, 4, 0, 0)
        pad.addWidget(self.label("Thermal pad", "heading"), 0, 0, 1, 2)
        self.field(pad, 1, 0, "pad", "Thickness", mount.pad or 0.25)
        self.field(pad, 2, 0, "pad_material", "Material", mount.pad_material, materials)
        controls.addWidget(self.pad_section)

        self.sink_section = W.QWidget()
        sink = W.QGridLayout(self.sink_section)
        sink.setContentsMargins(0, 4, 0, 0)
        self.sink_title = self.label("Heat sink", "heading")
        sink.addWidget(self.sink_title, 0, 0, 1, 4)
        self.field(sink, 1, 0, "material", "Material", mount.material, materials, span=3)
        self.dimensions = {"width": "Width U", "depth": "Depth V", "base": "Base", "height": "Fin height",
                           "count": "Fin count", "thickness": "Fin width"}
        for i, (key, label) in enumerate(self.dimensions.items()):
            self.field(sink, 2 + i // 2, 2 * (i % 2), key, label, getattr(mount, key))
        controls.addWidget(self.sink_section)
        controls.addStretch()

        preview = W.QVBoxLayout()
        preview.setSpacing(9)
        body.addLayout(preview, 1)
        self.title = self.label("Contact preview", "heading")
        preview.addWidget(self.title)
        self.view = ContactView()
        self.view.moved.connect(self.move_to)
        preview.addWidget(self.view, 1)
        self.legend = W.QLabel()
        self.legend.setTextFormat(Qt.RichText)
        preview.addWidget(self.legend)
        self.summary = self.label("", "heading")
        preview.addWidget(self.summary)
        self.hint = self.label("", "detail")
        self.hint.setWordWrap(True)
        preview.addWidget(self.hint)
        bottom = W.QHBoxLayout()
        page.addLayout(bottom)
        self.status = self.label("", "detail")
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        buttons = W.QDialogButtonBox(W.QDialogButtonBox.Ok | W.QDialogButtonBox.Cancel)
        self.ok = buttons.button(W.QDialogButtonBox.Ok)
        self.ok.setObjectName("apply")
        self.ok.setText("Apply cooling")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        for widget in self.inputs.values():
            changed = widget.textChanged if isinstance(widget, W.QLineEdit) else widget.currentTextChanged
            changed.connect(self.refresh)
        self.refresh()

    @staticmethod
    def label(text, name):
        label = W.QLabel(text)
        label.setTextFormat(Qt.PlainText)
        label.setObjectName(name)
        return label

    def input(self, key, value, options=None):
        widget = combo(options, value) if options else W.QLineEdit(str(value))
        widget.setMinimumWidth(84)
        if options:
            widget.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.inputs[key] = widget
        return widget

    def field(self, layout, row, col, key, label, value, options=None, span=1):
        name = W.QLabel(label)
        control = self.input(key, value, options)
        name.setBuddy(control)
        layout.addWidget(name, row, col)
        layout.addWidget(control, row, col + 1, 1, span)
        return name

    def move_to(self, u, v):
        self.inputs["offset_u"].setText(str(u))
        self.inputs["offset_v"].setText(str(v))

    def read_mount(self):
        fields = self.inputs
        mode = fields["kind"].currentIndex()

        def number(key, label):
            try:
                value = float(fields[key].text())
                if math.isfinite(value):
                    return value
            except ValueError:
                pass
            raise ValueError(f"Enter a finite number for {label.lower()}.")

        contact = number("contact", "Contact resistance")
        if contact < 0:
            raise ValueError("Contact resistance must be zero or greater.")
        pad = number("pad", "Pad thickness") if mode != 1 else 0
        if mode != 1 and pad <= 0:
            raise ValueError("Enter a positive pad thickness.")
        if 0 < pad <= 1e-6:
            raise ValueError("Pad is thinner than the mesh plane tolerance.")
        dimensions = {}
        if mode != 2:
            values = {k: number(k, name) for k, name in self.dimensions.items()}
            spec = features.feature("Fin sink", **values)
            dimensions = {key: spec[key] for key in values}
            if spec["count"] * spec["thickness"] >= spec["width"]:
                raise ValueError("The fins need room for gaps. Widen the sink or reduce fin width or count.")
        return replace(self.original, face=fields["face"].currentText(),
                       offset_u=number("offset_u", "U offset"), offset_v=number("offset_v", "V offset"),
                       pad=pad, sink=mode != 2, pad_material=fields["pad_material"].currentText(),
                       material=fields["material"].currentText(), contact=contact, **dimensions)

    def refresh(self):
        mode = self.inputs["kind"].currentIndex()
        self.pad_section.setVisible(mode != 1)
        self.sink_section.setVisible(mode != 2)
        self.ok.setEnabled(False)
        self.candidate = None
        self.summary.clear()
        self.legend.clear()
        self.hint.clear()
        self.status.setStyleSheet("color:#ffb779")
        try:
            mount = self.read_mount()
        except ValueError as exc:
            self.title.setText("Contact preview")
            self.view.display(None, None)
            self.status.setText(str(exc))
            return
        self.status.setText("")
        try:
            fp = cooling.footprint(self.project, mount)
        except ValueError as exc:
            self.status.setText(str(exc))
            # Keep both outlines in view so the user can drag back into contact.
            try:
                fp = cooling.footprint(self.project, replace(mount, offset_u=0, offset_v=0))
            except ValueError:
                self.title.setText("Contact preview")
                self.view.display(None, None)
                return
        else:
            self.candidate = mount
            self.ok.setEnabled(True)
        self.view.display(fp, mount, contact=self.candidate is not None)
        u, v = [axis.upper() for axis in fp.axes]
        self.u_label.setText(f"U offset ({u})")
        self.v_label.setText(f"V offset ({v})")
        self.title.setText(f"Contact on {fp.face.upper()}    ·    U along +{u}, V along +{v}")
        self.sink_title.setText(f"Heat sink    ·    Fins run along {v}")
        w, h = fp.host_size
        a, b = fp.size
        x0, y0, x1, y1 = fp.overlap
        self.legend.setText(f'<span style="color:#78baff">Host   {w:.5g} × {h:.5g}</span>'
                            f'&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#ffc474">'
                            f'{"Sink" if mount.sink else "Untrimmed pad"}   {a:.5g} × {b:.5g} mm</span>')
        if self.candidate is None:
            self.summary.setText("No usable contact")
            self.hint.setText("Drag the outline back onto the host or choose Centre on face.")
            return
        self.summary.setText(f"{fp.area_mm2:.6g} mm² contact    ·    {fp.coverage:.1%} of host")
        helper = "Pad trimmed to contact." if mount.pad else "Direct contact with the sink base."
        self.hint.setText(f"Contact size   {x1 - x0:.5g} × {y1 - y0:.5g} mm. {helper} "
                          "Drag the drawing to adjust placement. Clearance is checked on Apply.")
        self.status.setStyleSheet("")
        self.status.setText("Resistance applies at each pad interface." if mount.pad else
                            "Resistance applies at the sink base.")

    def accept(self):
        if self.candidate is not None:
            super().accept()
