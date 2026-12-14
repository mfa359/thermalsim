"""Planar polygon editor for the CAD workbench. Profile coordinates are in mm.

The editor returns a list of points in the feature's sketch plane. Horizontal,
vertical and size commands change coordinates once, without storing constraints.
"""

from __future__ import annotations

import math

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox, QHBoxLayout,
    QHeaderView, QLabel, QLineEdit, QPushButton, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from thermalsim.features import points as read_points


def profile_text(vertices):
    """Do not round the feature dimensions to the display precision."""
    return " ".join(f"{x},{y}" for x, y in vertices)


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a, b, c, d):
    for i in range(2):
        if max(a[i], b[i]) < min(c[i], d[i]) or max(c[i], d[i]) < min(a[i], b[i]):
            return False
    return _cross(a, b, c) * _cross(a, b, d) <= 0 and _cross(c, d, a) * _cross(c, d, b) <= 0


def checked_area(vertices, revolve=False):
    """Return mm² for a simple polygon, or describe the first invalid edge."""
    n = len(vertices)
    if n < 3:
        raise ValueError("Draw at least three points.")
    if not all(math.isfinite(v) for p in vertices for v in p):
        raise ValueError("Use finite coordinates.")
    if revolve and any(x < 0 for x, _ in vertices):
        raise ValueError("Radius cannot be negative.")
    for i, a in enumerate(vertices):
        b = vertices[(i + 1) % n]
        if math.dist(a, b) < 1e-7:
            raise ValueError(f"Edge {i + 1} is too short. Remove the duplicate point.")
    for i, a in enumerate(vertices):
        b, prev = vertices[(i + 1) % n], vertices[i - 1]
        if _cross(prev, a, b) == 0 and sum((p - v) * (q - v) for v, p, q in zip(a, prev, b)) > 0:
            raise ValueError(f"Edges overlap at point {i + 1}.")
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            if _intersects(a, b, vertices[j], vertices[(j + 1) % n]):
                raise ValueError(f"Edges {i + 1} and {j + 1} intersect.")
    area = abs(math.fsum(_cross(vertices[0], vertices[i - 1], vertices[i]) for i in range(2, n))) / 2
    if not math.isfinite(area) or area <= 1e-14:
        raise ValueError("Draw a profile with a non-zero area.")
    return area


def snap(x, y, pitch=0, anchor=None):
    if pitch:
        x, y = round(x / pitch) * pitch, round(y / pitch) * pitch
    if anchor is not None:
        if abs(x - anchor[0]) >= abs(y - anchor[1]):
            y = anchor[1]
        else:
            x = anchor[0]
    return x, y


def resize_profile(vertices, width, height):
    """Scale about the lower left of the bounding box."""
    if not all(math.isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("Width and height must be positive.")
    xs, ys = zip(*vertices)
    x0, y0 = min(xs), min(ys)
    if max(xs) == x0 or max(ys) == y0:
        raise ValueError("Draw a profile with width and height first.")
    sx, sy = width / (max(xs) - x0), height / (max(ys) - y0)
    return tuple((x0 + (x - x0) * sx, y0 + (y - y0) * sy) for x, y in vertices)


def _rectangle(a, b):
    return a, (b[0], a[1]), b, (a[0], b[1])


def move_vertex(vertices, index, target, ortho=False):
    """In Ortho mode, move aligned neighbours with the edited corner."""
    result = list(vertices)
    result[index] = target
    if ortho:
        for axis in (0, 1):
            for step in (-1, 1):
                j = (index + step) % len(vertices)
                while j != index and vertices[j][axis] == vertices[index][axis]:
                    x, y = result[j]
                    result[j] = (x, target[1]) if axis else (target[0], y)
                    j = (j + step) % len(vertices)
    return result


class SketchCanvas(QWidget):
    changed = Signal()
    selected = Signal(int)
    message = Signal(str)
    finished = Signal()

    def __init__(self, vertices):
        super().__init__()
        self.setMinimumSize(380, 320)
        self.setMouseTracking(True)
        self.vertices = tuple(vertices)
        self.index = 0 if vertices else -1
        self.undo, self.redo = [], []
        self.pitch, self.snapping, self.ortho = 1.0, True, False
        self.centre, self.scale = QPointF(), 10.0
        self.mode = "Edit"
        self.hover = self.drag = self.pan = None
        self.started = False

    def set_mode(self, mode):
        self.mode = mode
        self.started = False
        self.hover = self.drag = self.pan = None
        self.setCursor(Qt.ArrowCursor if mode == "Edit" else Qt.CrossCursor)
        self.message.emit({
            "Edit": "Drag a vertex or edit a table value. Right-drag to pan, scroll to zoom.",
            "Profile": "Click to start a new outline. Click the first point to finish.",
            "Rectangle": "Drag opposite corners to replace the outline. Set the exact size on the right.",
        }[mode])
        self.update()

    def select(self, index):
        if 0 <= index < len(self.vertices):
            self.index = index
            self.selected.emit(index)
            self.update()

    def commit(self, vertices, index=0):
        vertices = tuple(vertices)
        if vertices != self.vertices:
            self.undo.append((self.vertices, self.index))
            self.redo.clear()
            self.vertices = vertices
            self.index = min(index, len(vertices) - 1)
            self.changed.emit()
            self.update()

    def restore(self, redo=False):
        stack, other = (self.redo, self.undo) if redo else (self.undo, self.redo)
        if stack:
            drawing = self.mode == "Profile" and self.started and len(self.vertices) > 1
            other.append((self.vertices, self.index))
            self.vertices, self.index = stack.pop()
            if not drawing:
                self.finished.emit()
            self.changed.emit()
            self.update()

    def fit(self):
        if len(self.vertices) < 2:
            x, y = self.vertices[0] if self.vertices else (0, 0)
            xs, ys = (x - 5, x + 25), (y - 5, y + 15)
        else:
            xs, ys = zip(*self.vertices)
        self.centre = QPointF((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
        self.scale = min((self.width() - 110) / max(max(xs) - min(xs), 0.001),
                         (self.height() - 110) / max(max(ys) - min(ys), 0.001))
        self.update()

    def screen(self, x, y):
        return QPointF(self.width() / 2 + (x - self.centre.x()) * self.scale,
                       self.height() / 2 - (y - self.centre.y()) * self.scale)

    def world(self, pos):
        return (self.centre.x() + (pos.x() - self.width() / 2) / self.scale,
                self.centre.y() - (pos.y() - self.height() / 2) / self.scale)

    def wheelEvent(self, event):
        pos = event.position()
        before = QPointF(*self.world(pos))
        self.scale = min(1e7, max(1e-5, self.scale * (1.2 if event.angleDelta().y() > 0 else 1 / 1.2)))
        self.centre += before - QPointF(*self.world(pos))
        self.update()

    def _pointer(self, event):
        anchor = None
        shift = event.modifiers() & Qt.ShiftModifier
        if self.mode == "Profile" and self.started and (self.ortho or shift):
            anchor = self.vertices[-1]
        elif self.mode == "Edit" and self.drag is not None and shift:
            anchor = self.drag
        return snap(*self.world(event.position()), self.pitch if self.snapping else 0, anchor)

    def mousePressEvent(self, event):
        pos = event.position()
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan = pos
            return
        if event.button() != Qt.LeftButton:
            return
        self.hover = self._pointer(event)
        if self.mode == "Profile":
            if self.started and len(self.vertices) >= 3 and (self.screen(*self.vertices[0]) - pos).manhattanLength() < 12:
                self.finished.emit()
                return
            old = self.vertices if self.started else ()
            if not old or old[-1] != self.hover:
                self.commit((*old, self.hover), len(old))
            self.started = True
        elif self.mode == "Rectangle":
            self.drag = self.hover
        elif self.vertices:
            distances = [(self.screen(*p) - pos).manhattanLength() for p in self.vertices]
            if min(distances) <= 14:
                self.select(distances.index(min(distances)))
                self.drag = self.vertices[self.index]
                self.hover = self.drag
        self.update()

    def mouseMoveEvent(self, event):
        if self.pan is not None:
            delta = event.position() - self.pan
            self.pan = event.position()
            self.centre += QPointF(-delta.x() / self.scale, delta.y() / self.scale)
        else:
            self.hover = self._pointer(event)
        self.update()

    def mouseReleaseEvent(self, event):
        if event.button() in (Qt.RightButton, Qt.MiddleButton):
            self.pan = None
        elif self.drag is not None and event.button() == Qt.LeftButton:
            if self.mode == "Rectangle":
                end = self._pointer(event)
                if self.drag[0] != end[0] and self.drag[1] != end[1]:
                    self.commit(_rectangle(self.drag, end), 2)
                    self.finished.emit()
            elif self.hover != self.drag:
                self.commit(self._preview(), self.index)
            self.drag = None
            self.update()

    def _preview(self):
        if self.drag is None:
            return self.vertices
        if self.mode == "Rectangle":
            return _rectangle(self.drag, self.hover)
        return move_vertex(self.vertices, self.index, self.hover, self.ortho)

    def paintEvent(self, event):
        painter = QPainter(self)
        try:
            painter.fillRect(self.rect(), QColor("#10141a"))
            origin = self.screen(0, 0)
            pitch = self.pitch * self.scale
            while pitch < 12:
                pitch *= 5
            painter.setPen(QColor("#202a35"))
            x = origin.x() % pitch
            while x < self.width():
                painter.drawLine(round(x), 0, round(x), self.height())
                x += pitch
            y = origin.y() % pitch
            while y < self.height():
                painter.drawLine(0, round(y), self.width(), round(y))
                y += pitch
            painter.setPen(QColor("#495c71"))
            painter.drawLine(QPointF(origin.x(), 0), QPointF(origin.x(), self.height()))
            painter.drawLine(QPointF(0, origin.y()), QPointF(self.width(), origin.y()))
            painter.setRenderHint(QPainter.Antialiasing)
            points = self._preview()
            xy = [self.screen(*v) for v in points]
            painter.setPen(QPen(QColor("#60adff"), 2))
            painter.setBrush(QColor(47, 111, 189, 60))
            if len(xy) > 1:
                painter.drawPolygon(QPolygonF(xy))
            if self.mode == "Profile" and self.started and self.hover is not None:
                painter.setPen(QPen(QColor("#90c9ff"), 1, Qt.DashLine))
                painter.drawLine(xy[-1], self.screen(*self.hover))
            for i, a in enumerate(xy):
                j = (i + 1) % len(xy)
                b = xy[j]
                if i == self.index:
                    painter.setPen(QPen(QColor("#ffbf66"), 2))
                    painter.drawLine(a, b)
                if math.dist(points[i], points[j]) * self.scale > 75:
                    mid = (a + b) / 2
                    text = f"{math.dist(points[i], points[j]):.6g}"
                    w = painter.fontMetrics().horizontalAdvance(text) + 12
                    rect = QRectF(mid.x() - w / 2, mid.y() - 10, w, 20)
                    painter.fillRect(rect, QColor("#1c2632"))
                    painter.setPen(QColor("#ffcc89" if i == self.index else "#c8d9ef"))
                    painter.drawText(rect, Qt.AlignCenter, text)
            for i, v in enumerate(xy):
                colour = QColor("#ffbf66" if i == self.index else "#abcfff")
                painter.setPen(colour)
                painter.setBrush(colour)
                painter.drawEllipse(v, 5, 5)
                painter.drawText(v + QPointF(8, -8), str(i + 1))
            painter.setPen(QColor("#98aabc"))
            unit = f"Grid {pitch / self.scale:g} mm"
            if self.hover is not None:
                unit += f"     ({self.hover[0]:.6g}, {self.hover[1]:.6g}) mm"
            painter.drawText(12, self.height() - 12, unit)
        finally:
            painter.end()


class ProfileDialog(QDialog):
    def __init__(self, parent, text, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(1000, 650)
        self.setStyleSheet("""
            QDialog {background:#14171c}
            QLabel, QCheckBox {color:#e8ebf0}
            QTableWidget, QLineEdit, QDoubleSpinBox {
                background:#1c2027; color:#e8ebf0; selection-background-color:#2f6fbd;
                border:1px solid #394454; padding:4px
            }
            QHeaderView::section, QTableCornerButton::section {
                background:#243041; color:#b6c6da; border:0; padding:4px
            }
            QHeaderView {background:#1c2027}
            QPushButton {background:#253043; color:#e8ebf0; border:0; border-radius:4px; padding:7px 10px}
            QPushButton:checked, QPushButton#accept {background:#2f6fbd}
            QPushButton:hover {background:#345c8e}
            QPushButton:disabled {background:#1e242d; color:#6a7688}
        """)
        self.revolve = "revol" in title.lower() or "r,z" in title.lower()
        try:
            initial = read_points(text)
        except ValueError:
            initial = []
        if len(initial) > 1 and initial[0] == initial[-1]:
            initial.pop()
        self.canvas = c = SketchCanvas(initial)
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        layout.addLayout(toolbar)
        self.modes = QButtonGroup(self)
        for tool in ("Edit", "Profile", "Rectangle"):
            button = self._button(toolbar, tool, lambda checked=False, t=tool: c.set_mode(t))
            button.setCheckable(True)
            self.modes.addButton(button)
        toolbar.addSpacing(14)
        self.back = self._button(toolbar, "Undo", lambda: c.restore())
        self.forward = self._button(toolbar, "Redo", lambda: c.restore(True))
        self._button(toolbar, "Fit", c.fit)
        QShortcut(QKeySequence.Undo, self, activated=lambda: c.restore())
        QShortcut(QKeySequence.Redo, self, activated=lambda: c.restore(True))
        toolbar.addStretch()
        snap_box = QCheckBox("Snap")
        snap_box.setChecked(True)
        snap_box.toggled.connect(lambda checked: setattr(c, "snapping", checked))
        toolbar.addWidget(snap_box)
        grid = QDoubleSpinBox()
        grid.setDecimals(4)
        grid.setRange(0.0001, 1000)
        grid.setSingleStep(0.1)
        grid.setValue(c.pitch)
        grid.setSuffix(" mm")
        grid.valueChanged.connect(self._grid)
        toolbar.addWidget(grid)
        orthogonal = QCheckBox("Ortho")
        orthogonal.setToolTip("Draw horizontal or vertical edges and preserve aligned neighbours when editing. "
                              "Hold Shift to move along one axis.")
        orthogonal.toggled.connect(lambda checked: setattr(c, "ortho", checked))
        toolbar.addWidget(orthogonal)

        middle = QHBoxLayout()
        layout.addLayout(middle, 1)
        middle.addWidget(c, 1)
        side = QVBoxLayout()
        middle.addLayout(side)
        side.addWidget(QLabel("Vertices and outgoing edge lengths (mm)"))
        self.table = table = QTableWidget(0, 3)
        table.setHorizontalHeaderLabels(("R", "Z", "Length") if self.revolve else ("X", "Y", "Length"))
        table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        table.setSelectionBehavior(QAbstractItemView.SelectRows)
        table.setSelectionMode(QAbstractItemView.SingleSelection)
        table.setMinimumWidth(292)
        table.itemChanged.connect(self._edit)
        table.currentCellChanged.connect(lambda row, *_: c.select(row))
        side.addWidget(table, 1)
        row = QHBoxLayout()
        side.addLayout(row)
        self._button(row, "Insert midpoint", lambda: self._action("Insert"))
        self._button(row, "Delete vertex", lambda: self._action("Delete"))
        row = QHBoxLayout()
        side.addLayout(row)
        self._button(row, "Horizontal", lambda: self._action("Horizontal"))
        self._button(row, "Vertical", lambda: self._action("Vertical"))
        side.addWidget(QLabel("Overall size (mm)  ·  keep lower left fixed"))
        row = QHBoxLayout()
        side.addLayout(row)
        self.width_edit, self.height_edit = QLineEdit(), QLineEdit()
        for edit in (self.width_edit, self.height_edit):
            edit.setFixedWidth(86)
        row.addWidget(self.width_edit)
        row.addWidget(QLabel("×"))
        row.addWidget(self.height_edit)
        self._button(row, "Resize", self._resize)
        self.hint = QLabel()
        layout.addWidget(self.hint)
        bottom = QHBoxLayout()
        layout.addLayout(bottom)
        self.summary = QLabel()
        bottom.addWidget(self.summary, 1)
        self._button(bottom, "Cancel", self.reject)
        self.ok = self._button(bottom, "Use profile", self.accept)
        self.ok.setObjectName("accept")

        c.message.connect(self.hint.setText)
        c.changed.connect(self.refresh)
        c.selected.connect(self._select)
        c.finished.connect(self._edit_mode)
        self._edit_mode()
        self.refresh()
        if not initial:
            self.modes.buttons()[1].click()

    @staticmethod
    def _button(row, label, command):
        button = QPushButton(label)
        button.setAutoDefault(False)
        button.clicked.connect(command)
        row.addWidget(button)
        return button

    def _edit_mode(self):
        self.modes.buttons()[0].click()

    def showEvent(self, event):
        super().showEvent(event)
        self.canvas.fit()

    def _grid(self, value):
        self.canvas.pitch = value
        self.canvas.update()

    def _select(self, index):
        if self.table.currentRow() != index:
            self.table.selectRow(index)

    def _action(self, operation, value=None):
        c = self.canvas
        vertices = list(c.vertices)
        if not vertices:
            return
        i, j = c.index, (c.index + 1) % len(vertices)
        x, y = vertices[i]
        u, v = vertices[j]
        self._edit_mode()
        if operation == "Delete":
            del vertices[i]
        elif operation == "Insert" and len(vertices) >= 2:
            i += 1
            vertices.insert(i, ((x + u) / 2, (y + v) / 2))
        elif operation == "Horizontal":
            vertices[j] = u, y
        elif operation == "Vertical":
            vertices[j] = x, v
        elif operation == "Length":
            length = math.hypot(u - x, v - y)
            if length == 0 or value <= 0:
                raise ValueError("Use a positive length on a nonzero edge.")
            ratio = value / length
            vertices = move_vertex(vertices, j, (x + (u - x) * ratio, y + (v - y) * ratio), c.ortho)
        c.commit(vertices, i)

    def _edit(self, item):
        c = self.canvas
        i, column = item.row(), item.column()
        try:
            value = float(item.text())
            if not math.isfinite(value):
                raise ValueError("Use a finite number.")
            c.select(i)
            if column == 2:
                self._action("Length", value)
            else:
                x, y = c.vertices[i]
                target = (x, value) if column else (value, y)
                c.commit(move_vertex(c.vertices, i, target, c.ortho), i)
        except ValueError as error:
            self.refresh()
            self.hint.setText(str(error))

    def _resize(self):
        c = self.canvas
        try:
            vertices = resize_profile(c.vertices, float(self.width_edit.text()), float(self.height_edit.text()))
            c.commit(vertices, c.index)
            c.fit()
        except ValueError as error:
            self.hint.setText(str(error))

    def refresh(self):
        c, table = self.canvas, self.table
        self.back.setEnabled(bool(c.undo))
        self.forward.setEnabled(bool(c.redo))
        vertices = c.vertices
        table.blockSignals(True)
        try:
            table.setRowCount(len(vertices))
            for row, point in enumerate(vertices):
                length = math.dist(point, vertices[(row + 1) % len(vertices)])
                for col, value in enumerate((*point, length)):
                    item = table.item(row, col)
                    if item is None:
                        item = QTableWidgetItem()
                        table.setItem(row, col, item)
                    item.setText(f"{value:.8g}" if col == 2 else f"{value:.12g}")
                    item.setToolTip(f"{value} mm")
            if vertices:
                table.selectRow(c.index)
        finally:
            table.blockSignals(False)
        if vertices:
            for edit, axis in zip((self.width_edit, self.height_edit), zip(*vertices)):
                edit.setText(f"{max(axis) - min(axis):.12g}")
        else:
            self.width_edit.clear()
            self.height_edit.clear()
        try:
            area = checked_area(vertices, self.revolve)
        except ValueError as error:
            self.summary.setStyleSheet("color:#ffb579")
            self.summary.setText(str(error))
            self.ok.setEnabled(False)
        else:
            perimeter = sum(math.dist(p, vertices[i - 1]) for i, p in enumerate(vertices))
            self.summary.setStyleSheet("color:#8cc8ff")
            self.summary.setText(f"{len(vertices)} vertices    ·    Area {area:.8g} mm²    ·    Perimeter {perimeter:.8g} mm")
            self.ok.setEnabled(True)


def edit_profile(parent, text: str, title: str) -> str | None:
    dialog = ProfileDialog(parent, text, title)
    try:
        if dialog.exec() == QDialog.Accepted:
            return profile_text(dialog.canvas.vertices)
        return None
    finally:
        dialog.deleteLater()
