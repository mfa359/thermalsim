"""Qt 6 controls for the independent study runner. No solving in the UI thread."""
from __future__ import annotations

from dataclasses import asdict

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QScrollArea, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from thermalsim.objects import Opening
from thermalsim.studies import MODES, PARAMETERS, Settings


class StudyPanel(QWidget):
    runRequested = Signal()
    meshRequested = Signal()
    contactsRequested = Signal()
    stopRequested = Signal()
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._updating = True
        self.result = None
        self.fields = {}
        root = QVBoxLayout(self)
        root.setContentsMargins(4, 4, 4, 4)
        self.tabs = QTabWidget()
        root.addWidget(self.tabs, 1)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.tabs.addTab(self.scroll, "Setup")
        page = QWidget()
        self.scroll.setWidget(page)
        self.form = QFormLayout(page)
        self.form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self.form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.form.setContentsMargins(8, 10, 8, 10)
        self._field("mode", "Cooling", MODES)
        self._field("ambient_c", "Ambient (°C)")
        self._field("cell_mm", "Max cell (mm)")
        self._field("radiation", "Surface radiation", check=True)
        self._field("duration", "Duration (s)", tip="Use 0 for steady state, or a multiple of the time step.")
        self._field("dt", "Time step (s)")
        self._field("bottom_c", "Floor (°C)", tip="Hold the lower faces at z = 0 at this temperature.")
        self._field("speed", "Speed +X (m/s)")
        self._field("air_mm", "Added air (mm)", tip="Additional air on all six sides of the model.")
        self._field("vent_pct", "Vent area (%)", tip="Fraction of each end wall open to air, on −X and +X.")
        self._field("fan_lps", "Free flow (L/s)")
        self._field("fan_pa", "Shutoff (Pa)")
        self._field("system_k", "System loss K", tip="Pressure drop = K × flow², in Pa with flow in m³/s.")
        self._field("h", "h (W/m²K)", tip="Fixed exposed-face coefficient or outside coefficient on box walls.")
        self._field("turbulence", "Turbulence", {"laminar": "Laminar", "zero-equation": "Mixing length",
                                              "k-epsilon": "k-epsilon"})
        self._field("scheme", "Scheme", {"hybrid": "Hybrid", "second": "Second order"})
        self._field("iterations", "Iteration limit")
        self._section("PART MONITOR")
        self._field("monitor", "Part", {"": "Whole model"})
        self._field("local_mm", "Local cell (mm)", tip="Use 0 to inherit the mesh, or specify a finer cell around the part.")
        self._field("amps", "DC current (A)", tip="Steady Joule heating between opposite faces of this conductor.")
        self._field("current_axis", "From − to +", {a: a.upper() for a in "xyz"})
        self._section("DESIGN STUDY")
        self._field("parameter", "Vary", PARAMETERS)
        self._field("values", "Values", tip="Comma-separated values. Mesh studies should run coarse to fine.")
        self.fields["values"].setPlaceholderText("e.g. 3, 2, 1.5")
        self.note = QLabel()
        self.note.setWordWrap(True)
        self.form.addRow(self.note)
        self._results_tab()
        self.progress = QLabel("Set part power, choose cooling and run.")
        self.progress.setWordWrap(True)
        root.addWidget(self.progress)
        actions = QHBoxLayout()
        self.start = QPushButton("Run study")
        self.start.setObjectName("runStudy")
        self.start.clicked.connect(self.runRequested.emit)
        self.preview = QPushButton("Check mesh")
        self.preview.setToolTip("Preview the first case with its actual grid and local refinements.")
        self.preview.clicked.connect(self.meshRequested.emit)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self.stopRequested.emit)
        self.stop.setToolTip("Stop between solver iterations. Retain completed sweep cases.")
        actions.addWidget(self.preview)
        actions.addWidget(self.start, 1)
        actions.addWidget(self.stop)
        root.addLayout(actions)
        self.restore({})
        self.set_busy(False)
        self.show_result(None)

    def _section(self, title):
        label = QLabel(title)
        label.setStyleSheet("color: #64b6f9; font-weight: 600; padding-top: 7px")
        self.form.addRow(label)

    def _field(self, key, label, choices=None, check=False, tip=""):
        if choices is not None:
            field = QComboBox()
            field.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            field.setMinimumContentsLength(10)
            for value, display in choices.items():
                field.addItem(display, value)
            field.currentIndexChanged.connect(self._edited)
        elif check:
            field = QCheckBox()
            field.toggled.connect(self._edited)
        else:
            field = QLineEdit()
            field.textChanged.connect(self._edited)
        field.setObjectName(key)
        field.setToolTip(tip)
        self.fields[key] = field
        self.form.addRow(label, field)

    def _results_tab(self):
        page = QWidget()
        self.tabs.addTab(page, "Compare")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(4, 4, 4, 4)
        self.headline = QLabel()
        self.headline.setWordWrap(True)
        layout.addWidget(self.headline)
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Case", "Peak °C", "Δ K", "Cells", "Status"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self._details)
        layout.addWidget(self.table, 1)
        self.detail = QPlainTextEdit()
        self.detail.setReadOnly(True)
        layout.addWidget(self.detail, 2)
        self.contacts = QPushButton("Inspect heat flow between parts…")
        self.contacts.clicked.connect(self.contactsRequested.emit)
        layout.addWidget(self.contacts)
        controls = QHBoxLayout()
        self.csv = QPushButton("Cases CSV")
        self.csv.clicked.connect(lambda: self._export(False))
        self.history = QPushButton("Last trace CSV")
        self.history.clicked.connect(lambda: self._export(True))
        controls.addWidget(self.csv)
        controls.addWidget(self.history)
        layout.addLayout(controls)

    def _edited(self, *_):
        if self._updating:
            return
        self._visibility()
        if self.result:
            self.progress.setText("Setup changed. Compare shows the previous study.")
        self.changed.emit()

    def _visibility(self):
        mode = self.fields["mode"].currentData()
        cfd = mode.startswith("cfd")
        fan = mode in ("fan", "cfd_fan")
        monitor = bool(self.fields["monitor"].currentData())
        try:
            transient = float(self.fields["duration"].text()) > 0
        except ValueError:
            transient = False
        vary = self.fields["parameter"].currentData()
        visible = dict(speed=mode in ("forced", "cfd_forced"), h=mode in ("fixed_h", "cfd_box", "cfd_vents", "cfd_fan"),
                       bottom_c=mode == "bottom", system_k=mode == "fan", fan_lps=fan, fan_pa=fan, air_mm=cfd,
                       vent_pct=mode in ("cfd_vents", "cfd_fan"), scheme=cfd, turbulence=cfd, iterations=cfd and not transient,
                       dt=transient, local_mm=monitor, amps=monitor and not transient and not cfd,
                       current_axis=monitor and not transient and not cfd, values=bool(vary))
        self._visible = visible
        for key, show in visible.items():
            self.form.setRowVisible(self.fields[key], show)
        hints = ["Duration 0 runs a steady study."]
        if vary == "cell_mm":
            hints.append("Use decreasing sizes. Check that the grid cell count changes.")
        if mode == "cfd":
            hints.append("For natural convection start with laminar or mixing length.")
        if mode == "enclosure":
            hints.append("Use the project's existing fan or walls for a single mixed air temperature.")
        if cfd:
            hints.append("Check mesh sensitivity and compare with a reference before relying on CFD.")
        self.note.setText(" ".join(hints))

    def set_project(self, project):
        self.set_objects([o.name for o in project.objects if not isinstance(o, Opening)] if project else [])

    def set_objects(self, names):
        self._updating = True
        parts = self.fields["monitor"]
        previous = parts.currentData()
        parts.clear()
        parts.addItem("Whole model", "")
        for name in names:
            parts.addItem(name, name)
        parts.setCurrentIndex(max(0, parts.findData(previous)))
        self._updating = False
        self._visibility()

    def state(self):
        data = {}
        for key, field in self.fields.items():
            if isinstance(field, QComboBox):
                data[key] = field.currentData()
            elif isinstance(field, QCheckBox):
                data[key] = field.isChecked()
            else:
                data[key] = field.text().strip()
        return data

    def restore(self, state):
        self._updating = True
        try:
            data = {**asdict(Settings()), **(state or {})}
            for key, field in self.fields.items():
                value = data[key]
                if isinstance(field, QComboBox):
                    index = field.findData(value)
                    if index < 0 and key == "monitor" and value:
                        field.addItem(value, value)
                        index = field.count() - 1
                    field.setCurrentIndex(max(0, index))
                elif isinstance(field, QCheckBox):
                    field.setChecked(bool(value))
                else:
                    field.setText(", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value))
        finally:
            self._updating = False
        self._visibility()

    def settings(self):
        values = self.state()
        for key, default in asdict(Settings()).items():
            if not self._visible.get(key, True):
                values[key] = default
            elif isinstance(self.fields[key], QLineEdit):
                try:
                    if key == "values":
                        values[key] = tuple(float(item) for item in values[key].split(","))
                    else:
                        values[key] = int(values[key]) if key == "iterations" else float(values[key])
                except ValueError as exc:
                    label = self.form.labelForField(self.fields[key]).text()
                    raise ValueError(f"Check the number entered for {label}.") from exc
        s = Settings(**values)
        s.validate()
        return s

    def set_busy(self, busy):
        self.start.setEnabled(not busy)
        self.preview.setEnabled(not busy)
        self.contacts.setEnabled(not busy and bool(self.result and self.result.project))
        self.scroll.setEnabled(not busy)
        self.stop.setEnabled(busy)
        if busy:
            self.set_progress("Preparing mesh…")

    @Slot(str)
    def set_progress(self, text):
        self.progress.setText(text)

    def show_result(self, result):
        self.result = result
        self.contacts.setEnabled(bool(result and result.project))
        self.table.setRowCount(0)
        self.detail.clear()
        cases = result.cases if result else []
        self.csv.setEnabled(bool(cases))
        self.history.setEnabled(bool(result and result.project and result.project.result is not None
                                     and result.project.result.times is not None))
        if not cases:
            self.tabs.setCurrentIndex(0)
            self.headline.setText("Run a study to compare temperatures.")
            self.progress.setText("Stopped." if result and result.cancelled else "Set part power, choose cooling and run.")
            return
        parameter = cases[0].get("parameter", "")
        label = PARAMETERS.get(parameter, "Study")
        self.headline.setText(f"{label} · Δ from previous case. Select a row for part temperatures.")
        for i, row in enumerate(cases):
            self.table.insertRow(i)
            value = row.get("value")
            columns = (f"{value:g}" if value is not None else str(i + 1),
                       f"{row['peak_c']:.2f}" if "peak_c" in row else "—",
                       f"{row['change_k']:+.2f}" if "change_k" in row else "—", str(row.get("cells", "—")),
                       row["status"])
            for j, text in enumerate(columns):
                item = QTableWidgetItem(text)
                item.setToolTip(row.get("error", row["label"]))
                if j < 4:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()
        valid = [i for i, row in enumerate(cases) if "peak_c" in row]
        self.table.selectRow(valid[-1] if valid else len(cases) - 1)
        self.tabs.setCurrentIndex(1)
        self.progress.setText(("Stopped. " if result.cancelled else "") + f"{len(valid)} of {len(cases)} cases solved. "
                              "The viewport shows the last solved case.")

    def _details(self):
        i = self.table.currentRow()
        if not self.result or i < 0 or i >= len(self.result.cases):
            return
        row = self.result.cases[i]
        if "error" in row:
            self.detail.setPlainText(row["error"])
            return
        lines = [row["label"], row["status"], f"Peak   {row['peak_c']:.3f} °C  ·  {row['hottest']}",
                 f"Input   {row['total_w']:.5g} W", f"Energy residual   {row['residual_w']:.3g} W",
                 f"Iterations   {row['iterations']}"]
        if not row["energy_ok"]:
            lines.append("Residual exceeds 1% of supplied power.")
        if "monitor_c" in row:
            lines.append(f"Monitor   {row['monitor']}   {row['monitor_c']:.3f} °C")
        if "monitor_change_k" in row:
            lines.append(f"Monitor change   {row['monitor_change_k']:+.3f} K")
        if "max_speed_mps" in row:
            lines.append(f"Peak speed   {row['max_speed_mps']:.4g} m/s")
        if "fan_lps" in row:
            lines.append(f"Fan   {row['fan_lps']:.4g} L/s at {row['fan_pa']:.4g} Pa")
        volume = [(name, value) for name, value in row.items() if name.startswith("Volume error ")]
        if volume:
            lines.append("\nMesh vs. CAD volume")
            lines.extend(f"{name}   {value:+.3g}" for name, value in volume)
        lines.append("")
        lines.extend(f"{name}   {value:.4g}" for name, value in row.items()
                     if name.startswith(("Tmin ", "Tmax ", "Tj ", "Tmean ", "Voltage ", "Loss ")))
        self.detail.setPlainText("\n".join(lines))

    def _export(self, trace):
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "trace.csv" if trace else "cases.csv", "CSV (*.csv)")
        if path:
            try:
                (self.result.export_history if trace else self.result.export_csv)(path)
            except (OSError, ValueError) as error:
                QMessageBox.warning(self, "Export failed", str(error))
