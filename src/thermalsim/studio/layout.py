"""Studio window layout, command groups and dark palette."""
from PySide6 import QtCore as C, QtGui as G, QtWidgets as W

from thermalsim import features
from thermalsim.study_panel import StudyPanel
from thermalsim.studio.viewport import VIEWS, Viewport


STYLE = """
QWidget {background:#161d27; color:#e1ebf6; font-family:'Segoe UI'; font-size:13px;}
QMainWindow, QStatusBar, QMenuBar {background:#101620;}
QMenuBar::item, QMenu::item {padding:6px 12px;}
QMenuBar::item:selected, QMenu::item:selected {background:#285ba1;}
QMenu {border:1px solid #34435a;}
QToolBar {border:0; padding:5px; spacing:4px; background:#1c2634;}
QToolBar::separator {background:#36465a; width:1px; margin:5px 6px;}
QLineEdit,QComboBox,QPlainTextEdit,QTableWidget,QTreeWidget {background:#101722; border:1px solid #303f54;
 selection-background-color:#255691; selection-color:white; border-radius:4px; padding:5px;}
QLineEdit:focus,QComboBox:focus {border-color:#69b6ff;}
QPushButton,QToolButton {background:#26374c; padding:6px 10px; border:1px solid #354860; border-radius:4px;}
QToolButton::menu-indicator {width:0;}
QPushButton:hover,QToolButton:hover, QToolButton:checked {background:#305475;}
QPushButton#runStudy {background:#2163b5; color:white; padding:8px; font-weight:600;}
QPushButton#runStudy:hover {background:#2a80e4;}
QWidget:disabled {color:#73849c;}
QDockWidget::title {background:#1c2634; padding:8px; color:#a7c7ec; font-weight:600;}
QHeaderView::section {background:#202d3f; border:0; padding:6px; color:#9cb6d3;}
QTreeWidget::item {height:25px; padding:2px;}
QTreeWidget::item:selected {background:#264f81;}
QLabel#hint {color:#aac1da; padding:5px;}
QLabel#brand {font-size:16px; color:#83c2ff; font-weight:600; background:transparent; padding:0 10px;}
QTabBar::tab {padding:7px 15px; color:#96adc7; background:#161d27;}
QTabBar::tab:selected {color:white; border-bottom:2px solid #68b5ff; background:#213248;}
QTabWidget::pane,QScrollArea {border:0;}
QMainWindow::separator {background:#0e141f; width:5px; height:5px;}
QStatusBar QLabel {background:transparent;}
"""


def build(ui):
    ui.setStyleSheet(STYLE)
    ui.resize(1440, 890)
    ui.setMinimumSize(1070, 665)
    ui.commands = []

    def command(title, fn, shortcut=""):
        action = G.QAction(title, ui)
        action.triggered.connect(lambda _: ui.guard(fn))
        if shortcut:
            action.setShortcut(G.QKeySequence(shortcut))
        ui.commands.append(action)
        return action

    def group(title, commands):
        menu = ui.menuBar().addMenu(title)
        for item in commands:
            if item is None:
                menu.addSeparator()
            else:
                menu.addAction(item)
        return menu

    new = command("New", ui.new, "Ctrl+N")
    op = command("Open…", ui.open, "Ctrl+O")
    save = command("Save", ui.save, "Ctrl+S")
    demo = command("Example assembly", ui.demo)
    cad = command("Add STEP / IGES / BREP…", ui.import_cad)
    board = command("Open KiCad board…", ui.board)
    package = command("Package on board…", ui.package)
    project = command("Open thermal model…", ui.import_project)
    output = command("Export design…", ui.export_design, "Ctrl+E")
    group("File", [new, op, save, command("Save as…", ui.save_as, "Ctrl+Shift+S"), None, demo, cad, board,
                   package, project, command("Load part powers CSV…", ui.powers), None, output,
                   command("Save viewport PNG…", ui.export_image), command("Export solved VTK…", ui.export_field),
                   command("Export thermal project JSON…", ui.export_model)])
    undo = command("Undo", lambda: ui.step(False), "Ctrl+Z")
    redo = command("Redo", lambda: ui.step(True), "Ctrl+Y")
    edit = command("Edit", ui.edit, "F2")
    remove = command("Delete", ui.remove, "Del")
    group("Edit", [undo, redo, edit, command("Suppress / resume operation", ui.suppress), remove])
    attach = command("Attach cooling…", ui.attach)
    parts = group("Part", [command(k, lambda key=k: ui.add_part(key)) for k in ft_parts()] + [None, attach, cad])
    ops = group("Feature", [command(k, lambda key=k: ui.add_op(key)) for k in features.OPERATIONS])
    mesh = command("Check mesh", ui.check_mesh, "F4")
    inspect = group("Inspect", [command("Mass and dimensions", ui.measure), command("Clearance of two parts", ui.distance),
                                command("Check interferences", ui.collisions), None, mesh,
                                command("Thermal contacts…", ui.show_contacts), command("Study report", ui.report)])
    group("Simulation", [package, board, project, attach, command("Remove cooling", ui.detach),
                         mesh, command("Run study", ui.run, "F5"),
                         command("CPU usage…", ui.resources)])
    view = group("View", [command(k, lambda key=k: ui.viewport.view(key)) for k in VIEWS] +
                 [command("Fit", lambda: ui.viewport.view("Fit"), "F"), None,
                  command("Hide selected", ui.hide_parts, "H"), command("Isolate selected", ui.isolate),
                  command("Show all", ui.show_all, "Shift+H")])
    tools = ui.addToolBar("Design")
    tools.setMovable(False)
    title = W.QLabel("ThermalSim    /    Studio")
    title.setObjectName("brand")
    tools.addWidget(title)
    for action in [new, op, save, None, undo, redo, None]:
        tools.addAction(action) if action else tools.addSeparator()

    def dropdown(title, menu):
        button = W.QToolButton()
        button.setText(title + "  ▾")
        button.setMenu(menu)
        button.setPopupMode(W.QToolButton.ToolButtonPopupMode.InstantPopup)
        tools.addWidget(button)

    dropdown("Add part", parts)
    dropdown("Feature", ops)
    dropdown("Inspect", inspect)
    tools.addSeparator()
    for action in (edit, output, demo):
        tools.addAction(action)

    def dock(title, location, content):
        widget = W.QDockWidget(title, ui)
        widget.setWidget(content)
        widget.setFeatures(W.QDockWidget.DockWidgetFeature.DockWidgetMovable |
                           W.QDockWidget.DockWidgetFeature.DockWidgetFloatable)
        ui.addDockWidget(location, widget)
        return widget

    panel = W.QWidget()
    left = W.QVBoxLayout(panel)
    left.setContentsMargins(6, 6, 6, 6)
    ui.tree = W.QTreeWidget()
    ui.tree.setColumnCount(2)
    ui.tree.setHeaderLabels(["Part / feature", "W"])
    ui.tree.header().setSectionResizeMode(0, W.QHeaderView.ResizeMode.Stretch)
    ui.tree.header().setStretchLastSection(False)
    ui.tree.header().resizeSection(1, 46)
    ui.tree.setSelectionMode(W.QAbstractItemView.SelectionMode.ExtendedSelection)
    ui.tree.setIndentation(14)
    ui.tree.itemSelectionChanged.connect(ui.selection)
    ui.tree.itemDoubleClicked.connect(lambda *_: ui.guard(ui.edit))
    ui.tree.setContextMenuPolicy(C.Qt.ContextMenuPolicy.CustomContextMenu)
    ui.tree.customContextMenuRequested.connect(ui.context)
    left.addWidget(ui.tree, 1)
    ui.properties = W.QLabel()
    ui.properties.setWordWrap(True)
    ui.properties.setTextFormat(C.Qt.TextFormat.PlainText)
    ui.properties.setObjectName("hint")
    ui.properties.setMinimumHeight(108)
    left.addWidget(ui.properties)
    row = W.QHBoxLayout()
    for label, callback in (("Hide", ui.hide_parts), ("Isolate", ui.isolate), ("Show all", ui.show_all)):
        button = W.QPushButton(label)
        button.clicked.connect(lambda _, fn=callback: ui.guard(fn))
        row.addWidget(button)
    left.addLayout(row)
    ui.design_dock = dock("MODEL", C.Qt.DockWidgetArea.LeftDockWidgetArea, panel)
    ui.studies = StudyPanel()
    ui.studies.meshRequested.connect(lambda: ui.guard(ui.check_mesh))
    ui.studies.contactsRequested.connect(lambda: ui.guard(ui.show_contacts))
    ui.studies.runRequested.connect(lambda: ui.guard(ui.run))
    ui.studies.stopRequested.connect(ui.stop)
    ui.studies.changed.connect(ui.dirty)
    ui.studies.changed.connect(ui.clear_mesh)
    ui.study_dock = dock("ANALYSIS", C.Qt.DockWidgetArea.RightDockWidgetArea, ui.studies)
    ui.resizeDocks([ui.design_dock, ui.study_dock], [255, 360], C.Qt.Orientation.Horizontal)
    middle = W.QWidget()
    ui.setCentralWidget(middle)
    column = W.QVBoxLayout(middle)
    column.setContentsMargins(0, 4, 0, 0)
    toolbar = W.QHBoxLayout()
    ui.viewport = Viewport()
    ui.viewport.picked.connect(ui.pick)
    for key in ("Iso", "Front", "Top", "Right", "Fit"):
        button = W.QPushButton(key)
        button.clicked.connect(lambda _, k=key: ui.viewport.view(k))
        toolbar.addWidget(button)
    toolbar.addStretch(1)
    ui.field = W.QComboBox()
    ui.field.setMinimumWidth(132)
    ui.field.addItem("Design")
    ui.field.currentIndexChanged.connect(lambda: ui.guard(lambda: ui.refresh(fit=True)))
    toolbar.addWidget(ui.field)
    column.addLayout(toolbar)
    column.addWidget(ui.viewport, 1)
    row = W.QHBoxLayout()
    ui.edges = W.QCheckBox("Edges")
    ui.lines = W.QCheckBox("Streamlines")
    ui.axis = W.QComboBox()
    ui.axis.setMinimumWidth(115)
    ui.axis.addItems(["Full model", "Section X", "Section Y", "Section Z"])
    ui.cut = W.QSlider(C.Qt.Orientation.Horizontal)
    ui.cut.setRange(0, 100)
    ui.cut.setValue(50)
    ui.cut.setTracking(False)
    for w, signal in ((ui.edges, ui.edges.toggled), (ui.lines, ui.lines.toggled),
                      (ui.axis, ui.axis.currentIndexChanged), (ui.cut, ui.cut.valueChanged)):
        row.addWidget(w)
        signal.connect(lambda *_: ui.guard(ui.refresh))
    column.addLayout(row)
    ui.statusBar().showMessage("Drag to orbit   •   Middle drag to pan   •   Wheel to zoom   •   Click to select")
    ui.units = W.QLabel("mm     W     °C     ")
    ui.statusBar().addPermanentWidget(ui.units)


def ft_parts():
    return [name for name in features.PARTS if name != "Imported"]
