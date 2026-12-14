"""ThermalSim Studio. The Qt dependency is only loaded on desktop startup."""


def main():
    import sys
    from pathlib import Path

    from PySide6.QtWidgets import QApplication
    from thermalsim.studio.window import Studio

    app = QApplication(sys.argv)
    app.setApplicationName("ThermalSim")
    app.setStyle("Fusion")
    window = Studio()
    window.showMaximized()
    if len(sys.argv) > 1:
        window.guard(lambda: window.open_path(Path(sys.argv[1])))
    else:
        window.guard(window.recovery.restore)
    return app.exec()
