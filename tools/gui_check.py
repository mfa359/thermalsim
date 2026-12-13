"""Drive the GUI end to end and capture only its own window."""
import sys
import time
from pathlib import Path

from PIL import ImageGrab

from thermalsim import catalog, gui

def main():

    errors = []
    gui.messagebox.showerror = lambda *a: errors.append(a[1])
    gui.messagebox.askyesnocancel = lambda *a: False
    app = gui.App()
    app.geometry("1400x860+10+10")
    app.attributes("-topmost", True)
    out = sys.argv[1]


    def pump(seconds=0.6):
        end = time.time() + seconds
        while time.time() < end or getattr(app, "busy", False):
            app.update()
            time.sleep(0.02)


    def shot(name):
        pump()
        x, y = app.winfo_rootx(), app.winfo_rooty()
        ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height())).save(f"{out}/{name}.png")


    pump()
    for key, entry in catalog.CATALOG.items():
        for preset in entry.presets or [""]:
            app.library.selection_set(key)
            pump(0.05)
            app.preset.set(preset)
            app.guarded(app._load_parameters)
            app.guarded(app.build_package)
            assert app.package is not None and app.package.power > 0, key
    print("built all packages, errors:", errors)

    app.library.selection_set("2.5D")
    pump(0.3)
    shot("1_package")
    app.views.select(1)
    pump(1.0)
    app.package_cut.set(0.5)
    app.guarded(app.show_package_3d)
    shot("1b_package3d")
    app.views.select(0)
    app.die_tree.selection_set("0")
    pump(0.1)
    app.die_vars["power"].set("150")
    app.guarded(app._apply_die)
    print("die edit -> package power", app.package.power)
    app.tabs.select(1)
    app.category.set("TIM")
    app._fill_materials()
    shot("2_materials")
    app.library.selection_set("QFN")
    pump(0.3)
    app.tabs.select(2)
    shot("3_analyse")
    app.guarded(app.run_map)
    pump()
    shot("4_map")
    app.axis.set("z")
    app.guarded(app._move_slice)
    app.arrows.set(True)
    app.guarded(app._redraw_slice)
    shot("4b_side_flux")
    app.result_views.select(1)
    pump(1.2)
    app.result_cut.set(0.5)
    app.show_cells.set(True)
    app.guarded(lambda: app.show_result_3d(keep=True))
    shot("4c_result3d")
    app.result_views.select(0)
    app.arrows.set(False)
    app.guarded(app.run_metrics)
    pump()
    shot("5_metrics")
    app.guarded(app.run_zth)
    pump()
    shot("6_zth")
    app.tabs.select(4)
    from thermalsim import cad

    app.bodies = [{"body": cad.box(20, 20, 3), "material": "copper", "power": 0.0},
                  {"body": cad.box(8, 8, 1, at=(6, 6, 3)), "material": "silicon", "power": 0.0}]
    app._fill_bodies()
    app.body_tree.selection_set("1")
    app.body_power.set("5")
    app.guarded(app.apply_body)
    shot("7_import")
    app.cooling.set("Bottom face held at ambient")
    app.guarded(app.solve_model)
    pump()
    shot("8_import_solved")
    notes = []
    gui.messagebox.showinfo = lambda *a: notes.append(a[1])
    sample = Path(__file__).resolve().parents[1] / "tests" / "data" / "mini_v7.kicad_pcb"
    gui.filedialog.askopenfilename = lambda **k: str(sample)
    app.guarded(app.open_kicad)
    app.body_tree.selection_set("1")
    app.body_power.set("0.25")
    app.guarded(app.apply_body)
    shot("8b_kicad")
    app.cooling.set("Still air")
    app.guarded(app.solve_model)
    pump()
    print("kicad board solved:", app.project.result.converged, "| notes:", notes)
    shot("8c_kicad_solved")
    # CFD on the KiCad board: live residuals, air speed and pressure views, streamlines
    from thermalsim.flowpanel import MODEL

    app.tabs.select(2)
    app.airflow.source.set(MODEL)
    app.project.result = None
    shot("11a_cfd_setup")
    app.guarded(app.airflow.run)
    pump()
    print("cfd on model:", app.project.result.converged, app.airflow.state_text.cget("text"))
    shot("11b_cfd_temperature")
    app.quantity.set("Air speed")
    app.guarded(app._redraw_slice)
    shot("11c_cfd_speed")
    app.quantity.set("Pressure")
    app.guarded(app._redraw_slice)
    shot("11d_cfd_pressure")
    app.quantity.set("Temperature")
    app.result_views.select(1)
    pump(1.5)
    app.guarded(app.show_result_3d)
    shot("11e_cfd_streamlines")
    app.result_views.select(0)
    app.tabs.select(2)
    shot("11f_cfd_residuals")
    # CFD on a package in forced air
    from thermalsim.flowpanel import FORCED, PACKAGE

    app.library.selection_set("QFN")
    pump(0.3)
    app.tabs.select(2)
    app.airflow.source.set(PACKAGE)
    app.airflow.cooling.set(FORCED)
    app.guarded(app.airflow.run)
    pump()
    print("cfd on package:", app.project.result.converged, app.airflow.state_text.cget("text"))
    shot("12_cfd_package_forced")
    # CFD: transient, fan box, k-epsilon
    from thermalsim.flowpanel import FANNED

    app.airflow.cooling.set(FANNED)
    app.airflow.turbulence.set("k-epsilon")
    app.airflow.accuracy.set("Second order")
    app.airflow.duration.set("20")
    app.guarded(app.airflow.run)
    pump()
    print("cfd fan transient:", app.project.result.converged, app.project.result.times[-1])
    app.tabs.select(2)
    shot("13_cfd_controls")
    app.tabs.select(3)
    shot("14_cfd_fan_transient")
    # 2D: build from a package, solve, then save everything and reopen it
    app.library.selection_set("FCBGA")
    pump(0.4)
    app.tabs.select(4)
    pump(0.3)
    app.guarded(app.designer.from_package)
    app.guarded(app.designer.solve)
    shot("9_designer")
    app.path = Path(out) / "work.tsim"
    app.guarded(app.save)
    before = (app.report.get("1.0", "end"), float(app.project.result.temperature[app.project.result.temperature == app.project.result.temperature].max()))
    app.guarded(app.new_file)
    pump(0.4)
    assert app.project is None and not app.designer.model.rects
    app.guarded(lambda: app.load(Path(out) / "work.tsim"))
    pump(0.6)
    after = (app.report.get("1.0", "end"), float(app.project.result.temperature[app.project.result.temperature == app.project.result.temperature].max()))
    print("reload matches:", before == after, "| 2D restored:", len(app.designer.model.rects), "rects, solved:", app.designer.result is not None)
    shot("10_reopened")
    print("errors:", errors)
    app.destroy()


if __name__ == "__main__":
    main()

