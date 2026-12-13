"""Unsaved-work and file handling in the app. Skipped where there is no display."""
import tkinter as tk

import pytest

pytest.importorskip("matplotlib")
from thermalsim import gui, model2d  # noqa: E402
from thermalsim.model2d import Model2D, Rect  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    errors = []
    monkeypatch.setattr(gui.messagebox, "showerror", lambda *a: errors.append(a[1]))
    monkeypatch.setattr(gui.messagebox, "askyesnocancel", lambda *a: False)
    try:
        window = gui.App()
    except tk.TclError:
        pytest.skip("no display")
    window.withdraw()
    yield window
    window.destroy()


def test_edits_count_as_unsaved_work(app, tmp_path):
    assert not app.dirty
    app.designer.model.rects.append(Rect("a", 0, 0, 1, 1))
    assert app.dirty
    app.path = tmp_path / "w.tsim"
    app.save()
    assert not app.dirty
    app.ambient.set("40")
    assert app.dirty


def test_open_replaces_the_package_and_bad_files_change_nothing(app, tmp_path):
    app.library.selection_set("QFN")
    app.update()
    app.path = tmp_path / "qfn.tsim"
    app.save()
    app.new_file()
    assert app.package.kind == "FCBGA" and app.path is None
    app.load(tmp_path / "qfn.tsim")
    assert app.package.kind == "QFN" and not app.dirty
    (tmp_path / "bad.tsim").write_text("nope")
    with pytest.raises(ValueError):
        app.load(tmp_path / "bad.tsim")
    assert app.package.kind == "QFN" and app.path == tmp_path / "qfn.tsim"


def test_2d_names_must_be_unique():
    with pytest.raises(ValueError, match="unique"):
        model2d.solve(Model2D([Rect("a", 0, 0, 1, 1), Rect("a", 0, 1, 1, 1)]))
