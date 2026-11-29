"""Phase 6 must rewrite opencv-python's files after removing the other OpenCV variants.

The variants share the cv2/ folder. Uninstalling opencv-python-headless deletes opencv-python's
files too while its install record stays, so a plain `pip install opencv-python==X` is skipped as
already satisfied and cv2 is left without INTER_AREA / __version__ (seen on Step 2 over an
existing venv).
"""
from sd_installer import installer as installer_mod
from sd_installer.installer import MANUAL_PINS, Installer


def test_opencv_is_force_reinstalled_after_variants_are_removed(monkeypatch, tmp_path):
    order = []
    monkeypatch.setattr(installer_mod.subprocess, "run", lambda cmd, **kw: order.append(("uninstall", cmd)))
    inst = Installer(str(tmp_path), "cu128")
    monkeypatch.setattr(inst, "_run_pip", lambda args, **kw: order.append(("pip", args)))
    monkeypatch.setattr(inst, "_report_progress", lambda *a, **k: None)

    inst.phase6_conflict_prone()

    assert order[0][0] == "uninstall" and "opencv-python-headless" in order[0][1]
    kind, args = order[1]
    assert kind == "pip"
    assert f"opencv-python=={MANUAL_PINS['opencv-python']}" in args
    assert "--force-reinstall" in args and "--no-deps" in args
