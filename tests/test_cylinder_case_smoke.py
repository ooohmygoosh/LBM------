import subprocess
import sys


def test_cylinder_case_headless_smoke(tmp_path) -> None:
    out = tmp_path / "cylinder_open.png"
    cmd = [
        sys.executable,
        "run_case.py",
        "--case",
        "cases/cylinder_amr_case.py",
        "--headless",
        "--steps",
        "5",
        "--save-final",
        str(out),
    ]
    completed = subprocess.run(cmd, check=True, capture_output=True, text=True)
    assert "[done]" in completed.stdout
    assert "regrid" in completed.stdout
    assert out.exists()
    assert (tmp_path / "cylinder_open_mesh.png").exists()
