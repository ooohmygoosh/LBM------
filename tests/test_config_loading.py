from pathlib import Path

import pytest

from config_models import SimulationCase
from run_case import load_case


def test_load_case_success() -> None:
    case = load_case("cases/cylinder_amr_case.py")
    assert isinstance(case, SimulationCase)


def test_load_case_missing_file() -> None:
    with pytest.raises(FileNotFoundError, match="case file does not exist"):
        load_case("cases/does_not_exist.py")


def test_load_case_missing_case_object(tmp_path: Path) -> None:
    path = tmp_path / "bad_case.py"
    path.write_text("VALUE = 1\n", encoding="utf-8")
    with pytest.raises(AttributeError, match="must expose CASE"):
        load_case(str(path))
