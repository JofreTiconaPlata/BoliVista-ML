"""Pruebas de la configuración del proyecto."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_project_name():
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    assert config["project"]["name"] == "vision-residuos-ml"


def test_python_requirement():
    with (ROOT / "pyproject.toml").open("rb") as file:
        config = tomllib.load(file)

    assert config["project"]["requires-python"] == ">=3.14"


def test_python_version():
    version = (ROOT / ".python-version").read_text().strip()
    assert version == "3.14.10"


def test_project_scope():
    scope = (ROOT / "docs/alcance.md").read_text(encoding="utf-8").lower()

    assert "vision por computadora" in scope
    assert "aprendizaje profundo" in scope
    assert "aprendizaje no supervisado" in scope


def test_lockfile():
    assert (ROOT / "uv.lock").is_file()
