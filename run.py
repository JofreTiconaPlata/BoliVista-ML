"""Lanzador multiplataforma (Windows / Linux) para ejecutar BoliVista-ML en un solo comando."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP_PATH = ROOT / "app" / "interfaz.py"
MODEL_PATH = ROOT / "models" / "cnn" / "bolivista_cnn.keras"

DEPENDENCIAS_REQUERIDAS = (
    "streamlit",
    "tensorflow",
    "plotly",
    "cv2",
    "sklearn",
    "streamlit_webrtc",
    "av",
    "pyttsx3",
    "PIL",
    "pandas",
    "numpy",
)


def resolver_python() -> Path:
    """Devuelve el intérprete del entorno activo o busca .venv/venv en el proyecto."""
    en_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if en_venv:
        return Path(sys.executable)

    candidatos = (
        ROOT / ".venv" / "Scripts" / "python.exe",
        ROOT / ".venv" / "bin" / "python",
        ROOT / "venv" / "Scripts" / "python.exe",
        ROOT / "venv" / "bin" / "python",
    )
    for ruta in candidatos:
        if ruta.exists():
            return ruta
    return Path(sys.executable)


def verificar_dependencias(python_exe: Path) -> list[str]:
    """Comprueba qué módulos requeridos faltan en el intérprete seleccionado."""
    codigo = (
        "import importlib.util, sys; "
        f"mods = {list(DEPENDENCIAS_REQUERIDAS)!r}; "
        "faltantes = [m for m in mods if importlib.util.find_spec(m) is None]; "
        "print(','.join(faltantes))"
    )
    resultado = subprocess.run(
        [str(python_exe), "-c", codigo],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if resultado.returncode != 0:
        return list(DEPENDENCIAS_REQUERIDAS)
    salida = resultado.stdout.strip()
    return [m for m in salida.split(",") if m] if salida else []


def main() -> int:
    parser = argparse.ArgumentParser(description="Inicia BoliVista-ML en Windows o Linux.")
    parser.add_argument("--port", type=int, default=8501, help="Puerto de Streamlit (por defecto: 8501).")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verifica entorno, modelo y dependencias sin abrir el servidor web.",
    )
    args = parser.parse_args()

    if not APP_PATH.exists():
        print(f"Error: no se encontró {APP_PATH}")
        return 1

    if not MODEL_PATH.exists():
        print(f"Error: no se encontró el modelo entrenado en {MODEL_PATH}")
        print("Ejecuta primero: python -m src.entrenamiento")
        return 1

    python_exe = resolver_python()
    faltantes = verificar_dependencias(python_exe)
    if faltantes:
        print(f"Faltan dependencias en {python_exe}: {', '.join(faltantes)}")
        print("Instálalas con: pip install -r requirements.txt")
        return 1

    print(f"Python     : {python_exe}")
    print(f"Modelo     : {MODEL_PATH}")
    print(f"Aplicación : http://localhost:{args.port}")

    if args.check:
        print("Verificación completada correctamente.")
        return 0

    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ROOT}{os.pathsep}{pythonpath}" if pythonpath else str(ROOT)

    comando = [
        str(python_exe),
        "-m",
        "streamlit",
        "run",
        str(APP_PATH),
        "--server.port",
        str(args.port),
    ]
    try:
        return subprocess.call(comando, cwd=str(ROOT), env=env)
    except KeyboardInterrupt:
        print("\nAplicación detenida por el usuario.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
