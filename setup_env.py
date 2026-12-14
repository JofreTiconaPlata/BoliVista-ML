"""Script multiplataforma (Windows / Linux) para preparar el entorno virtual de BoliVista-ML."""

from __future__ import annotations

import os
import platform
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_DIR = ROOT / ".venv"
REQ_PATH = ROOT / "requirements.txt"
MODEL_PATH = ROOT / "models" / "cnn" / "bolivista_cnn.keras"


def obtener_python_venv() -> Path:
    """Devuelve la ruta esperada del intérprete dentro de .venv según el sistema operativo."""
    if platform.system() == "Windows":
        return VENV_DIR / "Scripts" / "python.exe"
    return VENV_DIR / "bin" / "python"


def verificar_python_base() -> bool:
    """Comprueba que el Python base sea de 64 bits y versión compatible (3.10 a 3.13)."""
    version = sys.version_info
    bits = struct.calcsize("P") * 8
    print(f"Sistema operativo : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python detectado  : {version.major}.{version.minor}.{version.micro} ({bits}-bit)")

    if bits != 64:
        print("Error: TensorFlow requiere Python de 64 bits.")
        return False

    if (version.major, version.minor) < (3, 10) or (version.major, version.minor) > (3, 13):
        print(
            "Error: se requiere Python entre 3.10 y 3.13 para compatibilidad con TensorFlow "
            f"(detectado {version.major}.{version.minor})."
        )
        return False

    return True


def ejecutar_paso(comando: list[str], descripcion: str, env: dict[str, str] | None = None) -> bool:
    """Ejecuta un comando mostrando su progreso y propagando errores claramente."""
    print(f"\n-> {descripcion}...")
    resultado = subprocess.run(comando, cwd=str(ROOT), env=env, check=False)
    if resultado.returncode != 0:
        print(f"Error durante '{descripcion}' (código de salida: {resultado.returncode}).")
        return False
    return True


def preparar_venv() -> Path | None:
    """Crea .venv si no existe o valida que un .venv existente no esté dañado."""
    python_venv = obtener_python_venv()

    if VENV_DIR.exists():
        if not python_venv.exists():
            print(
                f"Advertencia: existe {VENV_DIR}, pero no se encontró {python_venv}. "
                "El entorno parece dañado. Elimínalo manualmente antes de volver a ejecutar setup_env.py."
            )
            return None

        pip_ok = subprocess.run(
            [str(python_venv), "-m", "pip", "--version"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if pip_ok.returncode != 0:
            print(
                f"Advertencia: el entorno {VENV_DIR} existe pero pip no responde correctamente. "
                "Elimínalo manualmente y vuelve a ejecutar setup_env.py para no sobrescribirlo automáticamente."
            )
            return None

        print(f"Entorno virtual existente verificado: {VENV_DIR}")
        return python_venv

    if not ejecutar_paso([sys.executable, "-m", "venv", str(VENV_DIR)], "Creando entorno virtual .venv"):
        return None

    if not python_venv.exists():
        print(f"Error: se creó {VENV_DIR}, pero no apareció {python_venv}.")
        return None

    return python_venv


def main() -> int:
    if not verificar_python_base():
        return 1

    if not REQ_PATH.exists():
        print(f"Error: no se encontró {REQ_PATH}.")
        return 1

    python_venv = preparar_venv()
    if python_venv is None:
        return 1

    if not ejecutar_paso(
        [str(python_venv), "-m", "pip", "install", "--upgrade", "pip"],
        "Actualizando pip dentro de .venv",
    ):
        return 1

    if not ejecutar_paso(
        [str(python_venv), "-m", "pip", "install", "-r", str(REQ_PATH)],
        "Instalando dependencias desde requirements.txt en .venv",
    ):
        return 1

    if not ejecutar_paso([str(python_venv), "-m", "pip", "check"], "Verificando consistencia con pip check"):
        return 1

    env_tf = os.environ.copy()
    env_tf.setdefault("CUDA_VISIBLE_DEVICES", "-1")
    if not ejecutar_paso(
        [str(python_venv), "-c", "import tensorflow as tf; print('TensorFlow OK:', tf.__version__)"],
        "Comprobando carga de TensorFlow",
        env=env_tf,
    ):
        return 1

    if not MODEL_PATH.exists():
        print(f"Error: falta el modelo entrenado en {MODEL_PATH}.")
        return 1

    print(f"\nModelo verificado : {MODEL_PATH}")
    print("Entorno listo. Inicia la aplicación con:")
    if platform.system() == "Windows":
        print("  python run.py")
    else:
        print("  python3 run.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
