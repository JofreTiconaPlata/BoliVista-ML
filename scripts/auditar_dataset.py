"""Auditoria inicial del dataset de clasificacion de residuos."""

import argparse
from collections import Counter
from pathlib import Path

from PIL import Image, UnidentifiedImageError

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp"}


def auditar(raiz: Path) -> int:
    if not raiz.is_dir():
        print(f"ERROR: carpeta inexistente: {raiz}")
        return 1

    categorias = sorted(carpeta for carpeta in raiz.iterdir() if carpeta.is_dir())

    if len(categorias) < 2:
        print("ERROR: se requieren al menos dos categorias")
        return 1

    conteos = Counter()
    errores = []
    dimensiones = Counter()

    for categoria in categorias:
        archivos = sorted(
            archivo
            for archivo in categoria.rglob("*")
            if archivo.is_file() and archivo.suffix.lower() in EXTENSIONES
        )

        for archivo in archivos:
            try:
                with Image.open(archivo) as imagen:
                    imagen.verify()

                with Image.open(archivo) as imagen:
                    dimensiones[imagen.size] += 1

                conteos[categoria.name] += 1

            except (
                OSError,
                ValueError,
                UnidentifiedImageError,
            ) as exc:
                errores.append((str(archivo), str(exc)))

    print("========== CATEGORIAS ==========")
    for categoria in categorias:
        print(f"{categoria.name:15} {conteos[categoria.name]:6}")

    print()
    print("Total valido:", sum(conteos.values()))
    print("Categorias:", len(categorias))
    print("Archivos con errores:", len(errores))

    print()
    print("========== DIMENSIONES MAS COMUNES ==========")
    for dimension, cantidad in dimensiones.most_common(10):
        print(f"{dimension}: {cantidad}")

    if errores:
        print()
        print("========== ERRORES ==========")
        for archivo, error in errores[:30]:
            print(f"{archivo}: {error}")
        return 1

    if any(conteos[categoria.name] == 0 for categoria in categorias):
        print("ERROR: existe alguna categoria vacia")
        return 1

    print()
    print("Auditoria de lectura completada correctamente")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("MachineLearning/standardized_256"),
    )
    args = parser.parse_args()
    return auditar(args.dataset)


if __name__ == "__main__":
    raise SystemExit(main())
