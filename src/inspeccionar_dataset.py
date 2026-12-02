
import json
from pathlib import Path
from collections import defaultdict
from src.config import ROOT_DIR

# Ubicación del dataset
BASE = ROOT_DIR / "dataset" / "roboflow" / "bolivianMoneyDetector.v1i.coco"

conjuntos = ["train", "valid", "test"]

for conjunto in conjuntos:

    archivo = BASE / conjunto / "_annotations.coco.json"

    print("\n" + "=" * 50)
    print(f"ANALISIS: {conjunto.upper()}")
    print("=" * 50)

    if not archivo.exists():
        print("No se encontró:", archivo)
        continue

    with open(archivo, "r", encoding="utf-8") as f:
        datos = json.load(f)

    categorias = {
        c["id"]: c["name"]
        for c in datos["categories"]
    }

    conteo = defaultdict(int)
    imagenes_por_clase = defaultdict(set)

    for anotacion in datos["annotations"]:
        clase = categorias.get(
            anotacion["category_id"],
            "desconocida"
        )

        conteo[clase] += 1
        imagenes_por_clase[clase].add(
            anotacion["image_id"]
        )

    print("Total de imágenes:", len(datos["images"]))
    print("Total de anotaciones:", len(datos["annotations"]))

    print("\nDISTRIBUCION POR CATEGORIA:")

    for clase in categorias.values():
        print(
            f"{clase:15} | "
            f"Anotaciones: {conteo[clase]:4} | "
            f"Imágenes: {len(imagenes_por_clase[clase]):4}"
        )

print("\nANALISIS FINALIZADO")
