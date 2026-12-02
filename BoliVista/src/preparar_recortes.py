
import json
import cv2
from pathlib import Path
from src.config import RAW_DATA_DIR, PROCESSED_DATA_DIR

# ==========================================
# CONFIGURACION DE BOliVISTA
# ==========================================

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "dataset" / "roboflow" / "bolivianMoneyDetector.v1i.coco"
SALIDA = PROCESSED_DATA_DIR

CLASES = {
    1: "10_bs",
    2: "100_bs",
    3: "20_bs",
    4: "200_bs",
    5: "50_bs"
}

CONJUNTOS = ["train", "valid", "test"]

# ==========================================
# PROCESAMIENTO DEL DATASET
# ==========================================

def procesar_conjunto(conjunto):

    print("\n" + "=" * 50)
    print("PROCESANDO:", conjunto.upper())
    print("=" * 50)

    carpeta_origen = BASE / conjunto
    archivo_json = carpeta_origen / "_annotations.coco.json"

    if not archivo_json.exists():
        print("No se encontro:", archivo_json)
        return

    with open(archivo_json, "r", encoding="utf-8") as archivo:
        datos = json.load(archivo)

    imagenes = {
        imagen["id"]: imagen
        for imagen in datos["images"]
    }

    conteo = {nombre: 0 for nombre in CLASES.values()}

    for anotacion in datos["annotations"]:

        categoria_id = anotacion["category_id"]

        # Ignorar la categoria general bank-notes
        if categoria_id not in CLASES:
            continue

        nombre_clase = CLASES[categoria_id]

        imagen_info = imagenes.get(anotacion["image_id"])

        if imagen_info is None:
            continue

        ruta_imagen = carpeta_origen / imagen_info["file_name"]

        if not ruta_imagen.exists():
            print("Imagen no encontrada:", ruta_imagen)
            continue

        imagen = cv2.imread(str(ruta_imagen))

        if imagen is None:
            continue

        # Coordenadas COCO: x, y, ancho, alto
        x, y, ancho, alto = anotacion["bbox"]

        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(imagen.shape[1], int(x + ancho))
        y2 = min(imagen.shape[0], int(y + alto))

        if x2 <= x1 or y2 <= y1:
            continue

        # Recortar el billete
        recorte = imagen[y1:y2, x1:x2]

        if recorte.size == 0:
            continue

        # Crear carpeta de destino
        carpeta_destino = (
            SALIDA / conjunto / nombre_clase
        )

        carpeta_destino.mkdir(
            parents=True,
            exist_ok=True
        )

        nombre_archivo = (
            f"{ruta_imagen.stem}_anotacion_"
            f"{anotacion['id']}.jpg"
        )

        ruta_salida = carpeta_destino / nombre_archivo

        guardado = cv2.imwrite(str(ruta_salida), recorte)

        if guardado:
            conteo[nombre_clase] += 1

    # Mostrar resultados
    print("\nBILLETES EXTRAIDOS:")

    for clase, cantidad in conteo.items():
        print(f"{clase}: {cantidad}")

    print("TOTAL:", sum(conteo.values()))


# ==========================================
# EJECUTAR TODO
# ==========================================

if __name__ == "__main__":

    for conjunto in CONJUNTOS:
        procesar_conjunto(conjunto)

    print("\nPROCESAMIENTO FINALIZADO")
    print("Revisa la carpeta:", SALIDA)
