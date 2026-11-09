"""Reconocimiento de residuos con la red propia del proyecto."""

import argparse
import json
import platform
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

from vision_residuos.red import RedResiduos

NOMBRES = {
    "battery": "BATERIA",
    "biological": "ORGANICO",
    "cardboard": "CARTON",
    "clothes": "ROPA",
    "glass": "VIDRIO",
    "metal": "METAL",
    "paper": "PAPEL",
    "plastic": "PLASTICO",
    "shoes": "CALZADO",
    "trash": "BASURA",
}


def cargar_modelo(carpeta):
    reporte = carpeta / "resultados.json"
    pesos = carpeta / "mejor_modelo.pt"

    if not reporte.is_file() or not pesos.is_file():
        raise FileNotFoundError(
            f"Faltan resultados.json o mejor_modelo.pt en {carpeta}"
        )

    datos = json.loads(reporte.read_text(encoding="utf-8"))
    clases = datos["clases"]
    lado = int(datos["lado"])

    modelo = RedResiduos(len(clases))
    estado = torch.load(pesos, map_location="cpu", weights_only=True)
    modelo.load_state_dict(estado, strict=True)
    modelo.eval()

    torch.set_num_threads(min(4, torch.get_num_threads()))
    return modelo, clases, lado


def predecir(modelo, imagen, clases, lado):
    imagen = ImageOps.exif_transpose(imagen).convert("RGB")
    imagen = imagen.resize((lado, lado), Image.Resampling.BILINEAR)

    matriz = np.asarray(imagen, dtype=np.uint8).copy()
    tensor = torch.from_numpy(matriz).permute(2, 0, 1).float().div(255.0).unsqueeze(0)

    with torch.inference_mode():
        logits = modelo(tensor)
        probabilidades = torch.softmax(logits, dim=1)[0]

    valores, indices = torch.topk(probabilidades, k=min(3, len(clases)))

    return [
        (clases[indice.item()], float(valor.item()))
        for valor, indice in zip(valores, indices, strict=True)
    ]


def abrir_camara(indice):
    sistema = platform.system()

    if sistema == "Linux":
        opciones = [cv2.CAP_V4L2, cv2.CAP_ANY]
    elif sistema == "Windows":
        opciones = [
            cv2.CAP_DSHOW,
            cv2.CAP_MSMF,
            cv2.CAP_ANY,
        ]
    else:
        opciones = [cv2.CAP_ANY]

    for backend in opciones:
        camara = cv2.VideoCapture(indice, backend)

        if camara.isOpened():
            camara.set(
                cv2.CAP_PROP_FOURCC,
                cv2.VideoWriter_fourcc(*"MJPG"),
            )
            camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            camara.set(cv2.CAP_PROP_FPS, 30)

            correcto, fotograma = camara.read()
            if correcto and fotograma is not None:
                print(f"Camara operativa: {sistema}, backend={camara.getBackendName()}")
                return camara

        camara.release()

    raise RuntimeError(
        "No se pudo abrir la camara. "
        "Comprueba su conexion, permisos y uso por otras aplicaciones."
    )


def escribir(imagen, texto, x, y, color, escala=0.65):
    cv2.putText(
        imagen,
        texto,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        color,
        2,
        cv2.LINE_AA,
    )


def mostrar_camara(args, modelo, clases, lado):
    camara = abrir_camara(args.camara)
    historial = deque(maxlen=5)
    fallos = 0
    anterior = time.perf_counter()

    try:
        print("Presiona Q o ESC para cerrar")

        while True:
            correcto, frame = camara.read()

            if not correcto or frame is None or frame.size == 0:
                fallos += 1
                if fallos >= 8:
                    raise RuntimeError("La camara dejo de entregar fotogramas")
                time.sleep(0.1)
                continue

            fallos = 0
            alto, ancho = frame.shape[:2]
            dimension = int(min(ancho, alto) * 0.6)

            x1 = (ancho - dimension) // 2
            y1 = (alto - dimension) // 2
            x2 = x1 + dimension
            y2 = y1 + dimension

            region = frame[y1:y2, x1:x2]
            rgb = cv2.cvtColor(region, cv2.COLOR_BGR2RGB)

            inicio = time.perf_counter()
            resultados = predecir(modelo, Image.fromarray(rgb), clases, lado)
            latencia = (time.perf_counter() - inicio) * 1000

            clase, puntuacion = resultados[0]
            historial.append(clase)

            consistente = (
                len(historial) == historial.maxlen and historial.count(clase) >= 4
            )

            ahora = time.perf_counter()
            fps = 1.0 / max(ahora - anterior, 0.000001)
            anterior = ahora

            color = (
                (0, 200, 0)
                if consistente and puntuacion >= args.umbral
                else (0, 165, 255)
            )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

            altura_panel = 190
            cv2.rectangle(
                frame,
                (0, 0),
                (min(ancho, 650), altura_panel),
                (25, 25, 25),
                -1,
            )

            escribir(
                frame,
                "MODELO PROPIO - DIAGNOSTICO",
                15,
                28,
                (255, 255, 255),
            )

            for posicion, (nombre, valor) in enumerate(resultados):
                nombre = NOMBRES.get(nombre, nombre.upper())
                escribir(
                    frame,
                    f"{posicion + 1}. {nombre}: {valor * 100:.1f}%",
                    15,
                    62 + posicion * 35,
                    (100, 255, 100) if posicion == 0 else (220, 220, 220),
                )

            escribir(
                frame,
                f"FPS: {fps:.1f} | Inferencia: {latencia:.0f} ms",
                15,
                174,
                (255, 255, 255),
                0.5,
            )

            estado = (
                "PREDICCION ESTABLE - NO VALIDADA"
                if consistente and puntuacion >= args.umbral
                else "PREDICCION INCIERTA"
            )
            escribir(
                frame,
                estado,
                15,
                alto - 25,
                color,
                0.65,
            )

            cv2.imshow("Vision de residuos", frame)

            tecla = cv2.waitKey(1) & 0xFF
            if tecla in (ord("q"), ord("Q"), 27):
                break

    finally:
        camara.release()
        cv2.destroyAllWindows()
        print("Camara liberada")


def mostrar_imagen(args, modelo, clases, lado):
    with Image.open(args.imagen) as imagen:
        resultados = predecir(modelo, imagen, clases, lado)

    print(f"Imagen: {args.imagen}")
    for posicion, (clase, valor) in enumerate(resultados, 1):
        print(f"{posicion}. {NOMBRES.get(clase, clase)}: {valor * 100:.2f}%")
    print("Puntuaciones no calibradas; resultado provisional.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--modelo",
        type=Path,
        default=Path("checkpoints/experimento_10pct"),
    )

    origen = parser.add_mutually_exclusive_group(required=True)
    origen.add_argument("--camara", type=int)
    origen.add_argument("--imagen", type=Path)

    parser.add_argument("--umbral", type=float, default=0.40)
    args = parser.parse_args()

    if not 0 < args.umbral <= 1:
        parser.error("El umbral debe estar entre 0 y 1")
    if args.camara is not None and args.camara < 0:
        parser.error("Indice de camara invalido")

    modelo, clases, lado = cargar_modelo(args.modelo)

    if args.imagen is not None:
        mostrar_imagen(args, modelo, clases, lado)
    else:
        mostrar_camara(args, modelo, clases, lado)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupcion solicitada")
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
