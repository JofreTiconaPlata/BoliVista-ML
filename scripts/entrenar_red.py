"""Entrenamiento reproducible de la red propia de residuos."""

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader, Dataset

from vision_residuos.red import RedResiduos

EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp"}


class ImagenesResiduos(Dataset):
    def __init__(self, muestras, lado):
        self.muestras = muestras
        self.lado = lado

    def __len__(self):
        return len(self.muestras)

    def __getitem__(self, indice):
        ruta, etiqueta = self.muestras[indice]

        with Image.open(ruta) as imagen:
            imagen = ImageOps.exif_transpose(imagen)
            imagen = imagen.convert("RGB")
            imagen = imagen.resize(
                (self.lado, self.lado),
                Image.Resampling.BILINEAR,
            )
            arreglo = np.array(imagen, dtype=np.uint8, copy=True)

        tensor = (
            torch.from_numpy(arreglo)
            .permute(2, 0, 1)
            .to(dtype=torch.float32)
            .div_(255.0)
        )
        return tensor, etiqueta


def crear_particiones(raiz, semilla, maximo, fraccion=1.0):
    carpetas = sorted(ruta for ruta in raiz.iterdir() if ruta.is_dir())
    clases = [ruta.name for ruta in carpetas]

    if len(clases) < 2:
        raise ValueError("Se requieren al menos dos categorias")

    registros = defaultdict(list)
    propietarios = {}

    for etiqueta, carpeta in enumerate(carpetas):
        archivos = sorted(
            ruta
            for ruta in carpeta.rglob("*")
            if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES
        )

        for ruta in archivos:
            huella = hashlib.sha256(ruta.read_bytes()).hexdigest()

            anterior = propietarios.get(huella)
            if anterior is not None and anterior != etiqueta:
                raise ValueError(f"Imagen identica en categorias diferentes: {ruta}")

            propietarios[huella] = etiqueta
            registros[etiqueta].append((huella, ruta))

    generador = random.Random(semilla)
    particiones = {
        "train": [],
        "val": [],
        "test": [],
    }

    for etiqueta in range(len(clases)):
        unicos = {}

        for huella, ruta in registros[etiqueta]:
            unicos.setdefault(huella, ruta)

        elementos = list(unicos.items())
        generador.shuffle(elementos)

        if maximo is not None:
            elementos = elementos[:maximo]
        elif fraccion < 1.0:
            import math

            elementos = elementos[: math.ceil(len(elementos) * fraccion)]

        cantidad = len(elementos)
        if cantidad < 7:
            raise ValueError(f"Datos insuficientes: {clases[etiqueta]}")

        n_train = int(cantidad * 0.70)
        n_val = int(cantidad * 0.15)

        grupos = (
            ("train", elementos[:n_train]),
            ("val", elementos[n_train : n_train + n_val]),
            ("test", elementos[n_train + n_val :]),
        )

        for nombre, subconjunto in grupos:
            particiones[nombre].extend((ruta, etiqueta) for _, ruta in subconjunto)

    return clases, particiones


def evaluar(modelo, cargador, criterio, clases, dispositivo):
    modelo.eval()
    total_perdida = 0.0
    correctos = 0
    total = 0
    matriz = np.zeros(
        (len(clases), len(clases)),
        dtype=np.int64,
    )

    with torch.inference_mode():
        for imagenes, etiquetas in cargador:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)
            predicciones = salidas.argmax(dim=1)

            cantidad = len(etiquetas)
            total_perdida += perdida.item() * cantidad
            correctos += (predicciones == etiquetas).sum().item()
            total += cantidad

            for real, predicha in zip(
                etiquetas.tolist(),
                predicciones.tolist(),
                strict=True,
            ):
                matriz[real, predicha] += 1

    f1_clases = []
    for indice in range(len(clases)):
        tp = matriz[indice, indice]
        fp = matriz[:, indice].sum() - tp
        fn = matriz[indice, :].sum() - tp
        denominador = 2 * tp + fp + fn
        f1_clases.append(float(2 * tp / denominador) if denominador else 0.0)

    return {
        "perdida": total_perdida / total,
        "exactitud": correctos / total,
        "f1_macro": float(np.mean(f1_clases)),
        "matriz_confusion": matriz.tolist(),
    }


def entrenar(args):
    random.seed(args.semilla)
    np.random.seed(args.semilla)
    torch.manual_seed(args.semilla)
    torch.set_num_threads(min(8, torch.get_num_threads()))

    clases, particiones = crear_particiones(
        args.dataset,
        args.semilla,
        args.maximo_por_clase,
        args.fraccion,
    )

    print("Categorias:", clases, flush=True)
    for nombre, muestras in particiones.items():
        print(
            f"{nombre}: {len(muestras)} imagenes",
            flush=True,
        )

    cargadores = {
        nombre: DataLoader(
            ImagenesResiduos(muestras, args.lado),
            batch_size=args.lote,
            shuffle=(nombre == "train"),
            num_workers=0,
        )
        for nombre, muestras in particiones.items()
    }

    if args.device == "auto":
        nombre_dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        nombre_dispositivo = args.device

    if nombre_dispositivo == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitado, pero PyTorch no detecta una GPU")

    dispositivo = torch.device(nombre_dispositivo)
    print(f"Dispositivo de entrenamiento: {dispositivo}", flush=True)

    if dispositivo.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    modelo = RedResiduos(numero_clases=len(clases)).to(dispositivo)
    criterio = nn.CrossEntropyLoss()
    optimizador = torch.optim.AdamW(
        modelo.parameters(),
        lr=args.tasa,
    )

    args.salida.mkdir(parents=True, exist_ok=True)
    mejor_f1 = -1.0
    historial = []

    for epoca in range(1, args.epocas + 1):
        modelo.train()
        perdida_acumulada = 0.0
        procesadas = 0

        for imagenes, etiquetas in cargadores["train"]:
            imagenes = imagenes.to(dispositivo)
            etiquetas = etiquetas.to(dispositivo)
            optimizador.zero_grad(set_to_none=True)

            salidas = modelo(imagenes)
            perdida = criterio(salidas, etiquetas)

            perdida.backward()
            optimizador.step()

            cantidad = len(etiquetas)
            perdida_acumulada += perdida.item() * cantidad
            procesadas += cantidad

        validacion = evaluar(
            modelo,
            cargadores["val"],
            criterio,
            clases,
            dispositivo,
        )

        fila = {
            "epoca": epoca,
            "perdida_entrenamiento": (perdida_acumulada / procesadas),
            "perdida_validacion": validacion["perdida"],
            "exactitud_validacion": validacion["exactitud"],
            "f1_macro_validacion": validacion["f1_macro"],
        }
        historial.append(fila)

        print(
            f"Epoca {epoca}/{args.epocas}: "
            f"loss={fila['perdida_entrenamiento']:.4f} "
            f"val_loss={fila['perdida_validacion']:.4f} "
            f"val_acc={fila['exactitud_validacion']:.4f} "
            f"val_f1={fila['f1_macro_validacion']:.4f}",
            flush=True,
        )

        if validacion["f1_macro"] > mejor_f1:
            mejor_f1 = validacion["f1_macro"]

            torch.save(
                modelo.state_dict(),
                args.salida / "mejor_modelo.pt",
            )

    with (args.salida / "historial.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as archivo:
        escritor = csv.DictWriter(
            archivo,
            fieldnames=list(historial[0]),
        )
        escritor.writeheader()
        escritor.writerows(historial)

    modelo.load_state_dict(
        torch.load(
            args.salida / "mejor_modelo.pt",
            map_location="cpu",
            weights_only=True,
        )
    )

    prueba = evaluar(
        modelo,
        cargadores["test"],
        criterio,
        clases,
        dispositivo,
    )

    informe = {
        "arquitectura": "RedResiduos",
        "dispositivo": str(dispositivo),
        "pytorch": torch.__version__,
        "clases": clases,
        "lado": args.lado,
        "semilla": args.semilla,
        "epocas": args.epocas,
        "maximo_por_clase": args.maximo_por_clase,
        "particiones": {
            nombre: len(muestras) for nombre, muestras in particiones.items()
        },
        "mejor_f1_validacion": mejor_f1,
        "prueba": prueba,
    }

    (args.salida / "resultados.json").write_text(
        json.dumps(informe, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("========== EVALUACION FINAL ==========")
    print(json.dumps(prueba, indent=2))
    print("Pesos guardados:", args.salida / "mejor_modelo.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("MachineLearning/standardized_256"),
    )
    parser.add_argument(
        "--salida",
        type=Path,
        default=Path("checkpoints/primer_entrenamiento"),
    )
    parser.add_argument("--epocas", type=int, default=15)
    parser.add_argument("--lote", type=int, default=32)
    parser.add_argument("--lado", type=int, default=128)
    parser.add_argument("--tasa", type=float, default=0.001)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--maximo-por-clase", type=int)
    parser.add_argument("--fraccion", type=float, default=1.0)

    args = parser.parse_args()

    if (
        args.epocas < 1
        or args.lote < 1
        or args.lado < 16
        or args.lado % 8 != 0
        or args.tasa <= 0
        or not 0 < args.fraccion <= 1
        or (args.maximo_por_clase is not None and args.fraccion != 1.0)
        or (args.maximo_por_clase is not None and args.maximo_por_clase < 7)
    ):
        parser.error("Parametros de entrenamiento invalidos")

    if not args.dataset.is_dir():
        parser.error("La carpeta del dataset no existe")

    entrenar(args)


if __name__ == "__main__":
    main()
