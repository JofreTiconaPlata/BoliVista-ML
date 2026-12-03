from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import KMeans


def _cargar_imagen_bgr(fuente: str | Path | np.ndarray, es_rgb: bool = False) -> np.ndarray:
    """Carga una imagen como arreglo BGR uint8 desde ruta o arreglo NumPy."""
    if isinstance(fuente, (str, Path)):
        imagen = cv2.imread(str(fuente))
        if imagen is None:
            raise FileNotFoundError(f"No se pudo abrir: {fuente}")
        return imagen

    if isinstance(fuente, np.ndarray):
        if fuente.ndim != 3 or fuente.shape[2] != 3 or fuente.size == 0:
            raise ValueError("Se esperaba una imagen NumPy de forma (H, W, 3) no vacía.")
        imagen = np.clip(fuente, 0, 255).astype(np.uint8) if fuente.dtype != np.uint8 else fuente
        if es_rgb:
            return cv2.cvtColor(imagen, cv2.COLOR_RGB2BGR)
        return imagen

    raise TypeError(f"Tipo de entrada no soportado para K-Means: {type(fuente).__name__}")


def agrupar_colores(
    fuente: str | Path | np.ndarray,
    k: int = 3,
    max_muestras: int = 10000,
    es_rgb: bool = False,
):
    """Agrupa los píxeles de una imagen en espacio CIELAB usando K-Means."""
    imagen_bgr = _cargar_imagen_bgr(fuente, es_rgb=es_rgb)

    # K-Means agrupa píxeles por color; no asigna por sí solo una denominación.
    reducido_bgr = cv2.resize(imagen_bgr, (160, 160), interpolation=cv2.INTER_AREA)
    pixeles = cv2.cvtColor(reducido_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(pixeles), size=min(max_muestras, len(pixeles)), replace=False)
    muestras = pixeles[indices]

    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas = modelo.fit_predict(muestras)
    return modelo, etiquetas, reducido_bgr


def crear_mapa_segmentacion(
    fuente: str | Path | np.ndarray,
    k: int = 3,
    es_rgb: bool = False,
):
    """Segmenta la imagen en k colores CIELAB y devuelve (segmentada_rgb, paleta)."""
    modelo, _, reducido_bgr = agrupar_colores(fuente, k=k, es_rgb=es_rgb)
    lab = cv2.cvtColor(reducido_bgr, cv2.COLOR_BGR2LAB)
    pixeles = lab.reshape(-1, 3)
    etiquetas = modelo.predict(pixeles)
    mapa = etiquetas.reshape(reducido_bgr.shape[:2])

    centros_lab_u8 = np.clip(modelo.cluster_centers_, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    centros_rgb = cv2.cvtColor(centros_lab_u8, cv2.COLOR_LAB2RGB).reshape(-1, 3)
    segmentada_rgb = centros_rgb[mapa]

    conteos = np.bincount(etiquetas, minlength=k)
    total_pixeles = float(len(etiquetas)) if len(etiquetas) > 0 else 1.0

    paleta = []
    for idx in range(k):
        r, g, b = (int(centros_rgb[idx, 0]), int(centros_rgb[idx, 1]), int(centros_rgb[idx, 2]))
        porcentaje = round(float(conteos[idx] / total_pixeles * 100.0), 1)
        paleta.append(
            {
                "rgb": (r, g, b),
                "hex": f"#{r:02x}{g:02x}{b:02x}",
                "porcentaje": porcentaje,
            }
        )

    paleta.sort(key=lambda item: item["porcentaje"], reverse=True)
    return segmentada_rgb, paleta


if __name__ == "__main__":
    print("Módulo K-Means listo. Uso: crear_mapa_segmentacion('ruta/a/imagen.jpg').")
