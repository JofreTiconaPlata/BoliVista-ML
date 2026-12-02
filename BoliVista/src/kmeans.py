from pathlib import Path
import cv2
import numpy as np
from sklearn.cluster import KMeans

def agrupar_colores(ruta_imagen: str, k: int = 3, max_muestras: int = 10000):
    imagen = cv2.imread(ruta_imagen)
    if imagen is None:
        raise FileNotFoundError(f"No se pudo abrir: {ruta_imagen}")

    # K-Means agrupa píxeles por color; no asigna por sí solo una denominación.
    reducido = cv2.resize(imagen, (160, 160))
    pixeles = cv2.cvtColor(reducido, cv2.COLOR_BGR2LAB).reshape(-1, 3)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(pixeles), size=min(max_muestras, len(pixeles)), replace=False)
    muestras = pixeles[indices]

    modelo = KMeans(n_clusters=k, random_state=42, n_init=10)
    etiquetas = modelo.fit_predict(muestras)
    return modelo, etiquetas, reducido


def crear_mapa_segmentacion(ruta_imagen: str, k: int = 3):
    modelo, _, reducido = agrupar_colores(ruta_imagen, k=k)
    lab = cv2.cvtColor(reducido, cv2.COLOR_BGR2LAB)
    pixeles = lab.reshape(-1, 3)
    etiquetas = modelo.predict(pixeles)
    mapa = etiquetas.reshape(reducido.shape[:2])
    return reducido, mapa, modelo.cluster_centers_

if __name__ == "__main__":
    print("Módulo K-Means listo. Uso: agrupar_colores('ruta/a/imagen.jpg').")
