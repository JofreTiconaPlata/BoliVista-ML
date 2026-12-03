import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import math
import threading
import time

import av
import cv2
import numpy as np
from streamlit_webrtc import VideoProcessorBase

from src.config import CLASS_NAMES, IMAGE_SIZE

ETIQUETAS_CORTAS = {
    "10_bs": "Bs. 10",
    "20_bs": "Bs. 20",
    "50_bs": "Bs. 50",
    "100_bs": "Bs. 100",
    "200_bs": "Bs. 200",
}

COLORES_HUD_BGR = {
    "10_bs": (246, 130, 59),   # #3B82F6
    "20_bs": (22, 115, 249),   # #F97316
    "50_bs": (247, 85, 168),   # #A855F7
    "100_bs": (68, 68, 239),   # #EF4444
    "200_bs": (8, 179, 234),   # #EAB308
}

COLOR_ESMERALDA_BGR = (129, 185, 16)  # #10B981
COLOR_AMBAR_BGR = (11, 158, 245)      # #F59E0B
COLOR_FONDO_HUD_BGR = (25, 15, 11)    # #0B0F19
COLOR_TEXTO_CLARO_BGR = (252, 250, 248)  # #F8FAFC


def abrir_camara():
    """Mantiene compatibilidad básica para captura directa con OpenCV."""
    return cv2.VideoCapture(0)


def detectar_roi_billete(frame_bgr: np.ndarray) -> tuple[int, int, int, int, bool]:
    """Localiza el billete mediante visión clásica en OpenCV o devuelve guía central."""
    if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
        raise ValueError("Se esperaba un frame BGR válido de forma (H, W, 3).")

    alto, ancho = frame_bgr.shape[:2]
    area_frame = float(alto * ancho)

    gris = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    desenfoque = cv2.GaussianBlur(gris, (5, 5), 0)
    bordes = cv2.Canny(desenfoque, 50, 150)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    cerrado = cv2.morphologyEx(bordes, cv2.MORPH_CLOSE, kernel, iterations=2)

    contornos, _ = cv2.findContours(cerrado, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    mejor_roi = None
    mejor_area = 0.0

    for contorno in contornos:
        x, y, w, h = cv2.boundingRect(contorno)
        if h == 0:
            continue
        area_rect = float(w * h)
        relacion = w / float(h)
        if area_rect >= 0.12 * area_frame and 1.45 <= relacion <= 2.75:
            if area_rect > mejor_area:
                mejor_area = area_rect
                mejor_roi = (
                    max(0, x),
                    max(0, y),
                    min(ancho, x + w),
                    min(alto, y + h),
                )

    if mejor_roi is not None:
        return (*mejor_roi, True)

    roi_w = int(round(ancho * 0.65))
    roi_h = int(round(alto * 0.45))
    x1 = max(0, (ancho - roi_w) // 2)
    y1 = max(0, (alto - roi_h) // 2)
    x2 = min(ancho, x1 + roi_w)
    y2 = min(alto, y1 + roi_h)
    return x1, y1, x2, y2, False


def _evaluar_calidad_bgr(roi_bgr: np.ndarray) -> str:
    """Evalúa iluminación y nitidez (varianza del Laplaciano) sobre el ROI."""
    if roi_bgr is None or roi_bgr.size == 0:
        return "Sin señal"
    gris = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    brillo = float(np.mean(gris))
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    if brillo < 55.0:
        return "Baja luz"
    if nitidez < 45.0:
        return "Desenfocada"
    return "Óptima"


def _calcular_kpis_en_vivo(probs: np.ndarray, roi_bgr: np.ndarray) -> dict:
    """Calcula Top-1, margen de separación, índice de certeza y calidad en vivo."""
    ordenadas = np.sort(np.asarray(probs, dtype=np.float64))[::-1]
    top1_pct = float(ordenadas[0] * 100.0)
    top2_pct = float(ordenadas[1] * 100.0) if len(ordenadas) > 1 else 0.0
    margen_pct = max(0.0, top1_pct - top2_pct)

    p_seguras = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    p_seguras = p_seguras / np.sum(p_seguras)
    entropia = -float(np.sum(p_seguras * np.log(p_seguras)))
    max_entropia = math.log(len(CLASS_NAMES))
    indice_certeza = max(0.0, min(100.0, (1.0 - (entropia / max_entropia)) * 100.0))

    return {
        "top1_pct": round(top1_pct, 1),
        "margen_pct": round(margen_pct, 1),
        "indice_certeza": round(indice_certeza, 1),
        "calidad": _evaluar_calidad_bgr(roi_bgr),
    }


def _dibujar_esquinas_hud(
    imagen: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color_bgr: tuple[int, int, int],
    largo: int = 24,
    grosor: int = 3,
):
    """Dibuja marco sutil y esquinas tipo escáner sobre el ROI."""
    cv2.rectangle(imagen, (x1, y1), (x2, y2), color_bgr, 1)
    l = max(8, min(largo, (x2 - x1) // 4, (y2 - y1) // 4))
    # Superior izquierda
    cv2.line(imagen, (x1, y1), (x1 + l, y1), color_bgr, grosor)
    cv2.line(imagen, (x1, y1), (x1, y1 + l), color_bgr, grosor)
    # Superior derecha
    cv2.line(imagen, (x2, y1), (x2 - l, y1), color_bgr, grosor)
    cv2.line(imagen, (x2, y1), (x2, y1 + l), color_bgr, grosor)
    # Inferior izquierda
    cv2.line(imagen, (x1, y2), (x1 + l, y2), color_bgr, grosor)
    cv2.line(imagen, (x1, y2), (x1, y2 - l), color_bgr, grosor)
    # Inferior derecha
    cv2.line(imagen, (x2, y2), (x2 - l, y2), color_bgr, grosor)
    cv2.line(imagen, (x2, y2), (x2, y2 - l), color_bgr, grosor)


class ProcesadorBilletesTiempoReal(VideoProcessorBase):
    """Procesador WebRTC en CPU pura con inferencia periódica cada N frames."""

    def __init__(self, modelo=None, umbral: float = 0.75, cada_n_frames: int = 6):
        self.modelo = modelo
        self.umbral = float(umbral)
        self.cada_n_frames = max(1, int(cada_n_frames))
        self._frame_idx = 0
        self._lock = threading.Lock()
        self._estado = {
            "clase": None,
            "confianza": 0.0,
            "distribucion": {clase: 0.0 for clase in CLASS_NAMES},
            "timestamp": 0.0,
            "detectado": False,
            "kpis": {
                "top1_pct": 0.0,
                "margen_pct": 0.0,
                "indice_certeza": 0.0,
                "calidad": "En espera",
            },
        }

    def actualizar_configuracion(self, modelo=None, umbral: float | None = None):
        with self._lock:
            if modelo is not None:
                self.modelo = modelo
            if umbral is not None:
                self.umbral = float(umbral)

    def obtener_estado(self) -> dict:
        with self._lock:
            return {
                "clase": self._estado["clase"],
                "confianza": float(self._estado["confianza"]),
                "distribucion": dict(self._estado["distribucion"]),
                "timestamp": float(self._estado["timestamp"]),
                "detectado": bool(self._estado["detectado"]),
                "kpis": dict(self._estado["kpis"]),
            }

    def procesar_frame_bgr(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Ejecuta detección de ROI, inferencia cada N frames y dibuja HUD escáner."""
        x1, y1, x2, y2, detectado = detectar_roi_billete(frame_bgr)

        with self._lock:
            modelo_actual = self.modelo
            umbral_actual = self.umbral
            debe_inferir = (self._frame_idx % self.cada_n_frames == 0) and (modelo_actual is not None)
            self._frame_idx += 1

        if debe_inferir and x2 > x1 and y2 > y1:
            recorte_bgr = frame_bgr[y1:y2, x1:x2]
            recorte_rgb = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2RGB)
            entrada = cv2.resize(recorte_rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
            x = np.expand_dims(entrada.astype(np.float32), axis=0)
            probs = modelo_actual.predict(x, verbose=0)[0]
            idx = int(np.argmax(probs))
            clase_pred = CLASS_NAMES[idx]
            confianza_pred = float(probs[idx])
            distribucion = {c: float(probs[i]) for i, c in enumerate(CLASS_NAMES)}
            kpis = _calcular_kpis_en_vivo(probs, recorte_bgr)

            with self._lock:
                self._estado = {
                    "clase": clase_pred,
                    "confianza": confianza_pred,
                    "distribucion": distribucion,
                    "timestamp": time.time(),
                    "detectado": detectado,
                    "kpis": kpis,
                }

        estado = self.obtener_estado()
        clase_est = estado["clase"]
        conf_est = estado["confianza"]

        salida = frame_bgr.copy()
        if clase_est is not None and conf_est >= umbral_actual:
            color_marco = COLORES_HUD_BGR.get(clase_est, COLOR_ESMERALDA_BGR)
            etiqueta = f"{ETIQUETAS_CORTAS[clase_est]} · {conf_est * 100:.0f}%"
        else:
            color_marco = COLOR_AMBAR_BGR
            etiqueta = "Encuadre el billete en el recuadro"

        _dibujar_esquinas_hud(salida, x1, y1, x2, y2, color_marco)

        (tw, th), _ = cv2.getTextSize(etiqueta, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        etq_y1 = max(0, y1 - th - 20)
        etq_y2 = etq_y1 + th + 18
        etq_x2 = min(salida.shape[1], max(x1 + tw + 18, x1 + 140))

        cv2.rectangle(salida, (x1, etq_y1), (etq_x2, etq_y2), COLOR_FONDO_HUD_BGR, -1)
        cv2.rectangle(salida, (x1, etq_y1), (etq_x2, etq_y2), color_marco, 1)
        cv2.putText(
            salida,
            etiqueta,
            (x1 + 9, etq_y2 - 9),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            COLOR_TEXTO_CLARO_BGR,
            2,
            cv2.LINE_AA,
        )

        # Barra de confianza integrada en la base de la etiqueta HUD
        ancho_barra = max(1, etq_x2 - x1 - 4)
        progreso = int(ancho_barra * min(max(conf_est, 0.0), 1.0))
        cv2.rectangle(
            salida,
            (x1 + 2, etq_y2 - 4),
            (x1 + 2 + progreso, etq_y2 - 1),
            color_marco,
            -1,
        )
        return salida

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img_bgr = frame.to_ndarray(format="bgr24")
        procesada = self.procesar_frame_bgr(img_bgr)
        return av.VideoFrame.from_ndarray(procesada, format="bgr24")
