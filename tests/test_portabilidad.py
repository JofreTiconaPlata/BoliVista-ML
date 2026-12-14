"""Pruebas de verificación multiplataforma para BoliVista-ML (sin cámara física ni audio)."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
from PIL import Image
import tensorflow as tf

from src.config import CLASS_NAMES, IMAGE_SIZE, MODEL_DIR, PROCESSED_DATA_DIR, REPORT_DIR, ROOT_DIR


class TestPortabilidadBoliVista(unittest.TestCase):
    """Valida archivos esenciales, importaciones, inferencia CNN, K-Means y procesador sin hardware."""

    def test_archivos_esenciales_existen(self):
        self.assertTrue((ROOT_DIR / "run.py").exists())
        self.assertTrue((ROOT_DIR / "setup_env.py").exists())
        self.assertTrue((ROOT_DIR / "requirements.txt").exists())
        self.assertTrue((MODEL_DIR / "bolivista_cnn.keras").exists())
        self.assertTrue((REPORT_DIR / "metricas_clasificacion.csv").exists())
        self.assertTrue((REPORT_DIR / "matriz_confusion.png").exists())
        self.assertTrue((PROCESSED_DATA_DIR / "test").exists())

    def test_importacion_modulos(self):
        import app.camara  # noqa: F401
        import app.interfaz  # noqa: F401
        import app.voz  # noqa: F401
        import main  # noqa: F401
        import run  # noqa: F401
        import setup_env  # noqa: F401
        import src.cnn  # noqa: F401
        import src.kmeans  # noqa: F401
        import src.preprocesamiento  # noqa: F401

    def test_carga_modelo_e_inferencia_en_imagen_test(self):
        from app.interfaz import predecir_imagen

        ruta_prueba = next((PROCESSED_DATA_DIR / "test" / "50_bs").glob("*.jpg"))
        modelo = tf.keras.models.load_model(MODEL_DIR / "bolivista_cnn.keras")
        self.assertEqual(modelo.count_params(), 339973)

        with Image.open(ruta_prueba) as img:
            probs, idx, confianza = predecir_imagen(modelo, img)

        self.assertEqual(len(probs), len(CLASS_NAMES))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=4)
        self.assertGreaterEqual(idx, 0)
        self.assertLess(idx, len(CLASS_NAMES))
        self.assertGreaterEqual(confianza, 0.0)
        self.assertLessEqual(confianza, 1.0)

    def test_kmeans_segmentacion_valida(self):
        from src.kmeans import crear_mapa_segmentacion

        ruta_prueba = next((PROCESSED_DATA_DIR / "test" / "100_bs").glob("*.jpg"))
        segmentada, paleta = crear_mapa_segmentacion(ruta_prueba, k=3)

        self.assertEqual(segmentada.shape, (IMAGE_SIZE, IMAGE_SIZE, 3))
        self.assertEqual(len(paleta), 3)
        suma_pct = sum(item["porcentaje"] for item in paleta)
        self.assertGreater(suma_pct, 99.0)
        self.assertLessEqual(suma_pct, 100.5)

    def test_procesador_camara_sin_hardware(self):
        from app.camara import ProcesadorBilletesTiempoReal

        modelo = tf.keras.models.load_model(MODEL_DIR / "bolivista_cnn.keras")
        procesador = ProcesadorBilletesTiempoReal(modelo=modelo, umbral=0.75, cada_n_frames=1)
        frame_sintetico = np.zeros((480, 640, 3), dtype=np.uint8)
        salida = procesador.procesar_frame_bgr(frame_sintetico)

        self.assertEqual(salida.shape, frame_sintetico.shape)
        estado = procesador.obtener_estado()
        self.assertIn(estado["clase"], CLASS_NAMES)


if __name__ == "__main__":
    unittest.main()
