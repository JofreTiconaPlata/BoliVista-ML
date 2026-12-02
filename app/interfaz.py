import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.voz import anunciar
from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORT_DIR,
)
from src.kmeans import crear_mapa_segmentacion

NOMBRES_LEGIBLES = {
    "10_bs": "10 Bolivianos",
    "20_bs": "20 Bolivianos",
    "50_bs": "50 Bolivianos",
    "100_bs": "100 Bolivianos",
    "200_bs": "200 Bolivianos",
}

NUMERO_VOZ = {
    "10_bs": "diez",
    "20_bs": "veinte",
    "50_bs": "cincuenta",
    "100_bs": "cien",
    "200_bs": "doscientos",
}


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    """Carga y cachea el modelo CNN entrenado en Keras."""
    return tf.keras.models.load_model(ruta_modelo)


def seleccionar_archivo_nativo() -> str | None:
    """Abre el explorador de archivos nativo del sistema anfitrión (Windows/Tkinter)."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        raiz = tk.Tk()
        raiz.withdraw()
        raiz.wm_attributes("-topmost", 1)
        ruta = filedialog.askopenfilename(
            title="Selecciona una fotografía de billete boliviano",
            filetypes=[
                ("Imágenes", "*.jpg *.jpeg *.png *.webp *.bmp"),
                ("Todos los archivos", "*.*"),
            ],
        )
        raiz.destroy()
        return ruta or None
    except Exception:
        return None


def listar_ejemplos_test(limite_por_clase: int = 3) -> list[Path]:
    """Devuelve algunas imágenes de prueba incluidas en dataset/processed/test."""
    test_dir = PROCESSED_DATA_DIR / "test"
    if not test_dir.exists():
        return []
    ejemplos: list[Path] = []
    for clase in CLASS_NAMES:
        carpeta = test_dir / clase
        if carpeta.exists():
            archivos = sorted(
                p for p in carpeta.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            ejemplos.extend(archivos[:limite_por_clase])
    return ejemplos


def contar_imagenes(raiz: Path) -> dict[str, dict[str, int]]:
    """Cuenta imágenes disponibles por partición y clase."""
    resumen: dict[str, dict[str, int]] = {}
    for particion in ("train", "valid", "test"):
        carpeta_part = raiz / particion
        if not carpeta_part.exists():
            continue
        conteos = {}
        for clase in CLASS_NAMES:
            carpeta_clase = carpeta_part / clase
            if carpeta_clase.exists():
                conteos[clase] = sum(1 for p in carpeta_clase.iterdir() if p.is_file())
            else:
                conteos[clase] = 0
        resumen[particion] = conteos
    return resumen


def predecir_imagen(modelo, imagen: Image.Image) -> tuple[np.ndarray, int, float]:
    """Preprocesa la imagen a 160x160 RGB y devuelve probabilidades, índice y confianza."""
    imagen_rgb = ImageOps.exif_transpose(imagen).convert("RGB")
    entrada = imagen_rgb.resize((IMAGE_SIZE, IMAGE_SIZE))
    x = np.expand_dims(np.asarray(entrada, dtype=np.float32), axis=0)
    probs = modelo.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    return probs, idx, confianza


def generar_visualizacion_kmeans(imagen: Image.Image, k: int):
    """Ejecuta K-Means en CIELAB sobre un archivo temporal y retorna imagen segmentada y paleta RGB."""
    imagen_rgb = ImageOps.exif_transpose(imagen).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        ruta_tmp = tmp.name
        imagen_rgb.save(ruta_tmp, format="JPEG")

    try:
        reducido_bgr, mapa, centros_lab = crear_mapa_segmentacion(ruta_tmp, k=k)
    finally:
        if os.path.exists(ruta_tmp):
            os.remove(ruta_tmp)

    centros_lab_u8 = np.clip(centros_lab, 0, 255).astype(np.uint8).reshape(1, -1, 3)
    centros_rgb = cv2.cvtColor(centros_lab_u8, cv2.COLOR_LAB2RGB).reshape(-1, 3)

    segmentada_rgb = centros_rgb[mapa]
    original_rgb = cv2.cvtColor(reducido_bgr, cv2.COLOR_BGR2RGB)
    return original_rgb, segmentada_rgb, centros_rgb


def main():
    st.set_page_config(
        page_title="BoliVista-ML | Reconocimiento de Billetes",
        page_icon="💵",
        layout="wide",
    )

    if "historial" not in st.session_state:
        st.session_state.historial = []
    if "ruta_nativa" not in st.session_state:
        st.session_state.ruta_nativa = None

    st.title("💵 BoliVista-ML")
    st.caption(
        "Sistema didáctico de reconocimiento de denominaciones de billetes bolivianos "
        "mediante CNN desde cero (TensorFlow/Keras) y agrupamiento K-Means en espacio CIELAB."
    )
    st.warning(
        "Prototipo académico experimental: **NO verifica la autenticidad** del billete "
        "ni debe usarse como herramienta financiera."
    )

    archivo_modelo = MODEL_DIR / "bolivista_cnn.keras"
    if not archivo_modelo.exists():
        st.error(
            "No se encontró el modelo entrenado en `models/cnn/bolivista_cnn.keras`. "
            "Ejecuta `python -m src.entrenamiento` primero."
        )
        st.stop()

    modelo = cargar_modelo(str(archivo_modelo))

    with st.sidebar:
        st.header("⚙️ Configuración")
        umbral = st.slider(
            "Umbral mínimo de confianza",
            min_value=0.30,
            max_value=0.95,
            value=0.75,
            step=0.05,
            help="Si la probabilidad máxima es menor a este umbral, el sistema pedirá otra foto.",
        )
        k_clusters = st.slider(
            "Grupos de color K-Means (k)",
            min_value=2,
            max_value=6,
            value=3,
            step=1,
            help="Cantidad de clústeres cromáticos en espacio CIELAB para la pestaña de análisis visual.",
        )
        st.divider()
        st.subheader("🧠 Motor activo")
        st.write(f"**Modelo:** `{archivo_modelo.name}`")
        st.write(f"**Entrada:** `{IMAGE_SIZE} × {IMAGE_SIZE} × 3` (RGB)")
        st.write("**Clases:** 10, 20, 50, 100 y 200 Bs")
        if st.session_state.historial:
            st.divider()
            st.subheader("🕒 Historial de sesión")
            for item in reversed(st.session_state.historial[-5:]):
                st.write(f"• **{item['origen']}** → {item['resultado']} ({item['confianza']:.1f}%)")

    tab_reconocer, tab_kmeans, tab_metricas = st.tabs(
        [
            "🔍 Reconocer Billete (CNN)",
            "🎨 Segmentación K-Means (CIELAB)",
            "📊 Arquitectura, Dataset y Métricas",
        ]
    )

    imagen_actual: Image.Image | None = None
    nombre_origen = "Imagen cargada"

    with tab_reconocer:
        col_entrada, col_resultado = st.columns([1.05, 1.15], gap="large")

        with col_entrada:
            st.subheader("1. Seleccionar imagen del sistema anfitrión")
            metodo = st.radio(
                "Fuente de la imagen",
                [
                    "Subir desde el equipo (archivo)",
                    "Explorador nativo del sistema",
                    "Tomar foto con cámara web",
                    "Probar con imagen del dataset de prueba",
                ],
                key="metodo_entrada",
            )

            if metodo == "Subir desde el equipo (archivo)":
                archivo = st.file_uploader(
                    "Arrastra o busca una fotografía en tu computadora",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="archivo_subido",
                )
                if archivo is not None:
                    imagen_actual = Image.open(archivo)
                    nombre_origen = archivo.name

            elif metodo == "Explorador nativo del sistema":
                st.info("Abre el cuadro de diálogo de Windows para elegir cualquier imagen de tu disco.")
                if st.button("📂 Abrir explorador de archivos", use_container_width=True):
                    ruta_elegida = seleccionar_archivo_nativo()
                    if ruta_elegida:
                        st.session_state.ruta_nativa = ruta_elegida
                if st.session_state.ruta_nativa and Path(st.session_state.ruta_nativa).exists():
                    ruta_p = Path(st.session_state.ruta_nativa)
                    imagen_actual = Image.open(ruta_p)
                    nombre_origen = ruta_p.name
                    st.caption(f"Archivo seleccionado: `{ruta_p}`")

            elif metodo == "Tomar foto con cámara web":
                foto = st.camera_input(
                    "Coloca el billete frente a la cámara y captura la imagen",
                    key="foto_camara",
                )
                if foto is not None:
                    imagen_actual = Image.open(foto)
                    nombre_origen = "Cámara web"

            else:
                ejemplos = listar_ejemplos_test()
                if not ejemplos:
                    st.warning("No se encontraron imágenes en `dataset/processed/test`.")
                else:
                    opciones = {
                        f"{p.parent.name} — {p.name}": p for p in ejemplos
                    }
                    seleccion = st.selectbox(
                        "Elige una muestra del conjunto de prueba",
                        list(opciones.keys()),
                    )
                    ruta_ejemplo = opciones[seleccion]
                    imagen_actual = Image.open(ruta_ejemplo)
                    nombre_origen = f"{ruta_ejemplo.parent.name}/{ruta_ejemplo.name}"

            if imagen_actual is not None:
                st.image(
                    ImageOps.exif_transpose(imagen_actual).convert("RGB"),
                    caption=f"Vista previa: {nombre_origen}",
                    use_container_width=True,
                )

        with col_resultado:
            st.subheader("2. Diagnóstico de la Red Neuronal (CNN)")
            if imagen_actual is None:
                st.info(
                    "Selecciona o captura una imagen en el panel izquierdo para ejecutar la CNN."
                )
            else:
                probs, idx, confianza = predecir_imagen(modelo, imagen_actual)
                clase_predicha = CLASS_NAMES[idx]
                denominacion = NOMBRES_LEGIBLES[clase_predicha]

                if confianza >= umbral:
                    st.success(f"### Billete reconocido: **{denominacion}**")
                    mensaje_voz = (
                        f"El billete parece ser de {NUMERO_VOZ[clase_predicha]} bolivianos."
                    )
                else:
                    st.warning(
                        "### Imagen poco clara o confianza insuficiente\n"
                        "Intenta acercar el billete, mejorar la iluminación o ajustar el umbral."
                    )
                    mensaje_voz = (
                        "No pude reconocer con suficiente seguridad la denominación. "
                        "Intenta tomar otra foto."
                    )

                m1, m2 = st.columns(2)
                m1.metric("Denominación más probable", denominacion)
                m2.metric("Confianza asignada (no calibrada)", f"{confianza * 100:.1f}%")

                st.write("**Distribución de probabilidades por denominación (`softmax`):**")
                df_probs = pd.DataFrame(
                    {
                        "Denominación": [NOMBRES_LEGIBLES[c] for c in CLASS_NAMES],
                        "Probabilidad (%)": [round(float(p) * 100, 2) for p in probs],
                    }
                ).set_index("Denominación")
                st.bar_chart(df_probs)

                col_voz, col_hist = st.columns(2)
                with col_voz:
                    if st.button("🔊 Escuchar resultado", use_container_width=True):
                        error_voz = anunciar(mensaje_voz)
                        if error_voz:
                            st.error(error_voz)
                with col_hist:
                    if st.button("📌 Guardar en historial", use_container_width=True):
                        st.session_state.historial.append(
                            {
                                "origen": nombre_origen,
                                "resultado": denominacion if confianza >= umbral else "Incierta",
                                "confianza": confianza * 100,
                            }
                        )
                        st.rerun()

    with tab_kmeans:
        st.subheader("Agrupamiento No Supervisado por Color (K-Means en CIELAB)")
        st.write(
            "Este módulo convierte la imagen a espacio **CIELAB** (separando luminancia de color) "
            "y agrupa sus píxeles en `k` clústeres sin usar etiquetas, mostrando los colores "
            "predominantes del billete."
        )
        if imagen_actual is None:
            st.info("Carga una imagen en la pestaña **Reconocer Billete (CNN)** para segmentarla aquí.")
        else:
            original_rgb, segmentada_rgb, centros_rgb = generar_visualizacion_kmeans(
                imagen_actual, k=k_clusters
            )
            c1, c2 = st.columns(2)
            with c1:
                st.image(original_rgb, caption="Entrada redimensionada (160 × 160)", use_container_width=True)
            with c2:
                st.image(
                    segmentada_rgb,
                    caption=f"Mapa segmentado con K-Means (k = {k_clusters})",
                    use_container_width=True,
                )

            st.write("**Colores centroides detectados (RGB aproximado):**")
            cols_paleta = st.columns(len(centros_rgb))
            for i, color in enumerate(centros_rgb):
                hex_color = f"#{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}"
                with cols_paleta[i]:
                    st.markdown(
                        f"<div style='background:{hex_color};height:42px;border-radius:6px;"
                        f"border:1px solid #ccc;'></div><p style='text-align:center;"
                        f"font-size:12px;margin-top:4px;'>Clúster {i + 1}<br><code>{hex_color}</code></p>",
                        unsafe_allow_html=True,
                    )

    with tab_metricas:
        st.subheader("Arquitectura, Dataset y Evaluación del Modelo")
        col_arch, col_ds = st.columns(2)

        with col_arch:
            st.markdown("**Arquitectura `bolivista_cnn_desde_cero`**")
            st.markdown(
                """
                * **Entrada:** `160 × 160 × 3` (RGB) + reescalado `1/255`
                * **Data Augmentation:** Flip horizontal, rotación (`0.08`), zoom (`0.10`), contraste (`0.10`)
                * **Extractor:** 4 bloques `Conv2D` (`32 → 64 → 128 → 192`, kernel `3×3`, `ReLU`) + `MaxPooling2D`
                * **Cabeza:** `GlobalAveragePooling2D` → `Dense(128, ReLU)` → `Dropout(0.35)` → `Dense(5, softmax)`
                * **Entrenamiento:** `Adam(1e-3)`, `categorical_crossentropy`, `class_weight` en `200_bs`
                """
            )

        with col_ds:
            st.markdown("**Resumen del dataset disponible**")
            conteos_proc = contar_imagenes(PROCESSED_DATA_DIR)
            if conteos_proc:
                df_proc = pd.DataFrame(conteos_proc)
                df_proc["Total"] = df_proc.sum(axis=1)
                st.dataframe(df_proc, use_container_width=True)
            else:
                st.info("No se encontraron particiones en `dataset/processed/`.")

            conteos_raw = contar_imagenes(RAW_DATA_DIR)
            if conteos_raw:
                st.caption("Particiones propias detectadas en `dataset/raw/`:")
                st.dataframe(pd.DataFrame(conteos_raw), use_container_width=True)

        st.divider()
        col_csv, col_cm = st.columns([1.1, 1.0])

        with col_csv:
            st.markdown("**Métricas de evaluación independiente (`reports/metricas_clasificacion.csv`)**")
            csv_path = REPORT_DIR / "metricas_clasificacion.csv"
            if csv_path.exists():
                df_metricas = pd.read_csv(csv_path, index_col=0)
                st.dataframe(df_metricas.round(3), use_container_width=True)
            else:
                st.info("Aún no se ha generado `reports/metricas_clasificacion.csv`.")

        with col_cm:
            st.markdown("**Matriz de confusión (`reports/matriz_confusion.png`)**")
            cm_path = REPORT_DIR / "matriz_confusion.png"
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
            else:
                st.info("Aún no se ha generado `reports/matriz_confusion.png`.")


if __name__ == "__main__":
    main()
