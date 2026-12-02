import os
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import streamlit as st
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

COLORES_BILLETE = {
    "10_bs": "#1f6feb",
    "20_bs": "#d97706",
    "50_bs": "#7c3aed",
    "100_bs": "#dc2626",
    "200_bs": "#92400e",
}

NUMERO_VOZ = {
    "10_bs": "diez",
    "20_bs": "veinte",
    "50_bs": "cincuenta",
    "100_bs": "cien",
    "200_bs": "doscientos",
}

ESTILOS_CSS = """
<style>
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1rem;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.16);
    }
    .hero-box h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #ffffff;
    }
    .hero-box p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        color: #e0f2fe;
    }
    .result-card {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        background: #f8fafc;
        border-left: 6px solid #16a34a;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    .result-card-warn {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        background: #fffbeb;
        border-left: 6px solid #d97706;
        margin-bottom: 1rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    .result-title {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0;
        color: #0f172a;
    }
    .result-sub {
        font-size: 0.92rem;
        color: #475569;
        margin: 0.35rem 0 0 0;
    }
    .color-chip {
        height: 48px;
        border-radius: 10px;
        border: 1px solid rgba(0, 0, 0, 0.12);
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.08);
    }
</style>
"""


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    """Carga y cachea el modelo de reconocimiento."""
    return tf.keras.models.load_model(ruta_modelo)


def seleccionar_archivo_nativo() -> str | None:
    """Abre el explorador de archivos del equipo para elegir una imagen."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        raiz = tk.Tk()
        raiz.withdraw()
        raiz.wm_attributes("-topmost", 1)
        ruta = filedialog.askopenfilename(
            title="Selecciona una foto de un billete boliviano",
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
    """Devuelve muestras guardadas para probar rápidamente la aplicación."""
    test_dir = PROCESSED_DATA_DIR / "test"
    if not test_dir.exists():
        return []
    ejemplos: list[Path] = []
    for clase in CLASS_NAMES:
        carpeta = test_dir / clase
        if carpeta.exists():
            archivos = sorted(
                p
                for p in carpeta.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            ejemplos.extend(archivos[:limite_por_clase])
    return ejemplos


def contar_imagenes(raiz: Path) -> dict[str, dict[str, int]]:
    """Cuenta imágenes disponibles por grupo y denominación."""
    resumen: dict[str, dict[str, int]] = {}
    etiquetas_particion = {
        "train": "Entrenamiento",
        "valid": "Validación",
        "test": "Prueba",
    }
    for particion, titulo in etiquetas_particion.items():
        carpeta_part = raiz / particion
        if not carpeta_part.exists():
            continue
        conteos = {}
        for clase in CLASS_NAMES:
            carpeta_clase = carpeta_part / clase
            conteos[NOMBRES_LEGIBLES[clase]] = (
                sum(1 for p in carpeta_clase.iterdir() if p.is_file())
                if carpeta_clase.exists()
                else 0
            )
        resumen[titulo] = conteos
    return resumen


def predecir_imagen(modelo, imagen: Image.Image) -> tuple[np.ndarray, int, float]:
    """Prepara la imagen y obtiene la predicción del modelo."""
    imagen_rgb = ImageOps.exif_transpose(imagen).convert("RGB")
    entrada = imagen_rgb.resize((IMAGE_SIZE, IMAGE_SIZE))
    x = np.expand_dims(np.asarray(entrada, dtype=np.float32), axis=0)
    probs = modelo.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    return probs, idx, confianza


def generar_visualizacion_kmeans(imagen: Image.Image, k: int):
    """Agrupa los colores principales de la imagen y devuelve el mapa visual."""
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
        page_title="BoliVista | Detector de Billetes Bolivianos",
        page_icon="💵",
        layout="wide",
    )
    st.markdown(ESTILOS_CSS, unsafe_allow_html=True)

    if "historial" not in st.session_state:
        st.session_state.historial = []
    if "ruta_nativa" not in st.session_state:
        st.session_state.ruta_nativa = None

    st.markdown(
        """
        <div class="hero-box">
            <h1>💵 BoliVista — Detector de Billetes Bolivianos</h1>
            <p>Reconoce billetes de 10, 20, 50, 100 y 200 Bs desde tu computadora o cámara web, con lectura por voz.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "ℹ️ **Nota importante:** Este es un proyecto académico. Identifica la denominación visual del billete, "
        "pero **no verifica si un billete es auténtico o falso**."
    )

    archivo_modelo = MODEL_DIR / "bolivista_cnn.keras"
    if not archivo_modelo.exists():
        st.error(
            "⚠️ Todavía no hay un modelo entrenado disponible. "
            "Ejecuta `python -m src.entrenamiento` para generarlo."
        )
        st.stop()

    modelo = cargar_modelo(str(archivo_modelo))

    with st.sidebar:
        st.header("🎛️ Ajustes rápidos")
        umbral = st.slider(
            "🎯 Sensibilidad del detector",
            min_value=0.30,
            max_value=0.95,
            value=0.75,
            step=0.05,
            help="Si la seguridad es menor a este valor, la app te pedirá otra foto más clara.",
        )
        k_clusters = st.slider(
            "🎨 Cantidad de colores a detectar",
            min_value=2,
            max_value=6,
            value=3,
            step=1,
            help="Número de tonos principales que se mostrarán en la pestaña de colores.",
        )
        st.divider()
        st.subheader("💡 Estado del sistema")
        st.success("✅ Detector listo para usar")
        st.write("💵 **Billetes soportados:** 10, 20, 50, 100 y 200 Bs")
        st.write("🔊 **Lectura por voz:** Activa (offline)")

        if st.session_state.historial:
            st.divider()
            st.subheader("📋 Últimos billetes revisados")
            for item in reversed(st.session_state.historial[-5:]):
                st.write(
                    f"• **{item['resultado']}** ({item['confianza']:.0f}%) — _{item['origen']}_"
                )
            if st.button("🗑️ Limpiar historial", use_container_width=True):
                st.session_state.historial = []
                st.rerun()

    tab_reconocer, tab_colores, tab_resumen = st.tabs(
        [
            "💵 Identificar Billete",
            "🎨 Colores del Billete",
            "📈 Rendimiento y Datos",
        ]
    )

    imagen_actual: Image.Image | None = None
    nombre_origen = "Imagen"

    with tab_reconocer:
        col_izq, col_der = st.columns([1.05, 1.15], gap="large")

        with col_izq:
            st.subheader("📸 1. Elige o toma una foto")
            metodo = st.radio(
                "¿Cómo quieres cargar la imagen?",
                [
                    "📁 Subir una foto",
                    "💻 Buscar en mi computadora",
                    "📷 Usar cámara web",
                    "🧪 Probar con ejemplos guardados",
                ],
                key="metodo_entrada",
            )

            if metodo == "📁 Subir una foto":
                archivo = st.file_uploader(
                    "Arrastra o selecciona una imagen desde tu equipo",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="archivo_subido",
                )
                if archivo is not None:
                    imagen_actual = Image.open(archivo)
                    nombre_origen = archivo.name

            elif metodo == "💻 Buscar en mi computadora":
                st.caption("Se abrirá la ventana de archivos de tu sistema para elegir cualquier foto.")
                if st.button("📂 Abrir explorador de archivos", use_container_width=True):
                    ruta_elegida = seleccionar_archivo_nativo()
                    if ruta_elegida:
                        st.session_state.ruta_nativa = ruta_elegida
                if st.session_state.ruta_nativa and Path(st.session_state.ruta_nativa).exists():
                    ruta_p = Path(st.session_state.ruta_nativa)
                    imagen_actual = Image.open(ruta_p)
                    nombre_origen = ruta_p.name
                    st.caption(f"📄 Archivo elegido: `{ruta_p}`")

            elif metodo == "📷 Usar cámara web":
                foto = st.camera_input(
                    "Enfoca el billete frente a la cámara y presiona el botón",
                    key="foto_camara",
                )
                if foto is not None:
                    imagen_actual = Image.open(foto)
                    nombre_origen = "Cámara web"

            else:
                ejemplos = listar_ejemplos_test()
                if not ejemplos:
                    st.warning("No hay imágenes de ejemplo disponibles en este momento.")
                else:
                    opciones = {
                        f"💵 {NOMBRES_LEGIBLES[p.parent.name]} — {p.name}": p
                        for p in ejemplos
                    }
                    seleccion = st.selectbox(
                        "Selecciona un billete de ejemplo",
                        list(opciones.keys()),
                    )
                    ruta_ejemplo = opciones[seleccion]
                    imagen_actual = Image.open(ruta_ejemplo)
                    nombre_origen = f"Ejemplo {NOMBRES_LEGIBLES[ruta_ejemplo.parent.name]}"

            if imagen_actual is not None:
                st.image(
                    ImageOps.exif_transpose(imagen_actual).convert("RGB"),
                    caption=f"🖼️ Vista previa: {nombre_origen}",
                    use_container_width=True,
                )

        with col_der:
            st.subheader("✨ 2. Resultado del reconocimiento")
            if imagen_actual is None:
                st.info(
                    "👈 Carga una fotografía o usa la cámara en el panel izquierdo para identificar el billete."
                )
            else:
                probs, idx, confianza = predecir_imagen(modelo, imagen_actual)
                clase_predicha = CLASS_NAMES[idx]
                denominacion = NOMBRES_LEGIBLES[clase_predicha]
                color_borde = COLORES_BILLETE[clase_predicha]

                if confianza >= umbral:
                    st.markdown(
                        f"""
                        <div class="result-card" style="border-left-color: {color_borde};">
                            <p class="result-title">✅ Billete detectado: {denominacion}</p>
                            <p class="result-sub">El sistema reconoce esta imagen con un {confianza * 100:.1f}% de seguridad.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    mensaje_voz = (
                        f"El billete parece ser de {NUMERO_VOZ[clase_predicha]} bolivianos."
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="result-card-warn">
                            <p class="result-title">🤔 Imagen poco clara ({confianza * 100:.1f}%)</p>
                            <p class="result-sub">Intenta acercar el billete, mejorar la luz o bajar un poco la sensibilidad en el menú lateral.</p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    mensaje_voz = (
                        "No pude reconocer con suficiente seguridad el billete. "
                        "Intenta tomar otra foto."
                    )

                c_met1, c_met2 = st.columns(2)
                c_met1.metric("💵 Billete más probable", denominacion)
                c_met2.metric("📊 Seguridad estimada", f"{confianza * 100:.1f}%")

                st.write("**📊 Comparación entre todas las denominaciones:**")
                df_probs = pd.DataFrame(
                    {
                        "Billete": [NOMBRES_LEGIBLES[c] for c in CLASS_NAMES],
                        "Seguridad (%)": [round(float(p) * 100, 1) for p in probs],
                    }
                ).set_index("Billete")
                st.bar_chart(df_probs)

                col_voz, col_hist = st.columns(2)
                with col_voz:
                    if st.button("🔊 Escuchar resultado", use_container_width=True):
                        error_voz = anunciar(mensaje_voz)
                        if error_voz:
                            st.error(error_voz)
                with col_hist:
                    if st.button("💾 Guardar en historial", use_container_width=True):
                        st.session_state.historial.append(
                            {
                                "origen": nombre_origen,
                                "resultado": denominacion if confianza >= umbral else "Poco clara",
                                "confianza": confianza * 100,
                            }
                        )
                        st.rerun()

    with tab_colores:
        st.subheader("🎨 Análisis de colores predominantes")
        st.write(
            "Esta vista separa la fotografía en sus tonos principales (sin usar etiquetas) "
            "para mostrar cómo se distinguen visualmente los colores característicos de cada billete."
        )
        if imagen_actual is None:
            st.info("👈 Primero selecciona o toma una foto en la pestaña **💵 Identificar Billete**.")
        else:
            original_rgb, segmentada_rgb, centros_rgb = generar_visualizacion_kmeans(
                imagen_actual, k=k_clusters
            )
            c1, c2 = st.columns(2)
            with c1:
                st.image(original_rgb, caption="🖼️ Imagen original ajustada", use_container_width=True)
            with c2:
                st.image(
                    segmentada_rgb,
                    caption=f"🎨 Mapa simplificado en {k_clusters} colores",
                    use_container_width=True,
                )

            st.write("**🎨 Paleta de colores detectada:**")
            cols_paleta = st.columns(len(centros_rgb))
            for i, color in enumerate(centros_rgb):
                hex_color = f"#{int(color[0]):02x}{int(color[1]):02x}{int(color[2]):02x}"
                with cols_paleta[i]:
                    st.markdown(
                        f"<div class='color-chip' style='background:{hex_color};'></div>"
                        f"<p style='text-align:center;font-size:13px;margin-top:6px;'>"
                        f"<b>Color {i + 1}</b><br><code>{hex_color}</code></p>",
                        unsafe_allow_html=True,
                    )

    with tab_resumen:
        st.subheader("📈 ¿Cómo funciona por dentro y qué precisión tiene?")
        col_como, col_datos = st.columns(2, gap="large")

        with col_como:
            st.markdown("**🧠 Cómo reconoce los billetes**")
            st.markdown(
                """
                1. Toma tu fotografía y la ajusta a un tamaño estándar (`160 × 160` píxeles).
                2. Una **red neuronal convolucional (CNN)** entrenada desde cero analiza formas, números y texturas.
                3. Calcula el porcentaje de similitud para cada billete (**10, 20, 50, 100 y 200 Bs**).
                4. Un segundo módulo (**K-Means**) agrupa los colores principales como apoyo visual.
                """
            )
            with st.expander("🔧 Ver detalles técnicos para desarrollo"):
                st.markdown(
                    """
                    * **Modelo:** `bolivista_cnn_desde_cero` (4 capas `Conv2D` `32→64→128→192` + `GlobalAveragePooling2D` + `Dense(128)` + `Dropout(0.35)`).
                    * **Agrupamiento:** `KMeans` (`scikit-learn`) sobre espacio de color **CIELAB**.
                    * **Archivo del modelo:** `models/cnn/bolivista_cnn.keras`.
                    """
                )

        with col_datos:
            st.markdown("**🗂️ Fotografías disponibles en el proyecto**")
            conteos_proc = contar_imagenes(PROCESSED_DATA_DIR)
            if conteos_proc:
                df_proc = pd.DataFrame(conteos_proc)
                df_proc["Total"] = df_proc.sum(axis=1)
                st.dataframe(df_proc, use_container_width=True)
            else:
                st.info("No se encontraron imágenes procesadas en `dataset/processed/`.")

            conteos_raw = contar_imagenes(RAW_DATA_DIR)
            if conteos_raw:
                st.caption("Fotos propias encontradas en `dataset/raw/`:")
                st.dataframe(pd.DataFrame(conteos_raw), use_container_width=True)

        st.divider()
        col_csv, col_cm = st.columns([1.1, 1.0], gap="large")

        with col_csv:
            st.markdown("**📊 Resultados en el conjunto de prueba (86 billetes)**")
            csv_path = REPORT_DIR / "metricas_clasificacion.csv"
            if csv_path.exists():
                df_metricas = pd.read_csv(csv_path, index_col=0)
                st.dataframe(df_metricas.round(3), use_container_width=True)
            else:
                st.info("Aún no se ha generado el reporte de métricas.")

        with col_cm:
            st.markdown("**🧩 Matriz de aciertos y confusiones**")
            cm_path = REPORT_DIR / "matriz_confusion.png"
            if cm_path.exists():
                st.image(str(cm_path), use_container_width=True)
            else:
                st.info("Aún no se ha generado la matriz de confusión.")


if __name__ == "__main__":
    main()
