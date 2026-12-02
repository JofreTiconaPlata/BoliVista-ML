import streamlit as st
import numpy as np
from PIL import Image
from pathlib import Path
import tensorflow as tf
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import MODEL_DIR, CLASS_NAMES, IMAGE_SIZE
from app.voz import anunciar


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    return tf.keras.models.load_model(ruta_modelo)


st.set_page_config(page_title="BoliVista", page_icon="💵")
st.title("BoliVista")
st.write("Reconocimiento experimental de denominaciones de billetes bolivianos.")
st.warning("Este prototipo no verifica la autenticidad del billete. No uses su resultado como asesoramiento financiero.")

archivo_modelo = MODEL_DIR / "bolivista_cnn.keras"
if not archivo_modelo.exists():
    st.info("Todavía no existe un modelo entrenado. Primero organiza el dataset y ejecuta el entrenamiento.")
    st.stop()

modelo = cargar_modelo(str(archivo_modelo))

metodo = st.radio(
    "¿Cómo quieres enviar la imagen?",
    ["Elegir una foto", "Tomar una foto con la cámara"],
    horizontal=True,
    key="metodo_entrada",
)
if metodo == "Elegir una foto":
    archivo = st.file_uploader(
        "Selecciona una fotografía",
        type=["jpg", "jpeg", "png"],
        key="archivo_subido",
    )
else:
    archivo = st.camera_input(
        "Coloca un billete frente a la cámara y toma la foto",
        key="foto_camara",
    )

if archivo:
    imagen = Image.open(archivo).convert("RGB")
    st.image(imagen, caption="Imagen recibida", use_container_width=True)
    entrada = imagen.resize((IMAGE_SIZE, IMAGE_SIZE))
    x = np.expand_dims(np.asarray(entrada, dtype=np.float32), axis=0)
    probs = modelo.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    nombre = CLASS_NAMES[idx].replace("_bs", " bolivianos")
    numero_voz = {
        "10_bs": "diez",
        "20_bs": "veinte",
        "50_bs": "cincuenta",
        "100_bs": "cien",
        "200_bs": "doscientos",
    }
    if confianza >= 0.75:
        resultado = f"Billete de {nombre}"
        mensaje_voz = f"El billete parece ser de {numero_voz[CLASS_NAMES[idx]]} bolivianos."
        st.subheader(resultado)
    else:
        resultado = "La imagen no es suficientemente clara"
        mensaje_voz = "No pude reconocer con suficiente seguridad la denominación. Intenta tomar otra foto."
        st.warning(resultado)
    st.write(f"Probabilidad más alta asignada (no calibrada): {confianza*100:.1f}%")
    st.caption("Puede equivocarse incluso cuando esta probabilidad es alta.")
    if st.button("Escuchar resultado"):
        error_voz = anunciar(mensaje_voz)
        if error_voz:
            st.error(error_voz)
