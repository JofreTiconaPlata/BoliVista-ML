import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import math
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import plotly.graph_objects as go
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.camara import ProcesadorBilletesTiempoReal
from app.voz import anunciar
from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    MODEL_DIR,
    PROCESSED_DATA_DIR,
    REPORT_DIR,
)
from src.kmeans import crear_mapa_segmentacion

INFO_BILLETES = {
    "10_bs": {
        "denominacion": "Bs. 10",
        "titulo": "Diez Bolivianos",
        "color_nombre": "Azul cobalto",
        "color_hex": "#3B82F6",
        "color_bg": "rgba(59, 130, 246, 0.14)",
        "personajes": "José Santos Vargas, Apiaguaiki Tüpa y Eustaquio Méndez",
        "patrimonio": "Caverna de Umajalanta (Torotoro)",
        "fauna_flora": "Picaflor gigante y Puya raimondii",
        "voz": "diez",
    },
    "20_bs": {
        "denominacion": "Bs. 20",
        "titulo": "Veinte Bolivianos",
        "color_nombre": "Naranja terracota",
        "color_hex": "#F97316",
        "color_bg": "rgba(249, 115, 22, 0.14)",
        "personajes": "Genoveva Ríos, Tomás Katari y Pedro Ignacio Muiba",
        "patrimonio": "Fuerte de Samaipata",
        "fauna_flora": "Caimán negro y Árbol de Toborochi",
        "voz": "veinte",
    },
    "50_bs": {
        "denominacion": "Bs. 50",
        "titulo": "Cincuenta Bolivianos",
        "color_nombre": "Violeta amatista",
        "color_hex": "#A855F7",
        "color_bg": "rgba(168, 85, 247, 0.14)",
        "personajes": "José Manuel Baca (Cañoto), Bruno Racua y Pablo Zárate Willka",
        "patrimonio": "Fortaleza de Incallajta",
        "fauna_flora": "Flamenco andino y Quinua real",
        "voz": "cincuenta",
    },
    "100_bs": {
        "denominacion": "Bs. 100",
        "titulo": "Cien Bolivianos",
        "color_nombre": "Rojo carmesí",
        "color_hex": "#EF4444",
        "color_bg": "rgba(239, 68, 68, 0.14)",
        "personajes": "Juana Azurduy de Padilla, Alejo Calatayud y Antonio José de Sucre",
        "patrimonio": "Casa de la Libertad (Sucre)",
        "fauna_flora": "Paraba frente roja y Patujú",
        "voz": "cien",
    },
    "200_bs": {
        "denominacion": "Bs. 200",
        "titulo": "Doscientos Bolivianos",
        "color_nombre": "Ocre dorado",
        "color_hex": "#EAB308",
        "color_bg": "rgba(234, 179, 8, 0.14)",
        "personajes": "Túpac Katari, Bartolina Sisa y Simón Bolívar",
        "patrimonio": "Tiwanaku (Puerta del Sol)",
        "fauna_flora": "Gato andino y Flor de Kantuta",
        "voz": "doscientos",
    },
}

SVG_ICONS = {
    "logo": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="2" y="6" width="20" height="12" rx="2"/><circle cx="12" cy="12" r="2.5"/><path d="M6 12h.01M18 12h.01"/></svg>',
    "camara": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/><circle cx="12" cy="13" r="4"/></svg>',
    "diagnostico": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 2v4M12 18v4M4.93 4.93l2.83 2.83M16.24 16.24l2.83 2.83M2 12h4M18 12h4M4.93 19.07l2.83-2.83M16.24 7.76l2.83-2.83"/></svg>',
    "metricas": '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "top1": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#10B981" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "margen": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#38BDF8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "certeza": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/></svg>',
    "calidad": '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#A855F7" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/></svg>',
    "personajes": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
    "patrimonio": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 21h18M5 21V7l7-4 7 4v14M9 21v-6h6v6"/></svg>',
    "fauna": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#94A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/></svg>',
}

ESTILOS_CSS = """<style>
header[data-testid="stHeader"] {
  background: transparent;
}
[data-testid="stToolbar"] {
  visibility: hidden;
}
.stApp, [data-testid="stAppViewContainer"] {
  background-color: #0B0F19;
  color: #F8FAFC;
}
[data-testid="stSidebar"] {
  background-color: #111827;
  border-right: 1px solid #1F2937;
}
h1, h2, h3, h4, p, label, span, div {
  color: #F8FAFC;
}
.stCaption, [data-testid="stCaptionContainer"] p {
  color: #94A3B8 !important;
}
div[data-baseweb="tab-list"] {
  background-color: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 12px;
  padding: 0.28rem;
  gap: 0.35rem;
}
button[data-baseweb="tab"] {
  background-color: transparent !important;
  color: #94A3B8 !important;
  border-radius: 9px !important;
  font-weight: 600 !important;
  padding: 0.45rem 0.9rem !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background-color: #1E293B !important;
  color: #10B981 !important;
}
div[role="radiogroup"] {
  background-color: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 12px;
  padding: 0.45rem 0.7rem;
}
div[data-baseweb="select"] > div {
  background-color: #131B2E !important;
  border-color: #1E293B !important;
  color: #F8FAFC !important;
  border-radius: 10px !important;
}
section[data-testid="stFileUploaderDropzone"] {
  background-color: #131B2E !important;
  border: 1px dashed #334155 !important;
  border-radius: 14px !important;
}
div[data-testid="stExpander"] {
  background-color: #131B2E !important;
  border: 1px solid #1E293B !important;
  border-radius: 12px !important;
}
.bv-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  flex-wrap: wrap;
  gap: 0.75rem;
  padding: 1.05rem 1.4rem;
  background: linear-gradient(135deg, #131B2E 0%, #111827 100%);
  border: 1px solid #1E293B;
  border-radius: 16px;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  margin-bottom: 1rem;
}
.bv-brand {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}
.bv-logo-box {
  width: 42px;
  height: 42px;
  display: flex;
  align-items: center;
  justify-content: center;
  border-radius: 12px;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.35);
}
.bv-title {
  margin: 0;
  font-size: 1.55rem;
  font-weight: 800;
  color: #F8FAFC;
  letter-spacing: -0.02em;
}
.bv-subtitle {
  margin: 0.15rem 0 0 0;
  font-size: 0.86rem;
  color: #94A3B8;
}
.bv-pill {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.38rem 0.9rem;
  border-radius: 9999px;
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.35);
  color: #10B981;
  font-size: 0.8rem;
  font-weight: 600;
  white-space: nowrap;
}
.bv-sec-title {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 1.02rem;
  font-weight: 700;
  color: #F8FAFC;
  margin: 0 0 0.7rem 0;
}
.bv-card {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 16px;
  padding: 1.2rem 1.35rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  margin-bottom: 0.9rem;
}
.bv-hero {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 16px;
  padding: 1.25rem 1.4rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35);
  margin-bottom: 0.9rem;
}
.bv-tag {
  display: inline-block;
  padding: 0.24rem 0.75rem;
  border-radius: 9999px;
  font-size: 0.76rem;
  font-weight: 700;
  margin-bottom: 0.55rem;
}
.bv-denom {
  margin: 0;
  font-size: 3.1rem;
  font-weight: 800;
  color: #F8FAFC;
  line-height: 1.05;
  letter-spacing: -0.03em;
}
.bv-denom-sub {
  margin: 0.2rem 0 0.8rem 0;
  font-size: 1.02rem;
  font-weight: 600;
  color: #10B981;
}
.bv-meta-grid {
  display: grid;
  grid-template-columns: 1fr;
  gap: 0.42rem;
  font-size: 0.84rem;
  color: #CBD5E1;
  padding-top: 0.75rem;
  border-top: 1px solid #1E293B;
}
.bv-meta-item {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  color: #CBD5E1;
}
.bv-kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 0.65rem;
  margin-bottom: 0.9rem;
}
.bv-mini-kpi {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 14px;
  padding: 0.75rem 0.85rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
}
.bv-mini-head {
  display: flex;
  align-items: center;
  gap: 0.35rem;
  margin-bottom: 0.25rem;
}
.bv-mini-label {
  margin: 0;
  font-size: 0.73rem;
  font-weight: 600;
  color: #94A3B8;
}
.bv-mini-val {
  margin: 0;
  font-size: 1.15rem;
  font-weight: 800;
  color: #F8FAFC;
}
.bv-alert-ok {
  background: rgba(16, 185, 129, 0.12);
  border: 1px solid rgba(16, 185, 129, 0.35);
  color: #6EE7B7;
  border-radius: 12px;
  padding: 0.78rem 1rem;
  font-size: 0.86rem;
  margin-bottom: 0.9rem;
}
.bv-alert-warn {
  background: rgba(245, 158, 11, 0.12);
  border: 1px solid rgba(245, 158, 11, 0.35);
  color: #FCD34D;
  border-radius: 12px;
  padding: 0.78rem 1rem;
  font-size: 0.86rem;
  margin-bottom: 0.9rem;
}
.bv-swatch {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 14px;
  padding: 0.75rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
  text-align: center;
}
.bv-swatch-color {
  height: 46px;
  border-radius: 10px;
  border: 1px solid rgba(248, 250, 252, 0.12);
  margin-bottom: 0.5rem;
}
.bv-kpi {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 16px;
  padding: 1rem 1.2rem;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.3);
}
.bv-kpi-label {
  font-size: 0.78rem;
  color: #94A3B8;
  margin: 0 0 0.25rem 0;
}
.bv-kpi-value {
  font-size: 1.6rem;
  font-weight: 800;
  color: #10B981;
  margin: 0;
}
.bv-history-item {
  background: #131B2E;
  border: 1px solid #1E293B;
  border-radius: 10px;
  padding: 0.5rem 0.7rem;
  margin-bottom: 0.45rem;
  font-size: 0.8rem;
  color: #F8FAFC;
}
.stButton > button {
  background: linear-gradient(135deg, #10B981 0%, #059669 100%);
  color: #0B0F19;
  border: none;
  border-radius: 10px;
  font-weight: 700;
}
.stButton > button:hover {
  background: linear-gradient(135deg, #34D399 0%, #10B981 100%);
  color: #0B0F19;
}
</style>"""


@st.cache_resource
def cargar_modelo(ruta_modelo: str):
    """Carga y cachea el modelo CNN entrenado en CPU pura."""
    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:
        pass
    return tf.keras.models.load_model(ruta_modelo)


def limpiar_nombre_origen(nombre: str) -> str:
    """Elimina hashes técnicos de Roboflow para mostrar nombres legibles en la UI."""
    sin_rf = re.sub(r"_jpg\.rf\.[0-9a-f]+_anotacion_\d+", "", nombre, flags=re.IGNORECASE)
    sin_ext = re.sub(r"\.(jpg|jpeg|png|webp)$", "", sin_rf, flags=re.IGNORECASE)
    if len(sin_ext) > 28:
        return sin_ext[:25] + "..."
    return sin_ext


def listar_ejemplos_test(limite_por_clase: int = 3) -> list[tuple[str, Path]]:
    """Devuelve pares (etiqueta_limpia, ruta) desde dataset/processed/test."""
    test_dir = PROCESSED_DATA_DIR / "test"
    if not test_dir.exists():
        return []
    ejemplos: list[tuple[str, Path]] = []
    for clase in CLASS_NAMES:
        carpeta = test_dir / clase
        if carpeta.exists():
            archivos = sorted(
                p
                for p in carpeta.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
            )
            denom = INFO_BILLETES[clase]["denominacion"]
            for idx, ruta in enumerate(archivos[:limite_por_clase], start=1):
                ejemplos.append((f"{denom} · Muestra #{idx:02d}", ruta))
    return ejemplos


def preparar_imagen_rgb(imagen: Image.Image) -> Image.Image:
    """Normaliza orientación EXIF y convierte la imagen a RGB."""
    return ImageOps.exif_transpose(imagen).convert("RGB")


def predecir_imagen(modelo, imagen: Image.Image) -> tuple[np.ndarray, int, float]:
    """Prepara la imagen con interpolación bilineal consistente con TensorFlow y predice."""
    imagen_rgb = preparar_imagen_rgb(imagen)
    entrada = imagen_rgb.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
    x = np.expand_dims(np.asarray(entrada, dtype=np.float32), axis=0)
    probs = modelo.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    confianza = float(probs[idx])
    return probs, idx, confianza


def evaluar_calidad_captura(imagen_rgb: np.ndarray | None) -> str:
    """Evalúa nitidez (varianza del Laplaciano) e iluminación media en memoria."""
    if imagen_rgb is None or imagen_rgb.size == 0:
        return "En espera"
    gris = cv2.cvtColor(imagen_rgb, cv2.COLOR_RGB2GRAY)
    brillo = float(np.mean(gris))
    nitidez = float(cv2.Laplacian(gris, cv2.CV_64F).var())
    if brillo < 55.0:
        return "Baja luz"
    if nitidez < 45.0:
        return "Desenfocada"
    return "Óptima"


def calcular_metricas_diagnostico(probs: np.ndarray, imagen_rgb: np.ndarray | None = None) -> dict:
    """Calcula Top-1, margen de separación, índice de certeza y calidad de captura."""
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
        "calidad": evaluar_calidad_captura(imagen_rgb),
    }


def generar_html_header(modelo_disponible: bool) -> str:
    """Genera el HTML del encabezado oscuro con logotipo SVG sin indentación."""
    pill = (
        '<span class="bv-pill">● CPU Pura · Modelo Activo</span>'
        if modelo_disponible
        else '<span class="bv-pill" style="background:rgba(245,158,11,0.12);border-color:rgba(245,158,11,0.35);color:#F59E0B;">● Modelo no encontrado</span>'
    )
    return "\n".join(
        [
            '<div class="bv-header">',
            '<div class="bv-brand">',
            f'<div class="bv-logo-box">{SVG_ICONS["logo"]}</div>',
            "<div>",
            '<h1 class="bv-title">BoliVista-ML</h1>',
            '<p class="bv-subtitle">Computer Vision Studio · CNN desde cero + K-Means CIELAB</p>',
            "</div>",
            "</div>",
            pill,
            "</div>",
        ]
    )


def generar_html_titulo_seccion(icono_key: str, texto: str) -> str:
    """Genera un título de sección con icono SVG sin indentación."""
    return f'<div class="bv-sec-title">{SVG_ICONS[icono_key]}<span>{texto}</span></div>'


def generar_html_hero(clase_pred: str) -> str:
    """Genera la tarjeta numismática principal en modo oscuro sin indentación."""
    info = INFO_BILLETES[clase_pred]
    return "\n".join(
        [
            f'<div class="bv-hero" style="border-top:4px solid {info["color_hex"]};">',
            f'<span class="bv-tag" style="background:{info["color_bg"]};color:{info["color_hex"]};border:1px solid {info["color_hex"]}55;">Color oficial: {info["color_nombre"]}</span>',
            f'<p class="bv-denom">{info["denominacion"]}</p>',
            f'<p class="bv-denom-sub">{info["titulo"]}</p>',
            '<div class="bv-meta-grid">',
            f'<div class="bv-meta-item">{SVG_ICONS["personajes"]}<span><strong>Personajes:</strong> {info["personajes"]}</span></div>',
            f'<div class="bv-meta-item">{SVG_ICONS["patrimonio"]}<span><strong>Patrimonio:</strong> {info["patrimonio"]}</span></div>',
            f'<div class="bv-meta-item">{SVG_ICONS["fauna"]}<span><strong>Fauna y flora:</strong> {info["fauna_flora"]}</span></div>',
            "</div>",
            "</div>",
        ]
    )


def generar_html_kpis_prediccion(metricas: dict) -> str:
    """Genera los 4 mini-KPIs diagnósticos con iconos SVG sin indentación."""
    items = [
        ("top1", "Confianza Top-1", f"{metricas['top1_pct']:.1f}%"),
        ("margen", "Margen Separación", f"Δ {metricas['margen_pct']:.1f}%"),
        ("certeza", "Índice de Certeza", f"{metricas['indice_certeza']:.0f} / 100"),
        ("calidad", "Calidad de Captura", str(metricas["calidad"])),
    ]
    partes = ['<div class="bv-kpi-grid">']
    for icon_k, etiqueta, valor in items:
        partes.extend(
            [
                '<div class="bv-mini-kpi">',
                f'<div class="bv-mini-head">{SVG_ICONS[icon_k]}<p class="bv-mini-label">{etiqueta}</p></div>',
                f'<p class="bv-mini-val">{valor}</p>',
                "</div>",
            ]
        )
    partes.append("</div>")
    return "\n".join(partes)


def crear_figura_probabilidades(probs: np.ndarray, umbral: float) -> go.Figure:
    """Crea una gráfica horizontal interactiva en Plotly para las 5 denominaciones."""
    pares = sorted(
        [(clase, float(probs[i]) * 100.0) for i, clase in enumerate(CLASS_NAMES)],
        key=lambda item: item[1],
        reverse=False,
    )
    etiquetas = [f"{INFO_BILLETES[c]['denominacion']} · {INFO_BILLETES[c]['titulo']}" for c, _ in pares]
    valores = [pct for _, pct in pares]
    colores = [INFO_BILLETES[c]["color_hex"] for c, _ in pares]
    textos = [f"  {pct:.1f}%" for pct in valores]

    fig = go.Figure(
        go.Bar(
            x=valores,
            y=etiquetas,
            orientation="h",
            marker=dict(color=colores, line=dict(color="rgba(248,250,252,0.18)", width=1)),
            text=textos,
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=12),
            hovertemplate="<b>%{y}</b><br>Probabilidad: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=umbral * 100.0,
        line_dash="dash",
        line_color="#F59E0B",
        line_width=1.5,
        annotation_text=f"Umbral {umbral * 100:.0f}%",
        annotation_position="top right",
        annotation_font=dict(color="#F59E0B", size=11),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=265,
        margin=dict(l=8, r=48, t=26, b=8),
        xaxis=dict(
            range=[0, 114],
            showgrid=True,
            gridcolor="rgba(148, 163, 184, 0.12)",
            zeroline=False,
            tickfont=dict(color="#94A3B8", size=11),
            ticksuffix="%",
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(color="#F8FAFC", size=12),
        ),
        showlegend=False,
    )
    return fig


def registrar_historial(origen: str, resultado: str, confianza_pct: float):
    """Agrega una lectura al historial de sesión evitando duplicados consecutivos."""
    entrada = {
        "origen": limpiar_nombre_origen(origen),
        "resultado": resultado,
        "confianza": round(confianza_pct, 1),
    }
    historial = st.session_state.historial
    if not historial or historial[-1] != entrada:
        historial.append(entrada)
        if len(historial) > 15:
            st.session_state.historial = historial[-15:]


def render_diagnostico(
    probs: np.ndarray,
    idx: int,
    confianza: float,
    umbral: float,
    nombre_origen: str,
    voz_automatica: bool,
    metricas: dict,
    chart_key: str,
):
    """Renderiza tarjeta hero, 4 KPIs diagnósticos, alerta semántica, voz y gráfica Plotly."""
    clase_pred = CLASS_NAMES[idx]
    info = INFO_BILLETES[clase_pred]
    confianza_pct = confianza * 100.0
    confianza_alta = confianza >= umbral

    etiqueta_hist = info["denominacion"] if confianza_alta else f"Baja confianza ({info['denominacion']})"
    registrar_historial(nombre_origen, etiqueta_hist, confianza_pct)

    st.markdown(generar_html_hero(clase_pred), unsafe_allow_html=True)
    st.markdown(generar_html_kpis_prediccion(metricas), unsafe_allow_html=True)

    if confianza_alta:
        st.markdown(
            f'<div class="bv-alert-ok"><strong>Confianza alta ({confianza_pct:.1f}%):</strong> supera el umbral configurado ({umbral * 100:.0f}%).</div>',
            unsafe_allow_html=True,
        )
        mensaje_voz = f"Billete de {info['voz']} bolivianos."
    else:
        st.markdown(
            f'<div class="bv-alert-warn"><strong>Confianza moderada o baja ({confianza_pct:.1f}%):</strong> por debajo del umbral ({umbral * 100:.0f}%). Mejora la iluminación o acerca el billete.</div>',
            unsafe_allow_html=True,
        )
        mensaje_voz = (
            f"Confianza baja. Posible billete de {info['voz']} bolivianos. "
            "Intenta capturar otra imagen."
        )

    ahora = time.time()
    clave_audio = f"{nombre_origen}:{clase_pred}:{confianza_pct:.1f}"
    cooldown_ok = (ahora - st.session_state.ultimo_audio_ts) >= 3.5
    if voz_automatica and st.session_state.ultimo_audio != clave_audio and cooldown_ok:
        st.session_state.ultimo_audio = clave_audio
        st.session_state.ultimo_audio_ts = ahora
        err = anunciar(mensaje_voz)
        if err:
            st.warning(err)

    if st.button("🔊 Escuchar denominación", use_container_width=True, key=f"btn_voz_{chart_key}"):
        st.session_state.ultimo_audio_ts = time.time()
        err = anunciar(mensaje_voz)
        if err:
            st.error(err)

    st.markdown(generar_html_titulo_seccion("metricas", "Distribución de probabilidad"), unsafe_allow_html=True)
    fig = crear_figura_probabilidades(probs, umbral)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False}, key=chart_key)


@st.fragment(run_every=0.5)
def render_panel_vivo_fragment(webrtc_ctx, umbral: float, voz_automatica: bool):
    """Fragmento de refresco continuo cada 0.5 s sin reiniciar el stream WebRTC."""
    vp = webrtc_ctx.video_processor
    if vp is None:
        st.markdown(
            '<div class="bv-card"><p style="margin:0;color:#94A3B8;">Presiona <strong>START</strong> en el reproductor de video para iniciar el análisis en tiempo real en CPU.</p></div>',
            unsafe_allow_html=True,
        )
        return

    vp.actualizar_configuracion(umbral=umbral)
    estado_vivo = vp.obtener_estado()
    if estado_vivo.get("clase") is None:
        st.markdown(
            '<div class="bv-card"><p style="margin:0;color:#94A3B8;">Cámara activa. Encuadra un billete boliviano frente a la lente para iniciar la inferencia...</p></div>',
            unsafe_allow_html=True,
        )
        return

    dist = estado_vivo["distribucion"]
    probs = np.array([dist.get(c, 0.0) for c in CLASS_NAMES], dtype=np.float32)
    idx = int(np.argmax(probs))
    confianza = float(estado_vivo["confianza"])
    metricas = estado_vivo.get("kpis") or calcular_metricas_diagnostico(probs, None)

    render_diagnostico(
        probs=probs,
        idx=idx,
        confianza=confianza,
        umbral=umbral,
        nombre_origen="Cámara en tiempo real",
        voz_automatica=voz_automatica,
        metricas=metricas,
        chart_key="plotly_vivo",
    )


def main():
    st.set_page_config(
        page_title="BoliVista-ML | Computer Vision Studio",
        page_icon="💵",
        layout="wide",
    )
    st.markdown(ESTILOS_CSS, unsafe_allow_html=True)

    if "historial" not in st.session_state:
        st.session_state.historial = []
    if "ultimo_audio" not in st.session_state:
        st.session_state.ultimo_audio = None
    if "ultimo_audio_ts" not in st.session_state:
        st.session_state.ultimo_audio_ts = 0.0

    archivo_modelo = MODEL_DIR / "bolivista_cnn.keras"
    modelo_disponible = archivo_modelo.exists()

    st.markdown(generar_html_header(modelo_disponible), unsafe_allow_html=True)

    if not modelo_disponible:
        st.error("No se encontró `models/cnn/bolivista_cnn.keras`. Ejecuta `python -m src.entrenamiento` para generarlo.")
        st.stop()

    modelo = cargar_modelo(str(archivo_modelo))

    with st.sidebar:
        st.subheader("Configuración")
        umbral = st.slider(
            "Umbral de confianza",
            min_value=0.50,
            max_value=0.95,
            value=0.75,
            step=0.05,
            help="Nivel mínimo de probabilidad para aceptar la denominación.",
        )
        voz_automatica = st.toggle(
            "Lectura por voz automática",
            value=False,
            help="Anuncia automáticamente la denominación detectada usando pyttsx3.",
        )

        st.divider()
        st.subheader("Historial reciente")
        if not st.session_state.historial:
            st.caption("Sin lecturas en esta sesión.")
        else:
            for item in reversed(st.session_state.historial[-5:]):
                st.markdown(
                    "\n".join(
                        [
                            '<div class="bv-history-item">',
                            f'<strong>{item["resultado"]}</strong> · <span style="color:#10B981;">{item["confianza"]:.1f}%</span><br>',
                            f'<span style="color:#94A3B8;">{item["origen"]}</span>',
                            "</div>",
                        ]
                    ),
                    unsafe_allow_html=True,
                )
            if st.button("Limpiar historial", use_container_width=True):
                st.session_state.historial = []
                st.rerun()

    tab_id, tab_color, tab_perf = st.tabs(
        [
            "Escáner y Diagnóstico",
            "Laboratorio Cromático (K-Means)",
            "Auditoría y Métricas del Modelo",
        ]
    )

    imagen_actual: Image.Image | None = None
    nombre_origen = "Imagen"
    webrtc_ctx = None

    with tab_id:
        col_izq, col_der = st.columns([1.0, 1.25], gap="large")

        with col_izq:
            st.markdown(generar_html_titulo_seccion("camara", "Captura de Imagen"), unsafe_allow_html=True)
            modo = st.radio(
                "Fuente",
                ["Subir archivo", "Cámara en tiempo real", "Muestras de prueba"],
                horizontal=True,
                label_visibility="collapsed",
                key="modo_captura",
            )

            if modo == "Subir archivo":
                archivo = st.file_uploader(
                    "Selecciona una fotografía (JPG, PNG o WEBP)",
                    type=["jpg", "jpeg", "png", "webp"],
                    key="uploader_billete",
                )
                if archivo is not None:
                    imagen_actual = Image.open(archivo)
                    nombre_origen = limpiar_nombre_origen(archivo.name)

            elif modo == "Cámara en tiempo real":
                webrtc_ctx = webrtc_streamer(
                    key="bolivista-webrtc",
                    mode=WebRtcMode.SENDRECV,
                    video_processor_factory=lambda: ProcesadorBilletesTiempoReal(
                        modelo=modelo, umbral=umbral, cada_n_frames=6
                    ),
                    media_stream_constraints={
                        "video": {"width": 640, "height": 480},
                        "audio": False,
                    },
                    async_processing=True,
                )
                if webrtc_ctx.video_processor is not None:
                    webrtc_ctx.video_processor.actualizar_configuracion(
                        modelo=modelo, umbral=umbral
                    )

                with st.expander("Captura única (foto estática)"):
                    foto = st.camera_input(
                        "Captura el billete frente a la cámara",
                        key="camara_billete",
                    )
                    if foto is not None:
                        imagen_actual = Image.open(foto)
                        nombre_origen = "Captura única"

            else:
                ejemplos = listar_ejemplos_test()
                if not ejemplos:
                    st.warning("No se encontraron imágenes en `dataset/processed/test`.")
                else:
                    opciones = {etiqueta: ruta for etiqueta, ruta in ejemplos}
                    seleccion = st.selectbox("Selecciona una muestra de prueba", list(opciones.keys()))
                    ruta_ej = opciones[seleccion]
                    imagen_actual = Image.open(ruta_ej)
                    nombre_origen = seleccion

            if imagen_actual is not None:
                imagen_vista = preparar_imagen_rgb(imagen_actual)
                st.image(imagen_vista, caption=f"Vista previa · {nombre_origen}", use_container_width=True)

        with col_der:
            st.markdown(generar_html_titulo_seccion("diagnostico", "Diagnóstico en Tiempo Real"), unsafe_allow_html=True)
            if imagen_actual is not None:
                imagen_rgb = preparar_imagen_rgb(imagen_actual)
                probs, idx, confianza = predecir_imagen(modelo, imagen_actual)
                metricas = calcular_metricas_diagnostico(probs, np.asarray(imagen_rgb, dtype=np.uint8))
                render_diagnostico(
                    probs=probs,
                    idx=idx,
                    confianza=confianza,
                    umbral=umbral,
                    nombre_origen=nombre_origen,
                    voz_automatica=voz_automatica,
                    metricas=metricas,
                    chart_key="plotly_estatico",
                )
            elif modo == "Cámara en tiempo real" and webrtc_ctx is not None:
                render_panel_vivo_fragment(webrtc_ctx, umbral, voz_automatica)
            else:
                st.markdown(
                    '<div class="bv-card"><p style="margin:0;color:#94A3B8;">Selecciona una imagen, inicia la cámara en tiempo real o elige una muestra de prueba en el panel izquierdo para iniciar la clasificación.</p></div>',
                    unsafe_allow_html=True,
                )

    with tab_color:
        st.markdown("#### Laboratorio Cromático en espacio CIELAB")
        st.caption(
            "Segmentación no supervisada en memoria para analizar los tonos dominantes y su dispersión cromática."
        )
        k_clusters = st.slider("Número de clústeres cromáticos (K)", min_value=2, max_value=6, value=3, step=1)

        if imagen_actual is None:
            st.markdown(
                '<div class="bv-card"><p style="margin:0;color:#94A3B8;">Carga o selecciona un billete en la pestaña <strong>Escáner y Diagnóstico</strong> para ejecutar el análisis cromático.</p></div>',
                unsafe_allow_html=True,
            )
        else:
            imagen_rgb = preparar_imagen_rgb(imagen_actual)
            imagen_np = np.asarray(imagen_rgb, dtype=np.uint8)
            segmentada_rgb, paleta = crear_mapa_segmentacion(imagen_np, k=k_clusters, es_rgb=True)

            lab_img = cv2.cvtColor(imagen_np, cv2.COLOR_RGB2LAB).astype(np.float32)
            std_l, std_a, std_b = np.std(lab_img.reshape(-1, 3), axis=0)

            d1, d2, d3 = st.columns(3, gap="medium")
            with d1:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Dispersión Luminancia (σ L*)</p><p class="bv-kpi-value">{std_l:.1f}</p></div>',
                    unsafe_allow_html=True,
                )
            with d2:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Dispersión Eje Verde-Rojo (σ a*)</p><p class="bv-kpi-value">{std_a:.1f}</p></div>',
                    unsafe_allow_html=True,
                )
            with d3:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Dispersión Eje Azul-Amarillo (σ b*)</p><p class="bv-kpi-value">{std_b:.1f}</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            c_orig, c_seg = st.columns(2, gap="large")
            with c_orig:
                st.image(imagen_rgb, caption="Imagen original", use_container_width=True)
            with c_seg:
                st.image(segmentada_rgb, caption=f"Mapa segmentado (K = {k_clusters})", use_container_width=True)

            st.markdown("**Paleta dominante**")
            cols_swatch = st.columns(len(paleta))
            for col_sw, item in zip(cols_swatch, paleta):
                with col_sw:
                    st.markdown(
                        "\n".join(
                            [
                                '<div class="bv-swatch">',
                                f'<div class="bv-swatch-color" style="background:{item["hex"]};"></div>',
                                f'<div style="font-size:0.85rem;font-weight:700;color:#F8FAFC;">{item["hex"].upper()}</div>',
                                f'<div style="font-size:0.8rem;color:#94A3B8;">{item["porcentaje"]:.1f}% del área</div>',
                                "</div>",
                            ]
                        ),
                        unsafe_allow_html=True,
                    )

    with tab_perf:
        st.markdown("#### Auditoría y Métricas del Modelo")
        csv_path = REPORT_DIR / "metricas_clasificacion.csv"
        cm_path = REPORT_DIR / "matriz_confusion.png"

        if not csv_path.exists():
            st.warning("No se encontró `reports/metricas_clasificacion.csv`. Ejecuta `python -m src.evaluacion`.")
        else:
            df_metricas = pd.read_csv(csv_path, index_col=0, encoding="utf-8")
            exactitud = float(df_metricas.loc["accuracy", "f1-score"]) * 100.0 if "accuracy" in df_metricas.index else 0.0
            macro_f1 = float(df_metricas.loc["macro avg", "f1-score"]) * 100.0 if "macro avg" in df_metricas.index else 0.0
            soporte_test = int(df_metricas.loc["macro avg", "support"]) if "macro avg" in df_metricas.index else 0

            k1, k2, k3 = st.columns(3, gap="medium")
            with k1:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Exactitud Global</p><p class="bv-kpi-value">{exactitud:.1f}%</p></div>',
                    unsafe_allow_html=True,
                )
            with k2:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Macro F1-Score</p><p class="bv-kpi-value">{macro_f1:.1f}%</p></div>',
                    unsafe_allow_html=True,
                )
            with k3:
                st.markdown(
                    f'<div class="bv-kpi"><p class="bv-kpi-label">Muestras en Test</p><p class="bv-kpi-value">{soporte_test}</p></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<div class="bv-alert-warn"><strong>Nota metodológica sobre el soporte en Test:</strong> en la partición actual de prueba, <code>10_bs</code> cuenta con <strong>1 muestra</strong> y <code>200_bs</code> con <strong>6 muestras</strong>. Estas métricas son preliminares y no garantizan validez estadística definitiva hasta ampliar las capturas independientes de ambas denominaciones.</div>',
                unsafe_allow_html=True,
            )

            df_clases = df_metricas.loc[[c for c in CLASS_NAMES if c in df_metricas.index], ["precision", "recall", "f1-score"]].copy()
            df_clases.index = [INFO_BILLETES[c]["denominacion"] for c in df_clases.index]
            df_clases.columns = ["Precisión", "Recall", "F1-Score"]
            st.markdown("**Comparativa por denominación**")
            st.bar_chart(df_clases)

            col_tbl, col_cm = st.columns([1.05, 1.0], gap="large")
            with col_tbl:
                st.markdown("**Desglose numérico por clase**")
                df_vista = df_metricas.copy()
                df_vista.columns = ["Precisión", "Recall", "F1-Score", "Soporte"]
                st.dataframe(df_vista.round(3), use_container_width=True)
            with col_cm:
                st.markdown("**Matriz de confusión**")
                if cm_path.exists():
                    st.image(str(cm_path), use_container_width=True)
                else:
                    st.info("No se encontró `reports/matriz_confusion.png`.")


if __name__ == "__main__":
    main()
