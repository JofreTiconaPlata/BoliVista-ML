<div align="center">

# 💵 BoliVista-ML

**Sistema de reconocimiento y clasificación de denominaciones de billetes bolivianos mediante visión por computadora y aprendizaje automático.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Licencia Dataset](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

*Proyecto académico — Universidad Mayor de San Simón (UMSS), Facultad de Ciencias y Tecnología*  
*Materia: Ciencia de Datos y Machine Learning*

</div>

---

> [!WARNING]
> **Aviso importante:** **BoliVista-ML** es un prototipo experimental de clasificación visual de denominaciones (`10_bs`, `20_bs`, `50_bs`, `100_bs`, `200_bs`). **NO verifica la autenticidad** de los billetes ni debe utilizarse como herramienta financiera.

---

## 📖 ¿Qué hace BoliVista-ML?

**BoliVista-ML** procesa fotografías de billetes bolivianos para identificar su denominación sin utilizar pesos preentrenados externos. El sistema integra dos enfoques de Machine Learning:

1. **Clasificación supervisada (CNN desde cero en TensorFlow/Keras):** identifica si una imagen corresponde a un billete de **10, 20, 50, 100 o 200 Bs**.
2. **Agrupamiento no supervisado (K-Means en espacio de color CIELAB):** segmenta y agrupa píxeles por similitud cromática para explorar patrones visuales sin etiquetas.
3. **Interfaz interactiva con salida por voz:** aplicación web en **Streamlit** que permite subir una foto o capturarla con cámara web, muestra la probabilidad asignada y anuncia el resultado mediante síntesis de voz offline (`pyttsx3`).

---

## ⚙️ ¿Cómo funciona? (Flujo del sistema)

```mermaid
flowchart LR
    A["📦 Dataset COCO<br/>(Roboflow / Fotos propias)"] --> B["✂️ Extracción de recortes<br/>src/preparar_recortes.py"]
    B --> C["🖼️ Preprocesamiento<br/>160×160 RGB | train/valid/test"]
    C --> D["🧠 CNN desde cero<br/>src/cnn.py + src/entrenamiento.py"]
    C --> E["🎨 K-Means (CIELAB)<br/>src/kmeans.py"]
    D --> F["📊 Evaluación independiente<br/>src/evaluacion.py"]
    D --> G["🖥️ Interfaz Streamlit + Voz<br/>app/interfaz.py + app/voz.py"]
```

### 1. Preparación de datos
* El dataset base proviene de [bolivianMoneyDetector (Roboflow Universe)](https://universe.roboflow.com/pruebas-ronf8/bolivianmoneydetector) bajo licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), con **1.705 imágenes** y **2.531 recortes** anotados en formato COCO (`train`: 2.355, `valid`: 90, `test`: 86).
* [`src/preparar_recortes.py`](src/preparar_recortes.py) lee `_annotations.coco.json`, recorta cada región anotada e ignora la supercategoría `bank-notes`, organizando los recortes en `dataset/processed/{train,valid,test}/<denominacion>/`.
* [`src/preprocesamiento.py`](src/preprocesamiento.py) prioriza `dataset/raw/` si cuenta con las particiones `train`, `valid` y `test`; en caso contrario, carga automáticamente `dataset/processed/`.

### 2. Modelos utilizados

#### 🧠 Modelo Supervisado: CNN propia (`bolivista_cnn_desde_cero`)
Definida en [`src/cnn.py`](src/cnn.py) e inicializada desde cero:
* **Entrada:** `160 × 160 × 3` (RGB) con reescalado `1/255`.
* **Aumento de datos integrado:** `RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)` y `RandomContrast(0.10)`.
* **Extractor convolucional:** 4 bloques `Conv2D` (`32 → 64 → 128 → 192` filtros, kernel `3×3`, activación `ReLU`) seguidos de `MaxPooling2D`.
* **Clasificador:** `GlobalAveragePooling2D` → `Dense(128, relu)` → `Dropout(0.35)` → `Dense(5, softmax)`.
* **Entrenamiento ([`src/entrenamiento.py`](src/entrenamiento.py)):** optimizador `Adam(1e-3)`, pérdida `categorical_crossentropy`, `EarlyStopping(patience=5)` y `ModelCheckpoint`. Se aplica ponderación de clase (`class_weight`) sobre `200_bs` respecto a `20_bs` para compensar el desbalance y reducir confusiones entre ambas denominaciones.

#### 🎨 Modelo No Supervisado: K-Means por color (`CIELAB`)
Definido en [`src/kmeans.py`](src/kmeans.py):
* Redimensiona la imagen a `160 × 160` y la convierte de `BGR` a espacio **CIELAB** (`cv2.COLOR_BGR2LAB`).
* Toma una muestra reproducible (`max_muestras = 10000`) y ejecuta `KMeans` (`k = 3`, `n_init = 10`, `random_state = 42`) mediante `agrupar_colores()` y `crear_mapa_segmentacion()`.

### 3. Interfaz gráfica interactiva
[`app/interfaz.py`](app/interfaz.py) ofrece una experiencia visual organizada en **3 pestañas**:
* **💵 Identificar Billete:** permite subir fotos, abrir el **explorador nativo de archivos** del sistema anfitrión, usar la **cámara web** o probar con ejemplos guardados. Muestra el resultado con barra comparativa entre las 5 denominaciones, sensibilidad ajustable (`0.75` por defecto), historial de sesión y lectura por voz con [`app/voz.py`](app/voz.py) (`pyttsx3`).
* **🎨 Colores del Billete:** segmenta la imagen con K-Means (`k = 2..6`) y muestra la paleta de colores predominantes.
* **📈 Rendimiento y Datos:** presenta de forma visual cómo funciona el detector, el conteo del dataset y las métricas/matriz de confusión.

---

## 📊 Métricas y resultados actuales

Evaluación ejecutada con [`src/evaluacion.py`](src/evaluacion.py) sobre el conjunto de prueba independiente (**86 recortes** de `dataset/processed/test`):

| Clase | Precisión | Recall | F1-score | Soporte |
|---|---:|---:|---:|---:|
| `10_bs` | 0.167 | 1.000 | 0.286 | 1 |
| `20_bs` | 0.938 | 0.682 | 0.789 | 22 |
| `50_bs` | 1.000 | 0.968 | 0.984 | 31 |
| `100_bs` | 0.839 | 1.000 | 0.912 | 26 |
| `200_bs` | 1.000 | 0.500 | 0.667 | 6 |
| **Exactitud global (`accuracy`)** | — | — | **0.872 (87.2 %)** | **86** |
| **Promedio macro (`macro avg`)** | 0.789 | 0.830 | **0.728** | 86 |
| **Promedio ponderado (`weighted avg`)** | 0.926 | 0.872 | **0.882** | 86 |

<div align="center">
  <img src="reports/matriz_confusion.png" alt="Matriz de confusión de BoliVista-ML" width="540" />
  <br />
  <sub><em>Matriz de confusión obtenida sobre los 86 recortes de prueba (<a href="reports/metricas_clasificacion.csv">ver CSV completo</a>).</em></sub>
</div>

> [!NOTE]
> En el conjunto de prueba de Roboflow, `10_bs` cuenta con **1 sola muestra** y `200_bs` con **6 muestras**, por lo que estas métricas son preliminares y no garantizan el mismo desempeño en capturas reales con cámara sin ampliar el dataset propio.

---

## 🚀 Instalación y uso (Windows / Linux / VS Code)

### Requisitos previos
* **Python 3.13**
* **Git**

### 1. Clonar el repositorio
```bash
git clone https://github.com/JofreTiconaPlata/BoliVista-ML.git
cd BoliVista-ML
```

### 2. Crear entorno virtual e instalar dependencias

**En Windows (PowerShell):**
```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**En Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Ejecutar la aplicación en un solo comando
Una vez instaladas las dependencias, puedes iniciar la aplicación directamente desde la terminal o desde **VS Code** (botón **Run Python File ▶** sobre `run.py`), sin necesidad de activar manualmente el entorno virtual:

```bash
# Windows
python run.py

# Linux / macOS
python3 run.py
```

`run.py` detecta automáticamente `.venv`, verifica el modelo y las dependencias, y abre la interfaz en `http://localhost:8501`.  
Para validar únicamente la configuración sin abrir el navegador:
```bash
python run.py --check
```

### 4. Comandos alternativos (opcional)
```bash
# Verificación rápida de configuración
python main.py

# Ejecutar Streamlit directamente (con el entorno virtual activado)
streamlit run app/interfaz.py
```

### 5. Flujo completo de entrenamiento y evaluación (opcional)
Si deseas inspeccionar anotaciones COCO, regenerar recortes o reentrenar con fotografías propias en `dataset/raw/`:
```powershell
# (Opcional) Inspeccionar dataset COCO de Roboflow
python -m src.inspeccionar_dataset

# (Opcional) Extraer recortes COCO a dataset/processed/
python -m src.preparar_recortes

# Entrenar la CNN desde cero y guardar models/cnn/bolivista_cnn.keras
python -m src.entrenamiento

# Evaluar en el conjunto de prueba y generar reportes en reports/
python -m src.evaluacion
```

---

## 🗂️ Estructura del proyecto

```text
BoliVista-ML/
├── app/
│   ├── camara.py                # Módulo reservado para captura directa con OpenCV
│   ├── interfaz.py              # Interfaz web en Streamlit
│   └── voz.py                   # Síntesis de voz offline con pyttsx3
├── dataset/
│   ├── processed/               # Recortes organizados en train / valid / test
│   └── raw/                     # Carpeta para fotografías propias por denominación
├── docs/
│   ├── DOCUMENTACION_PROYECTO_APA7.md   # Documentación universitaria (APA 7)
│   └── DOCUMENTACION_PROYECTO_APA7.pdf  # Versión PDF lista para entrega
├── models/
│   ├── cnn/bolivista_cnn.keras  # Modelo CNN entrenado incluido para pruebas
│   └── kmeans/                  # Directorio reservado para modelos K-Means
├── reports/
│   ├── matriz_confusion.png     # Matriz de confusión del conjunto de prueba
│   └── metricas_clasificacion.csv # Reporte tabular de clasificación
├── src/
│   ├── cnn.py                   # Arquitectura CNN desde cero
│   ├── config.py                # Rutas, clases e hiperparámetros globales
│   ├── entrenamiento.py         # Entrenamiento con class_weight y callbacks
│   ├── evaluacion.py            # Evaluación y generación de reportes
│   ├── inspeccionar_dataset.py  # Conteo de imágenes y anotaciones COCO
│   ├── kmeans.py                # Agrupamiento por color en espacio CIELAB
│   ├── preparar_recortes.py     # Extracción de bounding boxes COCO
│   └── preprocesamiento.py      # Carga de particiones train / valid / test
├── main.py                      # Verificación rápida de configuración
├── run.py                       # Lanzador multiplataforma (Windows / Linux)
├── requirements.txt             # Dependencias del proyecto
└── README.md
```

---

## 📚 Documentación académica (APA 7)

Para consultar la documentación técnica completa a nivel universitario (marco teórico, ingeniería, arquitectura detallada, análisis de resultados, limitaciones y referencias en formato **APA 7.ª edición**), revisa:

👉 **[Documentación completa del proyecto — APA 7 (Markdown)](docs/DOCUMENTACION_PROYECTO_APA7.md)** | **[Descargar PDF (APA 7)](docs/DOCUMENTACION_PROYECTO_APA7.pdf)**

---

## 👥 Equipo de desarrollo

* **Jose Aima Lupa**
* **Jofre Ticona Plata**
* **Wilber Lancea Mamani**
* **Diego Cesar Cerezo Felipez**

Docente: **Lic. Patricia Rodríguez Bilbao** — *Universidad Mayor de San Simón (UMSS)*
