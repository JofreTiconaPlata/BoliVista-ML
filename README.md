<div align="center">

# 💵 BoliVista-ML

**Sistema multiplataforma de reconocimiento y clasificación de denominaciones de billetes bolivianos mediante visión por computadora y aprendizaje automático.**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-K--Means-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Licencia Dataset](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey?style=for-the-badge)](https://creativecommons.org/licenses/by/4.0/)

*Proyecto académico — Universidad Mayor de San Simón (UMSS), Facultad de Ciencias y Tecnología*  
*Materia: Ciencia de Datos y Machine Learning*

</div>

---

> [!WARNING]
> **Aviso importante:** **BoliVista-ML** es un prototipo experimental de clasificación visual de denominaciones (`10_bs`, `20_bs`, `50_bs`, `100_bs`, `200_bs`). **NO verifica la autenticidad** ni detecta billetes falsificados, y el umbral de confianza (`0.75` por defecto) **advierte** sobre baja certeza, pero no garantiza el rechazo de objetos desconocidos.

---

## 1. Descripción y objetivo

**BoliVista-ML** procesa fotografías o video de billetes bolivianos para identificar su denominación sin utilizar pesos preentrenados externos. El sistema integra dos enfoques de Machine Learning:

1. **Clasificación supervisada (CNN entrenada desde cero en TensorFlow/Keras):** clasifica imágenes en **10, 20, 50, 100 o 200 Bs** (`339.973` parámetros entrenables).
2. **Agrupamiento no supervisado (K-Means en espacio de color CIELAB):** segmenta píxeles por similitud cromática para analizar paletas dominantes sin etiquetas.
3. **Interfaz web interactiva con salida por voz:** aplicación en **Streamlit** con subida de archivos, cámara en tiempo real (WebRTC + captura estática), muestras de prueba, gráficas en **Plotly** y lectura por voz offline (`pyttsx3`).

> [!TIP]
> **No necesitas reentrenar el modelo para usar BoliVista-ML.** El repositorio ya incluye el modelo entrenado [`models/cnn/bolivista_cnn.keras`](models/cnn/bolivista_cnn.keras).

---

## 2. Tecnologías utilizadas

* **Lenguaje:** Python 3.13 (64 bits; compatible con 3.10–3.13).
* **Deep Learning:** TensorFlow / Keras (`2.22.0` verificado en entorno local).
* **Visión por computadora:** OpenCV (`opencv-python`), Pillow (`PIL`).
* **Machine Learning clásico y métricas:** scikit-learn (`KMeans`, `classification_report`, `confusion_matrix`).
* **Datos y visualización:** NumPy, pandas, Matplotlib, Plotly.
* **Interfaz, video y voz:** Streamlit, `streamlit-webrtc`, PyAV (`av`), `pyttsx3`.

---

## 3. Requisitos del sistema

* **Sistemas operativos objetivo:**
  * **Windows 10 y 11 (64 bits)** *(probado localmente en ejecución real)*.
  * **Ubuntu / distribuciones compatibles con Debian (64 bits)** *(verificado mediante configuración de CI; pendiente de ejecución remota)*.
  * **Fedora Workstation (64 bits)** *(compatibilidad esperada con Python 3.10–3.13 y dependencias estándar; no ejecutado localmente ni en CI)*.
* **Arquitectura:** 64 bits (requerida por TensorFlow).
* **Hardware opcional:** cámara web y salida de audio. Si el equipo no dispone de cámara o síntesis de voz, la aplicación inicia y clasifica fotografías normalmente mostrando los resultados en pantalla.

---

## 4. Instalación de Python (si aún no está instalado)

### Windows 10 / 11
1. Descarga el instalador oficial de **Python 3.13 (64-bit)** desde [python.org/downloads](https://www.python.org/downloads/windows/).
2. En la primera pantalla del instalador, marca **"Add python.exe to PATH"**.
3. Verifica en PowerShell o CMD:
   ```powershell
   py -3.13 --version
   ```

### Fedora Workstation
```bash
sudo dnf install python3.13 python3-tkinter espeak-ng git
python3.13 --version
```
*(Si `python3.13` no estuviera disponible en tu versión de Fedora, usa `python3` si corresponde a 3.10–3.13).*

### Ubuntu / Debian
```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip espeak-ng libgl1 libglib2.0-0 git
python3 --version
```

---

## 5. Instalación inicial (una sola vez)

### 1. Clonar el repositorio
```bash
git clone https://github.com/JofreTiconaPlata/BoliVista-ML.git
cd BoliVista-ML
```

### 2. Preparar el entorno virtual e instalar dependencias
El script universal [`setup_env.py`](setup_env.py) detecta el sistema operativo, valida Python de 64 bits, crea `.venv`, instala [`requirements.txt`](requirements.txt) dentro del entorno virtual, ejecuta `pip check` y verifica la carga de TensorFlow y del modelo:

* **Windows (PowerShell / CMD):**
  ```powershell
  py -3.13 setup_env.py
  ```
  *(Si `py` no está disponible, usa `python setup_env.py`)*.
* **Linux (Fedora / Ubuntu / Debian):**
  ```bash
  python3 setup_env.py
  ```

---

## 6. Ejecución cotidiana

### Lanzador universal (recomendado)
Una vez preparado `.venv`, puedes iniciar la aplicación desde cualquier terminal o desde **VS Code** (botón **Run Python File ▶** sobre [`run.py`](run.py)) sin activar manualmente el entorno virtual:

* **Windows:**
  ```powershell
  python run.py
  ```
* **Linux (Fedora / Ubuntu / Debian):**
  ```bash
  python3 run.py
  ```

Se abrirá en tu navegador en `http://localhost:8501`. Para detenerla, presiona `Ctrl+C`.  
Para verificar entorno, dependencias y modelo sin abrir el servidor web:
```bash
python run.py --check
```

### Alternativa de ejecución manual
Con el entorno virtual `.venv` activado:
```bash
python -m streamlit run app/interfaz.py
```

---

## 7. Cámara y síntesis de voz

### Cámara
* La aplicación utiliza `streamlit-webrtc` + PyAV (`av`) y OpenCV ([`app/camara.py`](app/camara.py)) en `http://localhost:8501` (los navegadores requieren `localhost` o `HTTPS` y permiso explícito del usuario para acceder a la webcam).
* Como alternativa sin WebRTC, incluye el desplegable **«Captura única (foto estática)»** (`st.camera_input`) y la carga directa de archivos.
* Si no hay cámara conectada, la aplicación sigue funcionando normalmente con subida de archivos y muestras de prueba.

### Voz offline (`pyttsx3`)
* **Windows:** usa **SAPI5** integrado en el sistema operativo (sin instalación adicional).
* **Linux (Fedora / Ubuntu / Debian):** requiere **eSpeak NG** (`espeak-ng` o `espeak`).
* Si el equipo no cuenta con audio o motor TTS (por ejemplo, servidores o contenedores sin sonido), [`app/voz.py`](app/voz.py) captura el error y la aplicación continúa operando visualmente.

---

## 8. Solución de errores frecuentes

| Problema | Causa probable | Solución |
|---|---|---|
| `python` no se reconoce en Windows | Python no está en el `PATH` | Usa `py -3.13` o reinstala marcando *"Add python.exe to PATH"* |
| `No module named 'src'` | Ejecutaste `python src/entrenamiento.py` | Usa siempre módulo: `python -m src.entrenamiento` o `python -m src.evaluacion` |
| Error al abrir cámara en navegador | Permiso denegado o URL distinta a `localhost`/HTTPS | Abre en `http://localhost:8501` y concede permiso de cámara |
| Error de voz en Linux (`espeak`) | Falta motor TTS nativo | Instala `espeak-ng` (`sudo apt install espeak-ng` o `sudo dnf install espeak-ng`) |
| `Error: el entorno .venv parece dañado` | Creación previa interrumpida | Elimina la carpeta `.venv` manualmente y vuelve a ejecutar `setup_env.py` |

---

## 9. Arquitectura CNN, K-Means y Dataset

```mermaid
flowchart LR
    A["📦 Dataset COCO<br/>(Roboflow bolivianMoneyDetector)"] --> B["✂️ Recortes COCO<br/>src/preparar_recortes.py"]
    B --> C["🖼️ 2.531 recortes<br/>160×160 RGB | train/valid/test"]
    C --> D["🧠 CNN desde cero<br/>src/cnn.py (339.973 params)"]
    C --> E["🎨 K-Means CIELAB<br/>src/kmeans.py"]
    D --> F["📊 Evaluación en test<br/>src/evaluacion.py (86 muestras)"]
    D & E --> G["🖥️ Interfaz Streamlit + Voz<br/>run.py -> app/interfaz.py"]
```

* **CNN propia (`bolivista_cnn_desde_cero`, [`src/cnn.py`](src/cnn.py)):** entrada `160×160×3`, reescalado `1/255`, aumento de datos en entrenamiento (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`), 4 bloques `Conv2D + MaxPooling2D` (`32 → 64 → 128 → 192` filtros, kernel `3×3`, `ReLU`), `GlobalAveragePooling2D`, `Dense(128, relu)`, `Dropout(0.35)` y `Dense(5, softmax)`. Total: **339.973 parámetros entrenables**.
* **Entrenamiento ([`src/entrenamiento.py`](src/entrenamiento.py)):** `Adam(1e-3)`, `categorical_crossentropy`, `EarlyStopping(patience=5)`, `ModelCheckpoint` y `class_weight` compensatorio para `200_bs` respecto a `20_bs`.
* **K-Means ([`src/kmeans.py`](src/kmeans.py)):** convierte la imagen `160×160` de BGR a **CIELAB**, muestrea hasta `10.000` píxeles (`default_rng(42)`) y ejecuta `KMeans` (`k=3` por defecto, configurable `2..6` en la interfaz) para obtener segmentación y paleta dominante.
* **Dataset ([`dataset/processed/`](dataset/processed/)):** **2.531 recortes** distribuidos en `train` (`2.355`), `valid` (`90`) y `test` (`86`), sin duplicados entre particiones.

---

## 10. Resultados y limitaciones

Evaluación independiente ejecutada con [`src/evaluacion.py`](src/evaluacion.py) sobre **86 recortes** de `dataset/processed/test` ([`reports/metricas_clasificacion.csv`](reports/metricas_clasificacion.csv)):

| Clase | Precisión | Recall | F1-score | Soporte |
|---|---:|---:|---:|---:|
| `10_bs` | 0.167 | 1.000 | 0.286 | 1 |
| `20_bs` | 0.938 | 0.682 | 0.789 | 22 |
| `50_bs` | 1.000 | 0.968 | 0.984 | 31 |
| `100_bs` | 0.839 | 1.000 | 0.912 | 26 |
| `200_bs` | 1.000 | 0.500 | 0.667 | 6 |
| **Exactitud global (`accuracy`)** | — | — | **0.872 (87,21 % — 75/86)** | **86** |
| **Promedio macro (`macro avg`)** | 0.789 | 0.830 | **0.728** | 86 |
| **Promedio ponderado (`weighted avg`)** | 0.926 | 0.872 | **0.882** | 86 |

* **Limitaciones:** `10_bs` cuenta con 1 sola muestra en `test` y `200_bs` con 6; el modelo clasifica únicamente sobre 5 clases cerradas; no verifica autenticidad de billetes.

---

## 11. Pruebas automatizadas y CI

* **Pruebas locales:**
  ```bash
  python -m unittest discover -s tests -p "test_*.py" -v
  ```
* **Workflow CI (`.github/workflows/ci.yml`):** preparado para ejecutarse en `windows-latest` y `ubuntu-latest` con Python `3.13` (sin requerir cámara ni audio). *Nota: las pruebas en Ubuntu no equivalen automáticamente a validación en Fedora.*

---

## 12. Estructura del proyecto

```text
BoliVista-ML/
├── .github/workflows/ci.yml     # CI multiplataforma (Windows / Ubuntu)
├── app/
│   ├── camara.py                # Procesador WebRTC en CPU + detección de ROI Canny
│   ├── interfaz.py              # Interfaz web en Streamlit (3 pestañas y Plotly)
│   └── voz.py                   # Síntesis de voz offline con pyttsx3
├── dataset/
│   ├── processed/               # 2.531 recortes organizados en train / valid / test
│   └── raw/                     # Carpeta opcional para fotografías propias
├── docs/                        # Documentación académica APA 7 e informe Word
├── models/cnn/
│   └── bolivista_cnn.keras      # Modelo CNN entrenado incluido (339.973 params)
├── reports/
│   ├── matriz_confusion.png     # Matriz de confusión 5×5 sobre test
│   └── metricas_clasificacion.csv
├── src/
│   ├── cnn.py                   # Arquitectura CNN desde cero
│   ├── config.py                # Rutas, clases e hiperparámetros globales
│   ├── entrenamiento.py         # Entrenamiento con class_weight y callbacks
│   ├── evaluacion.py            # Evaluación independiente y generación de reportes
│   ├── inspeccionar_dataset.py  # Conteo de imágenes y anotaciones COCO
│   ├── kmeans.py                # Agrupamiento por color en espacio CIELAB
│   ├── preparar_recortes.py     # Extracción de bounding boxes COCO
│   └── preprocesamiento.py      # Carga de particiones train / valid / test
├── tests/
│   └── test_portabilidad.py     # Pruebas de portabilidad, inferencia y K-Means
├── main.py                      # Verificación rápida CLI
├── run.py                       # Lanzador universal (Windows / Linux / VS Code)
├── setup_env.py                 # Instalador reproducible del entorno .venv
├── requirements.txt             # Dependencias multiplataforma
└── README.md
```

---

## 13. Procedimiento de demostración universitaria

1. Inicia la aplicación con `python run.py` (o `python3 run.py` en Linux).
2. En la pestaña **Escáner y Diagnóstico**, demuestra primero con **Muestras de prueba** o **Subir archivo** (billetes centrados de 50 Bs y 100 Bs).
3. Si utilizas **Cámara en tiempo real**, coloca el billete plano sobre una superficie lisa con buena iluminación blanca y encuádralo en el marco.
4. Muestra el **Laboratorio Cromático (K-Means)** y finaliza en **Auditoría y Métricas del Modelo** explicando el 87,21 % de exactitud y las limitaciones en `10_bs` y `200_bs`.

---

## 👥 Equipo de desarrollo

* **Jose Aima Lupa**
* **Jofre Ticona Plata**
* **Wilber Lancea Mamani**
* **Diego Cesar Cerezo Felipez**

Docente: **Lic. Patricia Rodríguez Bilbao** — *Universidad Mayor de San Simón (UMSS)*
