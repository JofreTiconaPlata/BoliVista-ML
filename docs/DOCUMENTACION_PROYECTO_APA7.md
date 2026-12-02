# Reconocimiento y Clasificación de Denominaciones de Billetes Bolivianos Mediante Visión por Computadora: Proyecto BoliVista-ML

**Autores:**  
Jose Aima Lupa  
Jofre Ticona Plata  
Wilber Lancea Mamani  
Diego Cesar Cerezo Felipez  

**Institución:** Facultad de Ciencias y Tecnología, Universidad Mayor de San Simón (UMSS)  
**Asignatura:** Ciencia de Datos y Machine Learning  
**Docente:** Lic. Patricia Rodríguez Bilbao  
**Fecha:** Diciembre de 2026  

---

## Resumen

El presente documento describe el diseño, la implementación y la evaluación preliminar del proyecto **BoliVista-ML**, un prototipo de visión por computadora orientado al reconocimiento de denominaciones de billetes bolivianos (`10_bs`, `20_bs`, `50_bs`, `100_bs` y `200_bs`) a partir de imágenes digitales. El sistema combina dos enfoques de aprendizaje automático desarrollados en Python: una red neuronal convolucional (CNN) entrenada desde cero mediante TensorFlow y Keras para clasificación supervisada, y un algoritmo de agrupamiento K-Means en espacio de color CIELAB implementado con `scikit-learn` para el análisis no supervisado de similitudes cromáticas. Adicionalmente, se integra una interfaz web interactiva en Streamlit acompañada de síntesis de voz offline mediante `pyttsx3`. La evaluación independiente realizada sobre 86 recortes de prueba del conjunto *bolivianMoneyDetector* alcanzó una exactitud global del 87.2 % (*macro F1* = 0.728), evidenciando un desempeño sólido en las denominaciones de 50 y 100 bolivianos y limitaciones asociadas al desbalance de muestras en 10 y 200 bolivianos.

*Palabras clave:* visión por computadora, clasificación de imágenes, redes neuronales convolucionales, K-Means, billetes bolivianos, aprendizaje automático.

---

## 1. Introducción

La visión por computadora constituye una rama de la inteligencia artificial dedicada a procesar, analizar e interpretar información contenida en imágenes y secuencias de video digitales (Szeliski, 2022). En escenarios cotidianos, el reconocimiento automático de papel moneda presenta aplicaciones relevantes en accesibilidad para personas con discapacidad visual y en automatización de procesos de conteo.

El proyecto **BoliVista-ML** surge en el marco de la asignatura *Ciencia de Datos y Machine Learning* con el propósito de construir un prototipo funcional capaz de identificar cinco denominaciones vigentes del cono monetario boliviano: 10, 20, 50, 100 y 200 bolivianos. A diferencia de soluciones basadas en transferencia de aprendizaje (*transfer learning*), la arquitectura supervisada fue diseñada e inicializada desde cero con el fin de comprender y validar el comportamiento completo del flujo de aprendizaje profundo, complementándose con una técnica no supervisada (K-Means) para explorar la separabilidad cromática de los billetes.

Es fundamental delimitar el alcance del sistema: **BoliVista-ML** es un prototipo académico de clasificación de denominaciones y **no constituye un sistema de verificación de autenticidad ni de detección de billetes falsos**.

---

## 2. Objetivos

### 2.1. Objetivo General

Desarrollar e implementar un prototipo de visión por computadora basado en aprendizaje supervisado y no supervisado capaz de reconocer y clasificar imágenes de billetes bolivianos de 10, 20, 50, 100 y 200 bolivianos, integrando una interfaz accesible con retroalimentación visual y auditiva.

### 2.2. Objetivos Específicos

1. Organizar y auditar un conjunto de datos estructurado en particiones independientes de entrenamiento (`train`), validación (`valid`) y prueba (`test`), extrayendo recortes limpios a partir de anotaciones en formato COCO.
2. Diseñar, entrenar y evaluar una red neuronal convolucional (CNN) desde cero en TensorFlow/Keras para la clasificación de las cinco denominaciones monetarias.
3. Implementar un módulo de agrupamiento no supervisado mediante K-Means sobre características de color en el espacio CIELAB para analizar la agrupación visual sin etiquetas.
4. Mitigar el desbalance entre denominaciones visualmente propensas a confusión mediante ponderación de clases durante el entrenamiento.
5. Desplegar una interfaz interactiva en Streamlit que permita cargar fotografías o capturarlas mediante cámara web e incorporar salida por voz offline.

---

## 3. Marco Teórico

### 3.1. Visión por Computadora y Preprocesamiento de Imágenes

Una imagen digital RGB se representa computacionalmente como un tensor tridimensional de dimensiones $H \times W \times 3$, donde cada píxel almacena intensidades en los canales rojo, verde y azul. Antes de alimentar un modelo neuronal, las imágenes requieren estandarización espacial y numérica (Goodfellow et al., 2016). En **BoliVista-ML**, cada entrada se redimensiona a $160 \times 160$ píxeles y se normaliza al intervalo $[0, 1]$ mediante un factor de escala $1/255$.

### 3.2. Redes Neuronales Convolucionales (CNN)

Las redes neuronales convolucionales son arquitecturas de aprendizaje profundo diseñadas específicamente para datos con estructura de rejilla, como las imágenes digitales (LeCun et al., 2015). Sus componentes fundamentales incluyen:

* **Capas convolucionales (`Conv2D`):** aplican filtros aprendibles para extraer patrones locales como bordes, texturas y motivos gráficos.
* **Capas de agrupación (`MaxPooling2D` y `GlobalAveragePooling2D`):** reducen progresivamente la dimensionalidad espacial de los mapas de características, disminuyendo el número de parámetros y aportando invarianza ante traslaciones menores.
* **Regularización (`Dropout`) y aumento de datos:** técnicas orientadas a reducir el sobreajuste (*overfitting*) mediante transformaciones geométricas y fotométricas aleatorias en entrenamiento y desactivación estocástica de neuronas.

### 3.3. Aprendizaje No Supervisado y K-Means en Espacio CIELAB

El aprendizaje no supervisado analiza datos sin utilizar etiquetas durante la fase de ajuste. El algoritmo **K-Means** particiona un conjunto de observaciones en $K$ grupos minimizando la suma de las distancias cuadradas respecto a los centroides de cada clúster (MacQueen, 1967).

Dado que los billetes bolivianos presentan colores dominantes diferenciados por denominación, el módulo no supervisado transforma las imágenes del espacio BGR al espacio perceptualmente uniforme **CIELAB** ($L^*a^*b^*$), separando la luminancia ($L^*$) de los componentes cromáticos ($a^*$ y $b^*$), lo que favorece la agrupación por tono con menor sensibilidad a variaciones de brillo.

### 3.4. Métricas de Evaluación

Para evaluar el desempeño del clasificador supervisado sobre el conjunto de prueba independiente se emplean métricas estándar de clasificación multiclase (scikit-learn developers, 2024): exactitud global (*accuracy*), precisión (*precision*), exhaustividad (*recall*), puntuación $F_1$ (*F1-score*), sus promedios *macro* y *ponderado*, y la matriz de confusión.

---

## 4. Metodología e Ingeniería del Sistema

### 4.1. Stack Tecnológico

La Tabla 1 resume las herramientas y bibliotecas empleadas en la construcción del proyecto.

**Tabla 1**  
*Herramientas y bibliotecas utilizadas en BoliVista-ML*

| Herramienta / Biblioteca | Versión / Entorno | Función dentro del proyecto |
|---|---|---|
| Python | 3.13 | Lenguaje base para procesamiento, modelado y aplicación |
| TensorFlow / Keras | 2.21 (entorno local) | Construcción, entrenamiento y serialización de la CNN |
| scikit-learn | Última compatible | Implementación de K-Means y cálculo de métricas |
| OpenCV (`opencv-python`) | Última compatible | Lectura de imágenes, recortes COCO y conversión BGR a CIELAB |
| Pillow & NumPy | Última compatible | Manipulación matricial y preparación de entradas |
| Pandas & Matplotlib | Última compatible | Exportación de métricas CSV y graficación de matriz de confusión |
| Streamlit | Última compatible | Interfaz web interactiva para carga de imagen y cámara |
| `pyttsx3` | Última compatible | Síntesis de voz offline para anunciar la denominación |

*Nota.* Elaboración propia con base en `requirements.txt` y los módulos en `src/` y `app/`.

### 4.2. Arquitectura de Directorios

El proyecto separa responsabilidades en módulos de código fuente (`src/`), interfaz de usuario (`app/`), datos (`dataset/`), pesos entrenados (`models/`) y reportes (`reports/`), como se detalla en la Tabla 2.

**Tabla 2**  
*Organización modular del repositorio BoliVista-ML*

| Ruta | Responsabilidad principal |
|---|---|
| `src/config.py` | Centralización de rutas, clases (`10_bs` a `200_bs`) e hiperparámetros (`IMAGE_SIZE=160`, `BATCH_SIZE=32`, `EPOCHS=20`, `SEED=42`) |
| `src/inspeccionar_dataset.py` | Auditoría de archivos COCO (`_annotations.coco.json`) por partición y categoría |
| `src/preparar_recortes.py` | Extracción de regiones de interés (*bounding boxes*) hacia `dataset/processed/` |
| `src/preprocesamiento.py` | Carga de particiones independientes `train`, `valid` y `test` en `tf.data.Dataset` |
| `src/cnn.py` | Definición y compilación de la arquitectura `bolivista_cnn_desde_cero` |
| `src/entrenamiento.py` | Entrenamiento con ponderación de `200_bs`, `EarlyStopping` y `ModelCheckpoint` |
| `src/evaluacion.py` | Evaluación independiente en `test` y generación de CSV y matriz de confusión |
| `src/kmeans.py` | Agrupamiento no supervisado de píxeles en CIELAB (`agrupar_colores`, `crear_mapa_segmentacion`) |
| `app/interfaz.py` | Aplicación web en Streamlit con umbral de decisión $\ge 0.75$ |
| `app/voz.py` | Módulo de síntesis de voz offline con manejo de excepciones |
| `app/camara.py` | Módulo base reservado para futura captura continua con OpenCV |

*Nota.* Elaboración propia a partir de la estructura actual del repositorio.

### 4.3. Conjunto de Datos y Preparación de Recortes

Se utilizó como base el conjunto *bolivianMoneyDetector* en formato COCO publicado en Roboflow Universe bajo licencia CC BY 4.0 (Roboflow Universe, 2024). El conjunto original contiene 1.705 fotografías distribuidas en 1.575 de entrenamiento, 65 de validación y 65 de prueba. Mediante `src/preparar_recortes.py` se extrajeron únicamente las anotaciones correspondientes a las cinco denominaciones monetarias (descartando la categoría genérica `bank-notes`), obteniendo un total de **2.531 recortes**, cuya distribución se muestra en la Tabla 3.

**Tabla 3**  
*Distribución de recortes extraídos por partición y denominación en `dataset/processed/`*

| Denominación | Entrenamiento (`train`) | Validación (`valid`) | Prueba (`test`) | Total |
|---|---:|---:|---:|---:|
| `10_bs` | 93 | 4 | 1 | 98 |
| `20_bs` | 738 | 27 | 22 | 787 |
| `50_bs` | 729 | 21 | 31 | 781 |
| `100_bs` | 606 | 29 | 26 | 661 |
| `200_bs` | 189 | 9 | 6 | 204 |
| **Total** | **2.355** | **90** | **86** | **2.531** |

*Nota.* Datos obtenidos de la ejecución de `src/preparar_recortes.py` sobre *bolivianMoneyDetector*. Nótese que las particiones respetan la separación original de Roboflow para evitar fuga de información entre conjuntos, aunque presentan un marcado desbalance en `10_bs` y `200_bs`.

El módulo `src/preprocesamiento.py` implementa la función `cargar_datasets()`, la cual prioriza `dataset/raw/` cuando existen las tres subcarpetas (`train`, `valid`, `test`) completas y recurre automáticamente a `dataset/processed/` en caso contrario.

### 4.4. Diseño del Modelo Supervisado (CNN)

La arquitectura `bolivista_cnn_desde_cero` (`src/cnn.py`) procesa tensores de entrada de $160 \times 160 \times 3$ sin pesos preentrenados. Incorpora una etapa de aumento de datos dentro del grafo de Keras (`RandomFlip("horizontal")`, `RandomRotation(0.08)`, `RandomZoom(0.10)`, `RandomContrast(0.10)`) activa únicamente durante el entrenamiento, seguida de cuatro bloques convolucionales con incremento progresivo de filtros, agregación global y una cabeza densa regularizada (Tabla 4).

**Tabla 4**  
*Especificación por capas de la arquitectura `bolivista_cnn_desde_cero`*

| Etapa | Capa / Operación | Parámetros principales |
|---|---|---|
| Entrada y escala | `Input` + `Rescaling` | Forma $(160, 160, 3)$, escala $1/255$ |
| Aumento de datos | Flip, Rotation, Zoom, Contrast | Horizontal; rotación $0.08$; zoom $0.10$; contraste $0.10$ |
| Bloque 1 | `Conv2D` + `MaxPooling2D` | 32 filtros, kernel $3 \times 3$, `padding="same"`, `ReLU` |
| Bloque 2 | `Conv2D` + `MaxPooling2D` | 64 filtros, kernel $3 \times 3$, `padding="same"`, `ReLU` |
| Bloque 3 | `Conv2D` + `MaxPooling2D` | 128 filtros, kernel $3 \times 3$, `padding="same"`, `ReLU` |
| Bloque 4 | `Conv2D` + `MaxPooling2D` | 192 filtros, kernel $3 \times 3$, `padding="same"`, `ReLU` |
| Agregación | `GlobalAveragePooling2D` | Vector de 192 características |
| Clasificación | `Dense` + `Dropout` + `Dense` | 128 neuronas (`ReLU`); `Dropout(0.35)`; 5 neuronas (`softmax`) |

*Nota.* Compilada con optimizador Adam ($\alpha = 10^{-3}$), función de pérdida `categorical_crossentropy` y métrica `accuracy`.

Durante el entrenamiento (`src/entrenamiento.py`), se observó confusión entre los billetes de 20 Bs y 200 Bs debido a la menor cantidad de muestras de `200_bs`. Para compensarlo, `calcular_pesos_clase()` asigna a `200_bs` un peso proporcional al cociente `conteos["20_bs"] / conteos["200_bs"]`, manteniendo peso `1.0` para el resto de clases. El entrenamiento emplea `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)` y `ModelCheckpoint` para conservar el mejor modelo en `models/cnn/bolivista_cnn.keras`.

### 4.5. Diseño del Modelo No Supervisado (K-Means)

El módulo `src/kmeans.py` implementa dos funciones principales: `agrupar_colores(ruta_imagen, k=3, max_muestras=10000)` y `crear_mapa_segmentacion(ruta_imagen, k=3)`. Cada imagen se redimensiona a $160 \times 160$ y se convierte al espacio CIELAB. Posteriormente, se muestrean de forma reproducible hasta 10.000 píxeles (`default_rng(42)`) y se ajusta `KMeans(n_clusters=k, random_state=42, n_init=10)` para obtener los centroides cromáticos predominantes y el mapa espacial de segmentación.

---

## 5. Resultados y Discusión

### 5.1. Evaluación Cuantitativa de la CNN

La ejecución de `src/evaluacion.py` sobre los 86 recortes independientes del conjunto de prueba (`dataset/processed/test`) arrojó los resultados detallados en la Tabla 5.

**Tabla 5**  
*Métricas de clasificación de `bolivista_cnn.keras` en el conjunto de prueba independiente ($n = 86$)*

| Clase | Precisión | Recall | F1-score | Soporte ($n$) |
|---|---:|---:|---:|---:|
| `10_bs` | 0.167 | 1.000 | 0.286 | 1 |
| `20_bs` | 0.938 | 0.682 | 0.789 | 22 |
| `50_bs` | 1.000 | 0.968 | 0.984 | 31 |
| `100_bs` | 0.839 | 1.000 | 0.912 | 26 |
| `200_bs` | 1.000 | 0.500 | 0.667 | 6 |
| **Exactitud global (`accuracy`)** | — | — | **0.872** | **86** |
| **Promedio macro** | 0.789 | 0.830 | 0.728 | 86 |
| **Promedio ponderado** | 0.926 | 0.872 | 0.882 | 86 |

*Nota.* Valores extraídos directamente de `reports/metricas_clasificacion.csv`.

![Matriz de confusión de BoliVista-ML](../reports/matriz_confusion.png)

**Figura 1.** *Matriz de confusión obtenida sobre los 86 recortes de prueba.* Fuente: `reports/matriz_confusion.png`.

### 5.2. Análisis Crítico y Limitaciones

1. **Desbalance en el conjunto de prueba:** Aunque la exactitud global alcanza el 87.2 %, el promedio *macro F1* desciende a 0.728 debido a la escasez de ejemplos en `10_bs` ($n = 1$, donde falsos positivos reducen la precisión a 0.167) y `200_bs` ($n = 6$, con *recall* de 0.500).
2. **Representatividad frente a capturas reales:** Los recortes provienen de anotaciones de un dataset público; el rendimiento ante fotografías nuevas con cámara móvil o webcam puede variar por cambios de iluminación, perspectiva o fondos complejos.
3. **Ausencia de clase negativa (`no_billete`):** El clasificador actual opera sobre cinco clases cerradas, por lo que una imagen sin billete recibirá una distribución `softmax` sobre alguna denominación. Como mitigación parcial en la interfaz (`app/interfaz.py`), se exige una probabilidad máxima $\ge 0.75$ antes de mostrar o anunciar una denominación.
4. **K-Means como módulo exploratorio:** El agrupamiento en CIELAB permite segmentar colores dominantes de una imagen, pero requiere aún una evaluación cuantitativa sistemática (por ejemplo, *Silhouette Score* sobre lotes de imágenes) para integrarse en flujos comparativos automáticos.

---

## 6. Conclusiones y Trabajo Futuro

El proyecto **BoliVista-ML** consolida un prototipo funcional de extremo a extremo para el reconocimiento de denominaciones de billetes bolivianos, abarcando desde la extracción de recortes COCO y el entrenamiento de una CNN desde cero hasta su despliegue en una interfaz web con asistencia por voz. Los resultados iniciales (87.2 % de exactitud en prueba) validan la viabilidad de la arquitectura propuesta en condiciones controladas, particularmente para las denominaciones de 50 Bs ($F_1 = 0.984$) y 100 Bs ($F_1 = 0.912$).

Como líneas futuras de mejora se propone: (a) recolectar entre 150 y 300 fotografías propias por denominación en `dataset/raw/` separadas por sesión física, equilibrando especialmente `10_bs` y `200_bs`; (b) incorporar una sexta clase `no_billete` para rechazar objetos ajenos; (c) implementar la captura continua mediante OpenCV en `app/camara.py`; y (d) añadir pruebas unitarias automatizadas para validar el pipeline de preprocesamiento e inferencia.

---

## Referencias

Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep learning*. MIT Press. https://www.deeplearningbook.org/

LeCun, Y., Bengio, Y., & Hinton, G. (2015). Deep learning. *Nature*, *521*(7553), 436–444. https://doi.org/10.1038/nature14539

MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. En L. M. Le Cam & J. Neyman (Eds.), *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability* (Vol. 1, pp. 281–297). University of California Press.

Roboflow Universe. (2024). *bolivianMoneyDetector* [Conjunto de datos]. Roboflow. https://universe.roboflow.com/pruebas-ronf8/bolivianmoneydetector

scikit-learn developers. (2024). *Metrics and scoring: Quantifying the quality of predictions*. scikit-learn. https://scikit-learn.org/stable/modules/model_evaluation.html

Szeliski, R. (2022). *Computer vision: Algorithms and applications* (2.ª ed.). Springer.

TensorFlow. (2024). *Image classification*. Google. https://www.tensorflow.org/tutorials/images/classification
