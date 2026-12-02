# BoliVista

Sistema académico de reconocimiento de denominaciones de billetes bolivianos mediante visión por computadora.

## Alcance
- Clasificación supervisada con una CNN construida desde cero (sin pesos preentrenados).
- Experimento no supervisado con K-Means sobre características de color.
- Interfaz inicial para probar una imagen.
- La aplicación NO verifica autenticidad de billetes.

## Requisitos recomendados
- Python 3.13 en un entorno virtual (probado con TensorFlow 2.21).
- Entrenamiento recomendado en Google Colab con GPU; CUDA no es necesario para empezar.
- VS Code para editar y ejecutar el proyecto.

## Inicio en Windows
1. Instala Python 3.13.
2. Abre esta carpeta en VS Code.
3. En la terminal ejecuta:
   ```powershell
   py -3.13 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. El proyecto incluye un modelo entrenado y el dataset procesado para probar y evaluar.
   Para entrenar con tus propias fotos, organízalas en `dataset/raw/` como se describe abajo.
5. Ejecuta `python main.py` para comprobar la configuración.
6. Si tienes un dataset COCO de Roboflow, ejecuta `python -m src.preparar_recortes`.
7. Entrena con `python -m src.entrenamiento`.
8. Evalúa con el conjunto de prueba independiente usando `python -m src.evaluacion`.
9. Ejecuta `streamlit run app/interfaz.py` para abrir la aplicación.

El entrenamiento pondera la clase `200_bs` según su cantidad de ejemplos comparada con
`20_bs`, porque esas dos denominaciones se confundieron en las pruebas. Después de cambiar
este ajuste hay que volver a entrenar para generar un modelo nuevo.

## Dataset esperado
Para entrenar con fotografías propias, organiza las imágenes en particiones separadas:

```text
dataset/raw/
  train/
    10_bs/ 20_bs/ 50_bs/ 100_bs/ 200_bs/
  valid/
    10_bs/ 20_bs/ 50_bs/ 100_bs/ 200_bs/
  test/
    10_bs/ 20_bs/ 50_bs/ 100_bs/ 200_bs/
```

Usa entre 150 y 300 fotografías variadas por denominación. Incluye fotos de cámara con los
fondos y encuadres que tendrá la aplicación, distintos niveles de luz y billetes físicos
diferentes. Separa las capturas por billete físico/sesión: no uses fotos casi idénticas en
entrenamiento y prueba. Cuando existen las tres particiones en `dataset/raw/`, se usan en lugar
de los recortes de Roboflow en `dataset/processed/`. Si solo existen carpetas por clase sin
particiones, se usa una división aleatoria para prototipo y no hay prueba final independiente.

## Modelo y resultados incluidos
El proyecto incluye un modelo experimental entrenado, recortes procesados de Roboflow
y los informes de evaluación. El informe guardado obtuvo 87.2% de exactitud en 86 recortes
de prueba; solo hay 1 imagen de prueba de 10 Bs y 6 de 200 Bs. Este resultado no mide
fiablemente el rendimiento con fotos nuevas tomadas con una cámara. No se debe presentar
como verificador de autenticidad ni como sistema infalible.

El dataset base fue publicado por un usuario de Roboflow como
[bolivianMoneyDetector](https://universe.roboflow.com/pruebas-ronf8/bolivianmoneydetector)
bajo licencia [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Los archivos
incluidos aquí son recortes procesados de ese dataset.
