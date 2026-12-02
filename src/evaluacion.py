import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from src.config import MODEL_DIR, CLASS_NAMES, REPORT_DIR
from src.preprocesamiento import cargar_datasets

def main():
    modelo_path = MODEL_DIR / "bolivista_cnn.keras"
    if not modelo_path.exists():
        raise FileNotFoundError("Primero entrena el modelo con: python -m src.entrenamiento")

    _, _, test_ds = cargar_datasets()
    if test_ds is None:
        raise RuntimeError(
            "No existe el conjunto independiente de prueba. "
            "Ejecuta src/preparar_recortes.py o prepara dataset/processed/test."
        )

    modelo = tf.keras.models.load_model(modelo_path)

    y_true, y_pred = [], []
    for x, y in test_ds:
        probabilidades = modelo.predict(x, verbose=0)
        y_true.extend(np.argmax(y.numpy(), axis=1))
        y_pred.extend(np.argmax(probabilidades, axis=1))

    informe = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )
    matriz = confusion_matrix(y_true, y_pred)

    print("Evaluación final independiente")
    print(classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        zero_division=0,
    ))
    print("Matriz de confusión:")
    print(matriz)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(informe).transpose().to_csv(
        REPORT_DIR / "metricas_clasificacion.csv",
        encoding="utf-8",
    )

    fig, eje = plt.subplots(figsize=(8, 6))
    imagen = eje.imshow(matriz, cmap="Blues")
    eje.set_xticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
    eje.set_yticks(range(len(CLASS_NAMES)), labels=CLASS_NAMES)
    eje.set_xlabel("Predicción")
    eje.set_ylabel("Clase real")
    for fila in range(len(CLASS_NAMES)):
        for columna in range(len(CLASS_NAMES)):
            eje.text(columna, fila, matriz[fila, columna],
                     ha="center", va="center", color="black")
    fig.colorbar(imagen, ax=eje)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "matriz_confusion.png", dpi=150)
    plt.close(fig)
    print(f"Métricas guardadas en: {REPORT_DIR}")

if __name__ == "__main__":
    main()
