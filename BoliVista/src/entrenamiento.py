from pathlib import Path
from collections import Counter
import tensorflow as tf
from src.config import MODEL_DIR, EPOCHS, CLASS_NAMES
from src.preprocesamiento import cargar_datasets
from src.cnn import construir_cnn


def calcular_pesos_clase(dataset):
    conteos = Counter(Path(ruta).parent.name for ruta in dataset.file_paths)
    faltantes = [clase for clase in CLASS_NAMES if conteos[clase] == 0]
    if faltantes:
        raise ValueError(f"No hay imágenes de entrenamiento para estas clases: {faltantes}")

    indice_200 = CLASS_NAMES.index("200_bs")
    pesos = {indice: 1.0 for indice in range(len(CLASS_NAMES))}
    pesos[indice_200] = conteos["20_bs"] / conteos["200_bs"]
    print("Imágenes de entrenamiento: 20 Bs =", conteos["20_bs"],
          "| 200 Bs =", conteos["200_bs"])
    print("Se aplicarán pesos para compensar el desbalance:", pesos)
    return pesos


def main():
    train_ds, val_ds, _ = cargar_datasets()
    pesos_clase = calcular_pesos_clase(train_ds)
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)

    modelo = construir_cnn()
    modelo.summary()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "bolivista_cnn.keras"),
            monitor="val_loss",
            save_best_only=True,
        ),
    ]
    modelo.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=pesos_clase,
    )
    print(f"Modelo guardado en: {MODEL_DIR / 'bolivista_cnn.keras'}")

if __name__ == "__main__":
    main()
