from pathlib import Path
import tensorflow as tf
from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    CLASS_NAMES,
)


def _verificar_conjunto(carpeta):
    for clase in CLASS_NAMES:
        ruta = carpeta / clase
        if not ruta.exists() or not any(ruta.iterdir()):
            raise FileNotFoundError(
                f"Falta la clase '{clase}' en {ruta}. "
                "Ejecuta primero src/preparar_recortes.py."
            )


def _conjuntos_separados(raiz):
    nombres = ("train", "valid", "test")
    rutas = [raiz / nombre for nombre in nombres]
    presentes = [ruta.exists() for ruta in rutas]
    if any(presentes) and not all(presentes):
        raise FileNotFoundError(
            f"La estructura de {raiz} está incompleta. "
            "Se requieren las carpetas train, valid y test."
        )
    if not all(presentes):
        return None
    for ruta in rutas:
        _verificar_conjunto(ruta)
    return rutas


def cargar_datasets(separar_validacion=False):
    """Carga train/valid/test conservando las particiones independientes."""
    conjuntos_raw = _conjuntos_separados(RAW_DATA_DIR)

    if conjuntos_raw:
        train_dir, valid_dir, test_dir = conjuntos_raw
    else:
        conjuntos_procesados = _conjuntos_separados(PROCESSED_DATA_DIR)
        if conjuntos_procesados:
            train_dir, valid_dir, test_dir = conjuntos_procesados
        else:
            for clase in CLASS_NAMES:
                carpeta = RAW_DATA_DIR / clase
                if not carpeta.exists() or not any(carpeta.iterdir()):
                    raise FileNotFoundError(
                        f"Falta la clase '{clase}' en {carpeta}. "
                        "Añade fotografías o ejecuta src/preparar_recortes.py."
                    )
            train_dir = RAW_DATA_DIR
            valid_dir = None
            test_dir = None

    opciones = dict(
        labels="inferred",
        class_names=CLASS_NAMES,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, shuffle=True, seed=42, **opciones
    )

    if valid_dir is not None:
        valid_ds = tf.keras.utils.image_dataset_from_directory(
            valid_dir, shuffle=False, seed=42, **opciones
        )
        test_ds = tf.keras.utils.image_dataset_from_directory(
            test_dir, shuffle=False, seed=42, **opciones
        )
        return train_ds, valid_ds, test_ds

    # Compatibilidad para usar únicamente dataset/raw.
    completos = tf.keras.utils.image_dataset_from_directory(
        RAW_DATA_DIR,
        validation_split=0.30,
        subset="training",
        seed=42,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )
    validacion = tf.keras.utils.image_dataset_from_directory(
        RAW_DATA_DIR,
        validation_split=0.30,
        subset="validation",
        seed=42,
        image_size=(IMAGE_SIZE, IMAGE_SIZE),
        batch_size=BATCH_SIZE,
        label_mode="categorical",
        class_names=CLASS_NAMES,
    )
    return completos, validacion, None
