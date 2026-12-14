from src.config import CLASS_NAMES, IMAGE_SIZE, MODEL_DIR


def main():
    modelo_path = MODEL_DIR / "bolivista_cnn.keras"
    print("BoliVista-ML — Sistema de reconocimiento de billetes bolivianos")
    print(f"Clases: {CLASS_NAMES}")
    print(f"Tamaño de entrada: {IMAGE_SIZE} x {IMAGE_SIZE} RGB")

    if modelo_path.exists():
        print(f"Modelo encontrado: {modelo_path}")
    else:
        print(f"Modelo no encontrado en: {modelo_path}")

    print("\nComandos disponibles:")
    print("  Lanzador     : python run.py")
    print("  Interfaz web : python -m streamlit run app/interfaz.py")
    print("  Entrenamiento: python -m src.entrenamiento")
    print("  Evaluación   : python -m src.evaluacion")


if __name__ == "__main__":
    main()
