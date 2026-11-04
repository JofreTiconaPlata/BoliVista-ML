
import cv2
import time
from ultralytics import YOLO

print("========================================")
print(" SISTEMA DE VISION POR COMPUTADORA")
print("========================================")

# Cargar modelo YOLO
print("Cargando modelo YOLO...")
modelo = YOLO("yolov8n.pt")

# Traduccion de objetos al espanol
traducciones = {
    "person": "PERSONA",
    "bottle": "BOTELLA",
    "cell phone": "CELULAR",
    "laptop": "COMPUTADORA PORTATIL",
    "keyboard": "TECLADO",
    "mouse": "RATON",
    "book": "LIBRO",
    "cup": "TAZA",
    "chair": "SILLA",
    "backpack": "MOCHILA",
    "handbag": "BOLSO",
    "car": "AUTOMOVIL",
    "motorcycle": "MOTOCICLETA",
    "bus": "AUTOBUS",
    "truck": "CAMION",
    "bicycle": "BICICLETA",
    "dog": "PERRO",
    "cat": "GATO",
    "banana": "PLATANO",
    "apple": "MANZANA",
    "orange": "NARANJA",
    "scissors": "TIJERAS",
    "clock": "RELOJ",
    "tv": "TELEVISOR",
    "remote": "CONTROL REMOTO",
    "bowl": "RECIPIENTE",
    "bottle": "BOTELLA"
}

# Abrir camara
camara = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# Configurar resolucion Full HD
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

# Reducir fotogramas pendientes
camara.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not camara.isOpened():
    print("ERROR: No se pudo abrir la camara")
    exit()

ancho = int(camara.get(cv2.CAP_PROP_FRAME_WIDTH))
alto = int(camara.get(cv2.CAP_PROP_FRAME_HEIGHT))

print(f"Resolucion: {ancho} x {alto}")
print("Camara iniciada correctamente")
print("Presiona Q para salir")

ventana = "VISION POR COMPUTADORA - YOLO"
cv2.namedWindow(ventana, cv2.WINDOW_NORMAL)
cv2.setWindowProperty(
    ventana,
    cv2.WND_PROP_FULLSCREEN,
    cv2.WINDOW_FULLSCREEN
)

tiempo_anterior = time.time()

while True:

    correcto, frame = camara.read()

    if not correcto:
        print("Error al capturar imagen")
        break

    # Deteccion de objetos
    resultados = modelo(
        frame,
        conf=0.40,
        imgsz=320,
        verbose=False
    )

    # Obtener imagen de resultados
    imagen = frame.copy()

    # Dibujar detecciones en espanol
    for caja in resultados[0].boxes:

        x1, y1, x2, y2 = map(
            int, caja.xyxy[0].cpu().tolist()
        )

        clase = int(caja.cls[0].item())
        confianza = float(caja.conf[0].item())

        nombre = modelo.names[clase]
        nombre_espanol = traducciones.get(
            nombre, nombre.upper()
        )

        # Dibujar recuadro
        cv2.rectangle(
            imagen,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        # Texto en espanol
        etiqueta = f"{nombre_espanol}: {confianza*100:.1f}%"

        cv2.putText(
            imagen,
            etiqueta,
            (x1, max(y1 - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # Calcular FPS
    tiempo_actual = time.time()
    fps = 1 / max(tiempo_actual - tiempo_anterior, 0.001)
    tiempo_anterior = tiempo_actual

    cv2.putText(
        imagen,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # Mostrar resultados
    cv2.imshow(ventana, imagen)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camara.release()
cv2.destroyAllWindows()

print("Sistema finalizado")
