# Prototipo experimental de visión de residuos — v0.1

## Estado

- Red neuronal convolucional diseñada e implementada por el equipo.
- Pesos entrenados desde una inicialización aleatoria.
- Diez categorías de residuos.
- Entrenamiento experimental con el 10 % del dataset.
- Exactitud de prueba: 34,90 % (67/192).
- F1 macro: 27,45 %.
- Captura e inferencia comprobadas en Fedora 45.
- Funcionamiento en Windows pendiente de validación real.

Este prototipo NO es un sistema de clasificación confiable.
Las puntuaciones mostradas no están calibradas.

## Requisitos

- Python 3.14.10.
- uv para instalar dependencias.
- Una cámara accesible o imágenes de prueba.
- Acceso autorizado al repositorio privado y sus Releases.

## Preparación en Linux y Windows

Desde la carpeta del repositorio:

    uv python install 3.14.10
    uv sync --locked
    uv run pytest -q
    uv run ruff check .

Para descargar los pesos experimentales publicados en GitHub:

    gh auth login
    gh release download v0.1.0-prototipo \
      --repo JofreTiconaPlata/vision-residuos-ml \
      --dir checkpoints/experimento_10pct

La descarga estará disponible una vez publicada esa versión.

Validar los archivos descargados:

    cd checkpoints/experimento_10pct
    sha256sum -c SHA256SUMS

En Windows, la verificación SHA-256 puede realizarse desde
Git Bash o mediante una herramienta equivalente.

## Probar fotografías

    uv run python -m scripts.reconocer \
      --modelo checkpoints/experimento_10pct \
      --imagen ruta/a/imagen.jpg

## Probar cámara

    uv run python -m scripts.reconocer \
      --modelo checkpoints/experimento_10pct \
      --camara 0 \
      --umbral 0.40

En PowerShell utilizar los mismos comandos en una sola línea.

Colocar un residuo a la vez dentro de la región central.
Presionar Q o ESC para salir.

## Protocolo mínimo para cada integrante

1. Registrar sistema operativo y versión.
2. Registrar versión de Python y resultado de instalación.
3. Ejecutar las pruebas automatizadas.
4. Probar una fotografía propia por categoría cuando sea posible.
5. Probar la cámara durante al menos cinco minutos.
6. Registrar predicciones correctas e incorrectas.
7. Probar también objetos ajenos a las diez categorías.
8. Comprobar que la cámara se libera al cerrar.
9. Informar fallos sin modificar los pesos del experimento.

No utilizar fotografías del entrenamiento para calcular
métricas de generalización.

## Formato del reporte de pruebas

- Sistema operativo:
- Equipo y cámara:
- Comando ejecutado:
- Categoría real:
- Categorías predichas:
- Puntuaciones:
- ¿Predicción correcta?:
- FPS observados:
- Tiempo de inferencia:
- Problemas de cámara:
- Observaciones:

## Limitaciones conocidas

El sistema clasifica una región de imagen; no localiza
múltiples residuos individualmente.

Puede mostrar una predicción para un objeto desconocido.
Una categoría estable no demuestra que sea correcta.
La precisión actual necesita mejoras y más validación.
