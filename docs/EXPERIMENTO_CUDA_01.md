# Experimento CUDA 01 — RedResiduos

## Hardware y entorno

- GPU: NVIDIA GeForce RTX 3060 Laptop, 6 GB
- Sistema: Fedora Workstation 45
- PyTorch CUDA: 2.14.1+cu130
- CUDA: 13.0
- Entrenamiento desde inicializacion aleatoria

## Configuracion

- Dataset: MachineLearning/standardized_256
- Categorias: 10
- Imagenes seleccionadas: 1230 (10 %)
- Entrenamiento: 858
- Validacion: 180
- Prueba: 192
- Epocas: 12
- Lote: 16
- Resolucion de entrada: 128 x 128
- Optimizador: AdamW
- Tasa de aprendizaje: 0.001
- Semilla: 42

## Resultados

| Metrica | CPU anterior | CUDA |
|---|---:|---:|
| Exactitud de prueba | 34.90 % | 34.90 % |
| F1 macro de prueba | 0.2745 | 0.2745 |
| Perdida de prueba | 1.8551 | 1.8500 |
| Exactitud final de validacion | 37.78 % | 38.33 % |
| F1 macro final de validacion | 0.3010 | 0.3078 |

Tiempo total CUDA: 31.146 segundos.

No existe una medicion equivalente del tiempo total
CPU para calcular un factor de aceleracion valido.

## Ejecucion

El entrenador acepta:

- --device cpu
- --device cuda
- --device auto

Ejemplo de entrenamiento CUDA:

    .venv-cuda/bin/python -m scripts.entrenar_red \
      --dataset MachineLearning/standardized_256 \
      --salida checkpoints/experimento_10pct_cuda \
      --fraccion 0.10 \
      --epocas 12 \
      --lote 16 \
      --lado 128 \
      --tasa 0.001 \
      --semilla 42 \
      --device cuda

## Conclusiones

CUDA permite ejecutar el entrenamiento con la GPU.
No se observó mejora en exactitud de prueba frente
al experimento CPU.

El modelo continua siendo experimental y necesita
mejoras en la clasificacion.

El entorno CUDA es local y no forma parte del
entorno CPU compartido del proyecto.
