"""Algoritmo propio de agrupamiento mediante centroides."""

import numpy as np


def agrupar(datos, numero_grupos, semilla=42, max_iteraciones=100):
    x = np.asarray(datos, dtype=np.float64)

    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("Los datos deben tener forma [N, D]")

    if not np.isfinite(x).all():
        raise ValueError("Los datos contienen valores no finitos")

    if not 1 <= numero_grupos <= len(x):
        raise ValueError("Numero de grupos invalido")

    if max_iteraciones < 1:
        raise ValueError("Se requiere al menos una iteracion")

    generador = np.random.default_rng(semilla)

    indices = generador.choice(
        len(x),
        size=numero_grupos,
        replace=False,
    )

    centros = x[indices].copy()

    for _ in range(max_iteraciones):
        distancias = np.sum(
            (x[:, None, :] - centros[None, :, :]) ** 2,
            axis=2,
        )

        etiquetas = np.argmin(distancias, axis=1)
        nuevos = centros.copy()

        for grupo in range(numero_grupos):
            miembros = x[etiquetas == grupo]

            if len(miembros) > 0:
                nuevos[grupo] = miembros.mean(axis=0)
            else:
                errores = distancias.min(axis=1)
                nuevos[grupo] = x[np.argmax(errores)]

        if np.allclose(centros, nuevos, atol=1e-8, rtol=0):
            centros = nuevos
            break

        centros = nuevos

    distancias = np.sum(
        (x[:, None, :] - centros[None, :, :]) ** 2,
        axis=2,
    )
    etiquetas = np.argmin(distancias, axis=1)

    inercia = float(distancias[np.arange(len(x)), etiquetas].sum())

    return centros, etiquetas, inercia
