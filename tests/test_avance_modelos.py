"""Pruebas estructurales del primer avance."""

import numpy as np
import pytest
import torch

from vision_residuos.agrupamiento import agrupar
from vision_residuos.red import RedResiduos


def test_red_produce_salida_correcta():
    red = RedResiduos(numero_clases=4)

    imagenes = torch.rand(2, 3, 64, 64)
    salida = red(imagenes)

    assert salida.shape == (2, 4)
    assert torch.isfinite(salida).all()


def test_red_aprende_en_un_paso():
    torch.manual_seed(42)

    red = RedResiduos(numero_clases=3)

    imagenes = torch.rand(2, 3, 64, 64)
    etiquetas = torch.tensor([0, 2])

    optimizador = torch.optim.Adam(red.parameters(), lr=0.001)

    pesos_anteriores = red.clasificador.weight.detach().clone()

    optimizador.zero_grad()
    salida = red(imagenes)

    perdida = torch.nn.functional.cross_entropy(
        salida,
        etiquetas,
    )

    perdida.backward()
    optimizador.step()

    assert torch.isfinite(perdida)
    assert not torch.equal(
        pesos_anteriores,
        red.clasificador.weight.detach(),
    )


def test_red_rechaza_clases_invalidas():
    with pytest.raises(ValueError):
        RedResiduos(numero_clases=1)


def test_agrupamiento_basico():
    datos = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.2],
            [10.0, 10.0],
            [10.1, 10.2],
        ]
    )

    centros, etiquetas, inercia = agrupar(
        datos,
        numero_grupos=2,
        semilla=42,
    )

    assert centros.shape == (2, 2)
    assert len(etiquetas) == 4
    assert etiquetas[0] == etiquetas[1]
    assert etiquetas[2] == etiquetas[3]
    assert etiquetas[0] != etiquetas[2]
    assert np.isfinite(inercia)


def test_agrupamiento_rechaza_datos_invalidos():
    datos = np.array(
        [
            [1.0, np.nan],
            [2.0, 3.0],
        ]
    )

    with pytest.raises(ValueError):
        agrupar(datos, numero_grupos=2)
