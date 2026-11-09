"""Red neuronal propia, inicializada sin pesos preentrenados."""

import torch
from torch import nn


class BloqueVisual(nn.Module):
    """Combina caracteristicas locales y de contexto."""

    def __init__(self, entrada: int, salida: int):
        super().__init__()

        self.local = nn.Sequential(
            nn.Conv2d(entrada, salida, 3, padding=1),
            nn.BatchNorm2d(salida),
            nn.SiLU(),
        )

        self.contexto = nn.Sequential(
            nn.Conv2d(entrada, salida, 5, padding=2),
            nn.BatchNorm2d(salida),
            nn.SiLU(),
        )

        self.compuerta = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(salida * 2, salida, 1),
            nn.Sigmoid(),
        )

        self.reduccion = nn.AvgPool2d(2)

    def forward(self, x):
        local = self.local(x)
        contexto = self.contexto(x)

        combinado = torch.cat((local, contexto), dim=1)
        peso = self.compuerta(combinado)

        salida = peso * local + (1 - peso) * contexto
        return self.reduccion(salida)


class RedResiduos(nn.Module):
    """Clasificador de imagenes RGB disenado por el equipo."""

    def __init__(self, numero_clases: int):
        super().__init__()

        if numero_clases < 2:
            raise ValueError("Se requieren al menos dos clases")

        self.extractor = nn.Sequential(
            BloqueVisual(3, 16),
            BloqueVisual(16, 32),
            BloqueVisual(32, 64),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )

        self.clasificador = nn.Linear(64, numero_clases)

    def forward(self, imagenes):
        if imagenes.ndim != 4 or imagenes.shape[1] != 3:
            raise ValueError("Se esperan imagenes [N, 3, H, W]")

        caracteristicas = self.extractor(imagenes)
        return self.clasificador(caracteristicas)
