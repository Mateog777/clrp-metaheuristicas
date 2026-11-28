# =============================================================================
#  clrp_vnd.py — ETAPA 2, paso 3: búsqueda local VND con operaciones de depósito
#
#  Descenso por vecindarios variables (VND, P05):
#    - vecindarios de ruteo en orden relocate -> swap -> 2-opt -> 2-opt*;
#    - primera mejora, recorriendo los clientes en un orden barajado con la
#      semilla en cada exploración (D13, P30);
#    - vecindario granular (listas de vecinos, D11, D18);
#    - modo estricto: se descarta todo movimiento que aumente un exceso sobre
#      Q, W_i o V_i (estrategia de rechazo, D16);
#    - cuando un vecindario mejora, se aplica el movimiento y se vuelve al
#      primero; si ninguno mejora, la solución es un óptimo local de ruteo.
#  Operaciones de depósito (P06, P29): al agotarse el VND se evalúan todas las
#  operaciones (cerrar, abrir, intercambiar) y se aplica la de mejor delta si
#  mejora; después se repite el VND. Se termina cuando ni el VND ni las
#  operaciones de depósito mejoran (P31), sin límite de tiempo.
#
#  Si la matriz es asimétrica, el VND omite 2-opt (D19: su delta solo es
#  exacto con distancias simétricas). Las 10 instancias de práctica son
#  simétricas, así que en ellas se usan los cuatro vecindarios.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_estado import Estado, listas_vecinos
from clrp_movimientos import (EPS_MEJORA, NOMBRES_DEP, deposito_aplicar, deposito_mejor,
                              dos_opt_aplicar, dos_opt_estrella_aplicar, dos_opt_estrella_mejor,
                              dos_opt_mejor, relocate_aplicar, relocate_mejor, swap_aplicar,
                              swap_mejor)

K_VECINOS = 25                 # tamaño de las listas de vecinos (D11)
VECINDARIOS = ("relocate", "swap", "2opt", "2opt_estrella")

# Cada vecindario: función que busca el primer movimiento que mejora y
# función que lo aplica (los argumentos salen del movimiento devuelto).
_MOVIMIENTOS = {
    "relocate": (relocate_mejor, lambda est, mv: relocate_aplicar(est, mv.c, mv.r2, mv.j, mv.d2)),
    "swap": (swap_mejor, lambda est, mv: swap_aplicar(est, mv.c, mv.d)),
    "2opt": (dos_opt_mejor, lambda est, mv: dos_opt_aplicar(est, mv.r, mv.i, mv.k)),
    "2opt_estrella": (dos_opt_estrella_mejor,
                      lambda est, mv: dos_opt_estrella_aplicar(est, mv.r1, mv.i, mv.r2, mv.k)),
}


@dataclass
class ResumenVND:
    """Lo que hizo una búsqueda local, para tablas, figuras y depuración."""
    costo_inicial: float
    costo_final: float = 0.0
    mejoras: dict[str, int] = field(default_factory=lambda: {v: 0 for v in VECINDARIOS})
    operaciones_deposito: dict[str, int] = field(default_factory=lambda: {n: 0 for n in NOMBRES_DEP})
    vecindarios_usados: tuple[str, ...] = VECINDARIOS
    tiempo: float = 0.0
    traza: list[tuple[float, float]] = field(default_factory=list)   # (segundos, costo) tras cada mejora

    @property
    def total_movimientos(self) -> int:
        return sum(self.mejoras.values()) + sum(self.operaciones_deposito.values())


def es_simetrica(inst: Instancia) -> bool:
    return bool(np.array_equal(inst.D, inst.D.T))


def vnd(est: Estado, vecinos: np.ndarray, rng: np.random.Generator,
        operaciones_deposito: bool = True) -> ResumenVND:
    """Aplica el VND con operaciones de depósito sobre 'est' (lo modifica).

    Paso 1: se exploran los vecindarios de ruteo en orden; el primero que
            encuentra una mejora la aplica y se vuelve a empezar por relocate.
    Paso 2: cuando ninguno mejora, se evalúan todas las operaciones de
            depósito y se aplica la mejor si mejora (P06); luego, paso 1.
    Paso 3: si tampoco mejoran, se termina: la solución es un óptimo local
            respecto de los cuatro vecindarios y las tres operaciones.
    El costo se sigue con los deltas de cada movimiento; las pruebas
    comprueban que coincide con el recálculo completo.
    """
    if est.excesos() != (0, 0, 0):
        raise ValueError("el VND en modo estricto necesita una solución inicial factible")
    t0 = time.perf_counter()
    usados = VECINDARIOS if es_simetrica(est.inst) else tuple(v for v in VECINDARIOS if v != "2opt")
    costo = est.costo()
    resumen = ResumenVND(costo_inicial=costo, vecindarios_usados=usados)
    resumen.traza.append((0.0, costo))
    clientes = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    while True:
        k = 0
        while k < len(usados):                                        # paso 1
            nombre = usados[k]
            buscar, aplicar = _MOVIMIENTOS[nombre]
            mv = buscar(est, vecinos, rng.permutation(clientes), estricto=True, primera_mejora=True)
            if mv is None:
                k += 1                                                 # siguiente vecindario
                continue
            aplicar(est, mv)
            costo += mv.delta.costo
            resumen.mejoras[nombre] += 1
            resumen.traza.append((time.perf_counter() - t0, costo))
            k = 0                                                      # volver a relocate
        if not operaciones_deposito:
            break
        mv = deposito_mejor(est, estricto=True)                        # paso 2
        if mv is None:
            break                                                      # paso 3
        deposito_aplicar(est, mv.tipo, mv.i, mv.j)
        costo += mv.delta.costo
        resumen.operaciones_deposito[NOMBRES_DEP[mv.tipo]] += 1
        resumen.traza.append((time.perf_counter() - t0, costo))
    resumen.costo_final = costo
    resumen.tiempo = time.perf_counter() - t0
    return resumen


def es_optimo_local(est: Estado, vecinos: np.ndarray, operaciones_deposito: bool = True) -> list[str]:
    """Vecindarios que todavía tienen un movimiento que mejora (lista vacía =
    óptimo local). Recorre cada vecindario completo, en orden natural."""
    pendientes = []
    usados = VECINDARIOS if es_simetrica(est.inst) else tuple(v for v in VECINDARIOS if v != "2opt")
    for nombre in usados:
        if _MOVIMIENTOS[nombre][0](est, vecinos, estricto=True) is not None:
            pendientes.append(nombre)
    if operaciones_deposito and deposito_mejor(est, estricto=True) is not None:
        pendientes.append("deposito")
    return pendientes


def busqueda_local(inst: Instancia, sol: Solucion, semilla: int,
                   vecinos: np.ndarray | None = None,
                   operaciones_deposito: bool = True) -> tuple[Estado, ResumenVND]:
    """Envoltorio: convierte la Solucion en Estado, arma las listas de vecinos
    si no se dan y corre el VND con la semilla indicada."""
    if vecinos is None:
        vecinos = listas_vecinos(inst, K_VECINOS)
    est = Estado.desde_solucion(sol)
    resumen = vnd(est, vecinos, np.random.default_rng(semilla), operaciones_deposito)
    return est, resumen


__all__ = ["EPS_MEJORA", "K_VECINOS", "VECINDARIOS", "ResumenVND", "busqueda_local",
           "es_optimo_local", "es_simetrica", "vnd"]
