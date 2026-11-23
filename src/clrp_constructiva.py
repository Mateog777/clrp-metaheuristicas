# =============================================================================
#  clrp_constructiva.py — ETAPA 2, paso 2: heurística constructiva
#
#  Construye una solución factible del CLRP en tres fases:
#    1. Selección de depósitos (P01, P21): por costo de apertura entre
#       capacidad, hasta cubrir la demanda con un margen.
#    2. Asignación de clientes (P02, P22, P23): los más alejados primero, cada
#       uno al depósito abierto más cercano con capacidad libre.
#    3. Rutas por depósito (P03, P24, P25): una secuencia de clientes cortada
#       con un decodificador (P04a o P04b). Si la secuencia necesita más de V_i
#       rutas, se prueba con otra secuencia (escalera de P24) y, como último
#       recurso, se pasan clientes a otro depósito (P25).
#
#  Capacidad efectiva (P21): un depósito no puede atender más demanda que
#    cap_i = min(W_i, V_i * Q)
#  porque tiene a lo sumo V_i vehículos de capacidad Q. Se usa tanto para
#  decidir cuántos depósitos abrir como para asignar clientes.
#
#  La constructiva no usa números aleatorios (P26): todos los empates se
#  resuelven por índice de nodo con ordenamientos estables, así que siempre
#  produce la misma solución.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_decodificadores import ResultadoDecodificacion, decodificar_deposito
from clrp_estado import datos_instancia

# Escalones de la escalera de secuencias (P24), en el orden en que se prueban.
ESCALONES = ("vmc", "vmc_capacidad", "ffd")


class ConstructivaError(RuntimeError):
    """No se encontró una asignación factible (P23); incluye el diagnóstico."""


@dataclass
class ResumenConstructiva:
    """Lo que hizo la constructiva, para las tablas y la depuración."""
    metodo: str                                   # decodificador: "optimo" o "simple"
    abiertos_p01: list[int]                       # depósitos que abrió P01
    aperturas_extra: list[int] = field(default_factory=list)   # abiertos por P23 o P25
    escalon: dict[int, str] = field(default_factory=dict)      # depósito -> escalón usado
    movidos: int = 0                              # clientes reasignados por P25
    tiempo: float = 0.0                           # segundos

    def conteo_escalones(self) -> dict[str, int]:
        return {e: sum(1 for v in self.escalon.values() if v == e) for e in ESCALONES}


# =============================================================================
# 1. SELECCIÓN DE DEPÓSITOS (P01 + P21)
# =============================================================================

def capacidad_efectiva(inst: Instancia) -> np.ndarray:
    """cap_i = min(W_i, V_i * Q): demanda máxima que puede atender cada depósito."""
    return np.minimum(inst.W, inst.V * inst.Q).astype(np.int64)


def seleccionar_depositos(inst: Instancia, margen: float = 0.10) -> tuple[list[int], list[int]]:
    """Abre depósitos en orden de f_i / W_i hasta que sum(cap_i) >= (1 + margen) * demanda.

    Paso 1: se ordenan todos los depósitos por costo de apertura entre
            capacidad W_i (orden estable: a igual cociente, menor índice).
    Paso 2: se abren en ese orden hasta cubrir la demanda total con el margen,
            medida con la capacidad efectiva (P21). Si ni abriéndolos todos se
            alcanza el margen, quedan todos abiertos.
    Devuelve (abiertos, orden completo); el orden lo reutilizan P23 y P25
    para saber cuál es "el siguiente de la lista".
    """
    cap = capacidad_efectiva(inst)
    orden = np.argsort(inst.f / inst.W, kind="stable").tolist()       # paso 1
    meta = (1.0 + margen) * inst.demanda_total
    abiertos, acumulada = [], 0
    for d in orden:                                                    # paso 2
        abiertos.append(int(d))
        acumulada += int(cap[d])
        if acumulada >= meta:
            break
    return abiertos, [int(d) for d in orden]


# =============================================================================
# 2. ASIGNACIÓN DE CLIENTES (P02 + P22 + P23)
# =============================================================================

def asignar_clientes(inst: Instancia, abiertos: list[int], orden: list[int]
                     ) -> tuple[dict[int, list[int]], dict[int, int], list[int]]:
    """Asigna cada cliente a un depósito sin exceder su capacidad efectiva.

    Paso 1 (P22): lejanía de cada cliente = distancia al depósito abierto más
            cercano; los clientes se procesan de mayor a menor lejanía (a igual
            lejanía, menor índice). El orden no se recalcula después.
    Paso 2 (P02): cada cliente va al depósito abierto más cercano que aún
            tenga capacidad efectiva libre para su demanda.
    Paso 3 (P23): si ninguno la tiene, se abre el siguiente depósito de la
            lista de P01 que pueda recibirlo; si no existe, ConstructivaError.
    Se usa la distancia de salida D[depósito, cliente], igual que las listas
    de vecinos (D11); en las instancias COORDS la matriz es simétrica.
    Devuelve (grupos: depósito -> clientes en orden de asignación,
              capacidad libre por depósito abierto, aperturas extra).
    """
    cap = capacidad_efectiva(inst)
    clientes = np.arange(inst.m, inst.N)
    lejania = inst.D[np.ix_(abiertos, clientes)].min(axis=0)           # paso 1
    orden_clientes = clientes[np.lexsort((clientes, -lejania))]
    abiertos_act = list(abiertos)
    libre = {d: int(cap[d]) for d in abiertos}
    grupos: dict[int, list[int]] = {d: [] for d in abiertos}
    extra: list[int] = []
    for c in orden_clientes.tolist():
        qc = int(inst.q[c])
        candidatos = [d for d in abiertos_act if libre[d] >= qc]
        if candidatos:                                                 # paso 2
            d = min(candidatos, key=lambda t: (inst.D[t, c], t))
        else:                                                          # paso 3
            d = next((t for t in orden if t not in libre and cap[t] >= qc), None)
            if d is None:
                raise ConstructivaError(
                    f"el cliente {c + 1} (q={qc}) no cabe en ningún depósito: capacidad libre "
                    f"de los abiertos {sorted(libre.values(), reverse=True)[:5]} y no quedan "
                    "depósitos cerrados con capacidad suficiente")
            abiertos_act.append(d)
            libre[d] = int(cap[d])
            grupos[d] = []
            extra.append(d)
        libre[d] -= qc
        grupos[d].append(c)
    return grupos, libre, extra


# =============================================================================
# 3. SECUENCIAS DE UN DEPÓSITO (escalones de P24)
# =============================================================================

def secuencia_vmc(inst: Instancia, dep: int, clientes: Sequence[int]) -> list[int]:
    """Escalón 1. Vecino más cercano desde el depósito, sin mirar Q.

    Los pendientes se guardan ordenados por índice, y np.argmin devuelve el
    primero de los empatados: a igual distancia gana el menor índice.
    """
    pendientes = np.array(sorted(clientes), dtype=np.int64)
    secuencia, actual = [], dep
    while pendientes.size:
        k = int(np.argmin(inst.D[actual, pendientes]))
        actual = int(pendientes[k])
        secuencia.append(actual)
        pendientes = np.delete(pendientes, k)
    return secuencia


def secuencia_vmc_capacidad(inst: Instancia, dep: int, clientes: Sequence[int]) -> list[int]:
    """Escalón 2. Heurística voraz del paso 3 del plan: desde la posición
    actual se visita el cliente más cercano que quepa en el vehículo; si
    ninguno cabe, el vehículo vuelve al depósito y empieza una ruta nueva.

    Devuelve las rutas concatenadas como una secuencia; el decodificador
    vuelve a decidir los cortes (con el corte simple se recuperan exactamente
    estas rutas, P27).
    """
    pendientes = np.array(sorted(clientes), dtype=np.int64)
    secuencia, actual, carga = [], dep, 0
    while pendientes.size:
        caben = np.flatnonzero(inst.q[pendientes] <= inst.Q - carga)
        if caben.size == 0:                       # ninguno cabe: ruta nueva
            actual, carga = dep, 0
            continue
        k = int(caben[np.argmin(inst.D[actual, pendientes[caben]])])
        actual = int(pendientes[k])
        secuencia.append(actual)
        carga += int(inst.q[actual])
        pendientes = np.delete(pendientes, k)
    return secuencia


def empacar_ffd(inst: Instancia, clientes: Sequence[int], max_vehiculos: int) -> list[list[int]] | None:
    """First-Fit Decreasing: clientes de mayor a menor demanda (a igual demanda,
    menor índice), cada uno en el primer vehículo donde quepa; si no cabe en
    ninguno, se usa un vehículo nuevo. Devuelve None si hacen falta más de
    max_vehiculos. Es el empaque que usa el filtro de factibilidad del
    generador del reto (SPEC §5.4)."""
    vehiculos: list[list[int]] = []
    cargas: list[int] = []
    for c in sorted(clientes, key=lambda x: (-int(inst.q[x]), x)):
        qc = int(inst.q[c])
        for v, carga in enumerate(cargas):
            if carga + qc <= inst.Q:
                vehiculos[v].append(c)
                cargas[v] += qc
                break
        else:
            if len(vehiculos) == max_vehiculos:
                return None
            vehiculos.append([c])
            cargas.append(qc)
    return vehiculos


def secuencia_ffd(inst: Instancia, dep: int, clientes: Sequence[int]) -> list[int] | None:
    """Escalón 3. FFD en V_i vehículos y vecino más cercano dentro de cada uno;
    los vehículos se concatenan en el orden en que se crearon. Cada vehículo
    respeta Q, así que la secuencia admite una partición con <= V_i rutas y,
    por el lema P14, el decodificador no excede V_i. None si FFD no cabe."""
    vehiculos = empacar_ffd(inst, clientes, int(inst.V[dep]))
    if vehiculos is None:
        return None
    return [c for v in vehiculos for c in secuencia_vmc(inst, dep, v)]


GENERADORES = {"vmc": secuencia_vmc, "vmc_capacidad": secuencia_vmc_capacidad,
               "ffd": secuencia_ffd}


def rutas_deposito(inst: Instancia, dep: int, clientes: Sequence[int], metodo: str,
                   I: tuple) -> tuple[ResultadoDecodificacion | None, str]:
    """Escalera de P24: prueba cada escalón hasta que el decodificador no
    exceda V_i. Devuelve (resultado, escalón) o (None, "") si ni FFD cabe."""
    for escalon in ESCALONES:
        secuencia = GENERADORES[escalon](inst, dep, clientes)
        if secuencia is None:
            continue
        res = decodificar_deposito(inst, dep, secuencia, metodo, I=I)
        if res.exceso_V == 0:
            return res, escalon
    return None, ""


# =============================================================================
# 4. ÚLTIMO RECURSO: REASIGNAR CLIENTES (P25)
# =============================================================================

def reasignar(inst: Instancia, dep: int, grupos: dict[int, list[int]], libre: dict[int, int],
              orden: list[int], movidos: set[int], extra: list[int]) -> set[int]:
    """Saca clientes de 'dep' hasta que FFD quepa en sus V_i vehículos.

    En cada paso se mueve el par (cliente c de dep, depósito abierto t con
    capacidad libre >= q_c) de menor D[t, c] - D[dep, c]; a igual valor, el de
    menor (c, t). Un cliente ya movido no se vuelve a mover, para que el
    proceso no cicle. Si no hay par posible, se abre el siguiente depósito de
    la lista de P01. Devuelve los depósitos que cambiaron (deben volver a
    pasar por la escalera).
    """
    cap = capacidad_efectiva(inst)
    cambiados = {dep}
    while empacar_ffd(inst, grupos[dep], int(inst.V[dep])) is None:
        mejor = None
        for c in grupos[dep]:
            if c in movidos:
                continue
            qc = int(inst.q[c])
            for t in libre:
                if t != dep and libre[t] >= qc:
                    clave = (inst.D[t, c] - inst.D[dep, c], c, t)
                    if mejor is None or clave < mejor:
                        mejor = clave
        if mejor is None:                          # nadie puede recibir: abrir otro depósito
            q_min = min(int(inst.q[c]) for c in grupos[dep] if c not in movidos) \
                if any(c not in movidos for c in grupos[dep]) else None
            nuevo = None if q_min is None else \
                next((t for t in orden if t not in libre and cap[t] >= q_min), None)
            if nuevo is None:
                raise ConstructivaError(f"el depósito {dep + 1} no cabe en {int(inst.V[dep])} "
                                        "vehículos y no hay a dónde mover sus clientes")
            libre[nuevo] = int(cap[nuevo])
            grupos[nuevo] = []
            extra.append(nuevo)
            continue
        _, c, t = mejor
        grupos[dep].remove(c)
        grupos[t].append(c)
        libre[dep] += int(inst.q[c])
        libre[t] -= int(inst.q[c])
        movidos.add(c)
        cambiados.add(t)
    return cambiados


# =============================================================================
# 5. CONSTRUCTIVA COMPLETA
# =============================================================================

def constructiva(inst: Instancia, metodo: str = "optimo",
                 margen: float = 0.10) -> tuple[Solucion, ResumenConstructiva]:
    """Solución inicial factible: depósitos, asignación y rutas.

    metodo: decodificador de las secuencias, "optimo" (P04b) o "simple" (P04a).
    Ambos recorren exactamente el mismo flujo (P27): la escalera depende solo
    de r_min, que es igual para los dos.
    """
    t0 = time.perf_counter()
    I = datos_instancia(inst)
    abiertos, orden = seleccionar_depositos(inst, margen)
    grupos, libre, extra = asignar_clientes(inst, abiertos, orden)
    resumen = ResumenConstructiva(metodo=metodo, abiertos_p01=abiertos, aperturas_extra=extra)

    resultados: dict[int, ResultadoDecodificacion] = {}
    movidos: set[int] = set()
    pendientes = sorted(d for d, cl in grupos.items() if cl)
    while pendientes:
        dep = pendientes.pop(0)
        if not grupos[dep]:                        # se quedó sin clientes por P25
            resultados.pop(dep, None)
            resumen.escalon.pop(dep, None)
            continue
        res, escalon = rutas_deposito(inst, dep, grupos[dep], metodo, I)
        if res is None:                            # ni FFD cabe: último recurso (P25)
            cambiados = reasignar(inst, dep, grupos, libre, orden, movidos, extra)
            for d in cambiados:
                resultados.pop(d, None)
                resumen.escalon.pop(d, None)
            pendientes = sorted(set(pendientes) | cambiados)
            continue
        resultados[dep] = res
        resumen.escalon[dep] = escalon

    # Solución: solo los depósitos con rutas quedan abiertos (D04).
    sol = Solucion(inst)
    for dep in sorted(resultados):
        for ruta in resultados[dep].rutas:
            sol.agregar_ruta(dep, ruta)
    resumen.movidos = len(movidos)
    resumen.tiempo = time.perf_counter() - t0
    return sol, resumen
