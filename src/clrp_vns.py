# =============================================================================
#  clrp_vns.py — ETAPA 6: búsqueda de vecindario variable (VNS general) para el CLRP
#
#  Plantilla (VNS general: Talbi, Alg. 2.13, p. 152; VNS básica con VND como
#  búsqueda local: Hansen y Mladenović, HB 2003, Fig. 6.3, p. 148):
#      x <- x0 (constructiva + VND, plan)
#      k <- 1
#      repetir hasta la condición de parada
#          x'  <- punto al azar de N_k(x)               (sacudida)
#          x'' <- VND(x')                               (búsqueda local)
#          si f(x'') < f(x):  x <- x'';  k <- 1          (mover)
#          si no:             k <- k + 1  (tras N_kmax se vuelve a N_1, plan)
#
#  Estructuras de sacudida, de intensidad creciente (plan; un conjunto
#  preseleccionado de estructuras, HB p. 146, de tipos distintos como en el
#  ej. 2.35 de Talbi, p. 153):
#    N1  s relocates aleatorios      (s sorteado en [1, 3]: intensidad)
#    N2  s swaps aleatorios
#    N3  s intercambios de segmentos de 1 a 3 clientes entre dos rutas
#    N4  una operación de depósito: abrir, cerrar o intercambiar (VNS02)
#  Los movimientos de N1-N3 son granulares: el cliente se mueve junto a uno
#  de sus 25 vecinos más cercanos, en otra ruta (listas de candidatos).
#
#  Búsqueda local: el VND de la etapa 2 (clrp_vnd.vnd: relocate, swap, 2-opt,
#  2-opt*, primera mejora, y operaciones de depósito al agotarse), en modo
#  estricto.
#
#  Manejo de restricciones: RECHAZO [Talbi, §1.5, p. 49]. La VNS nunca acepta
#  ni visita una solución infactible:
#    - cada movimiento de la sacudida se evalúa con su delta y se descarta si
#      aumenta algún exceso sobre Q, W_i o V_i;
#    - si en 'intentos' sorteos no aparece ningún movimiento factible, la
#      sacudida se da por fallida y se pasa al siguiente vecindario (VNS04);
#    - el VND trabaja en modo estricto (D16);
#    - después de cada sacudida y de cada VND se comprueba que la solución
#      es factible; si no lo fuera, el módulo se detiene con un error.
#  No hay reparación ni penalización: lo que no cabe se descarta.
#
#  N4 (VNS02, decisión del autor apoyada en la bibliografía). Como en el CPLP,
#  el movimiento cambia los depósitos y los clientes se reasignan después
#  [HB 2003, cap. 2, pp. 39, 41-42; apertura y cierre en el SPLP, HB p. 157]:
#    ABRIR j         operación de la etapa 1 (D21): pasan a j las rutas que
#                    ahorran acercándose a j, mientras quepan.
#    CERRAR i        se quitan las rutas de i y cada cliente, en orden
#                    aleatorio, se reinserta en la posición factible más
#                    barata de las rutas de otros depósitos abiertos o en una
#                    ruta nueva de un depósito abierto con vehículos libres;
#                    si alguno no cabe, la sacudida se rechaza.
#    INTERCAMBIAR    ABRIR j y luego CERRAR i (un Add y un Drop a la vez, como
#    i -> j          el Swap del CPLP, HB p. 42).
#  La regla de reinserción (inserción más barata, orden aleatorio) es propia.
#  La variante n4="rutas" usa las tres operaciones de la etapa 1 (D21) tal
#  cual; se conserva solo como comparador del informe (ver el registro).
#
#  Parada y reproducción (AG03): tiempo máximo o número máximo de iteraciones,
#  el que llegue primero; el tiempo se revisa entre iteraciones. Con la semilla
#  y las iteraciones registradas, la corrida se reproduce idéntica.
#
#  Evaluación incremental: el costo se sigue con los deltas de la sacudida y
#  del VND; en cada iteración se compara con el costo que el VND recalcula al
#  empezar, y al final con el recálculo completo.
#
#  Rendimiento: los núcleos de la sacudida llaman a los delta_* de la etapa 1.
#  Cada llamada cuesta unos 150 ns (lección 5 del traspaso), pero una sacudida
#  evalúa a lo sumo unos cientos de movimientos, frente a las decenas de miles
#  del VND que le sigue, así que no se escribieron en línea.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_constructiva import capacidad_efectiva, constructiva
from clrp_estado import Estado, listas_vecinos, njit, recalcular_ruta
from clrp_movimientos import (DEP_ABRIR, DEP_CERRAR, DEP_INTERCAMBIAR, _escribir_fila, _exceso,
                              aplicar_deposito, aplicar_relocate, aplicar_swap, delta_deposito,
                              delta_relocate, delta_swap)
from clrp_vnd import vnd

EPS = 1e-6                                       # una mejora cuenta si baja más de esto (D12)
NOMBRES_VEC = ("relocate", "swap", "segmentos", "deposito")      # N1..N4
CAMPOS_TRAZA = ("iteracion", "vecindario", "movimientos", "rechazos", "costo_sacudida", "costo_vnd",
                "costo_actual", "mejora", "depositos", "tiempo")
# La última columna (tiempo) es la única que cambia entre equipos; las
# comparaciones de reproducción usan traza[:, :-1]. En una sacudida fallida,
# costo_sacudida y costo_vnd valen -1.


@dataclass
class ParametrosVNS:
    """Parámetros de la VNS. Los de la malla de la etapa 7 son los vecindarios
    usados (k_max) y la intensidad; el resto queda fijo."""
    vecindarios: tuple[str, ...] = NOMBRES_VEC    # N1..N_kmax, en este orden (plan)
    intensidad: tuple[int, int] = (1, 3)          # movimientos por sacudida en N1-N3 (VNS04)
    largo_segmento: int = 3                       # N3: segmentos de 1 a 3 clientes (VNS04)
    intentos: int = 50                            # sorteos antes de dar la sacudida por fallida
    n4: str = "clientes"                          # "clientes" (VNS02) | "rutas" (D21, comparador)
    tiempo_max: float = 60.0                      # segundos (AG03)
    max_iteraciones: int = 10 ** 9                # (AG03)
    k_vecinos: int = 25                           # listas de candidatos (D11)


@dataclass
class ResultadoVNS:
    """Lo que devuelve una corrida, para tablas, figuras y verificación."""
    solucion: Solucion
    costo: float
    semilla: int
    iteraciones: int                              # completadas (para reproducir, AG03)
    tiempo: float
    tiempo_mejor: float
    iteracion_mejor: int
    costo_inicial: float                          # constructiva + VND
    costo_constructiva: float
    por_vecindario: dict = field(default_factory=dict)   # nombre -> conteos (ver correr)
    configuraciones_visitadas: int = 0            # conjuntos de depósitos distintos entre los x''
    configuraciones_aceptadas: int = 0            # ... entre las soluciones aceptadas
    traza: np.ndarray | None = None
    parametros: dict = field(default_factory=dict)


# =============================================================================
# 1. NÚCLEOS DE LA SACUDIDA (Numba opcional, D07)
# =============================================================================

@njit(cache=True)
def candidatos_relocate(c, E, I, vecinos, ancho, buf, bufd):
    """N1: inserciones de c justo antes o justo después de cada uno de sus
    vecinos que está en OTRA ruta. Guarda en buf/bufd las factibles (ruta,
    posición, delta del costo) y devuelve (factibles, evaluadas)."""
    largo, ruta_de, pos_de = E[1], E[6], E[7]
    r1 = ruta_de[c]
    n_f = 0
    n_t = 0
    for t in range(2 * vecinos.shape[1]):
        v = vecinos[c, t // 2]
        r2 = ruta_de[v]
        if r2 == r1 or largo[r2] + 1 > ancho - 2:
            continue
        j = pos_de[v] + (t % 2)                  # t par: antes de v; t impar: después de v
        n_t += 1
        dc, dq, dw, dv = delta_relocate(c, r2, j, -1, E, I)
        if dq > 0 or dw > 0 or dv > 0:           # rechazo: aumentaría un exceso
            continue
        buf[n_f, 0] = r2
        buf[n_f, 1] = j
        bufd[n_f] = dc
        n_f += 1
    return n_f, n_t


@njit(cache=True)
def candidatos_swap(c, E, I, vecinos, buf, bufd):
    """N2: intercambios de c con cada vecino que está en OTRA ruta; guarda los
    factibles y devuelve (factibles, evaluados)."""
    ruta_de = E[6]
    r1 = ruta_de[c]
    n_f = 0
    n_t = 0
    for t in range(vecinos.shape[1]):
        v = vecinos[c, t]
        if ruta_de[v] == r1:
            continue
        n_t += 1
        dc, dq, dw, dv = delta_swap(c, v, E, I)
        if dq > 0 or dw > 0 or dv > 0:
            continue
        buf[n_f, 0] = v
        bufd[n_f] = dc
        n_f += 1
    return n_f, n_t


@njit(cache=True)
def delta_segmentos(c, l1, v, l2, E, I, ancho):
    """N3: delta (costo, exceso_Q, exceso_W) de intercambiar el segmento de r1
    que empieza en c (l1 clientes) con el de r2 que empieza en v (l2
    clientes). Los largos se recortan al final de cada ruta.

        r1 = ... a [S1] b ...      ->   r1' = ... a [S2] b ...
        r2 = ... p [S2] e ...      ->   r2' = ... p [S1] e ...

    Los segmentos conservan su sentido, así que solo cambian las cuatro
    aristas de los extremos (delta exacto también con matriz asimétrica).
    Ninguna ruta queda vacía ni se crea, así que no cambian g, f_i ni V.
    Devuelve costo infinito si c y v están en la misma ruta o si alguna ruta
    nueva no cabe en el ancho de la fila."""
    rutas, largo, dep_ruta, carga_ruta, carga_pref = E[0], E[1], E[2], E[3], E[5]
    ruta_de, pos_de, carga_dep = E[6], E[7], E[8]
    D, W, Q = I[0], I[3], I[5]
    r1 = ruta_de[c]
    r2 = ruta_de[v]
    if r1 == r2:
        return np.inf, 0, 0
    p1 = pos_de[c]
    p2 = pos_de[v]
    L1 = largo[r1]
    L2 = largo[r2]
    l1 = min(l1, L1 - p1 + 1)
    l2 = min(l2, L2 - p2 + 1)
    if L1 - l1 + l2 > ancho - 2 or L2 - l2 + l1 > ancho - 2:
        return np.inf, 0, 0
    a = rutas[r1, p1 - 1]
    b = rutas[r1, p1 + l1]
    s1i = rutas[r1, p1]
    s1f = rutas[r1, p1 + l1 - 1]
    p = rutas[r2, p2 - 1]
    e = rutas[r2, p2 + l2]
    s2i = rutas[r2, p2]
    s2f = rutas[r2, p2 + l2 - 1]
    dc = (D[a, s2i] + D[s2f, b] + D[p, s1i] + D[s1f, e]
          - D[a, s1i] - D[s1f, b] - D[p, s2i] - D[s2f, e])
    q1 = carga_pref[r1, p1 + l1 - 1] - carga_pref[r1, p1 - 1]      # carga de S1
    q2 = carga_pref[r2, p2 + l2 - 1] - carga_pref[r2, p2 - 1]      # carga de S2
    dq = (_exceso(carga_ruta[r1] - q1 + q2, Q) - _exceso(carga_ruta[r1], Q)
          + _exceso(carga_ruta[r2] - q2 + q1, Q) - _exceso(carga_ruta[r2], Q))
    dw = 0
    d1 = dep_ruta[r1]
    d2 = dep_ruta[r2]
    if d1 != d2:
        dw = (_exceso(carga_dep[d1] - q1 + q2, W[d1]) - _exceso(carga_dep[d1], W[d1])
              + _exceso(carga_dep[d2] - q2 + q1, W[d2]) - _exceso(carga_dep[d2], W[d2]))
    return dc, dq, dw


@njit(cache=True)
def aplicar_segmentos(c, l1, v, l2, E, I):
    """Aplica el intercambio de segmentos evaluado por delta_segmentos."""
    rutas, largo, dep_ruta, carga_pref = E[0], E[1], E[2], E[5]
    ruta_de, pos_de, carga_dep = E[6], E[7], E[8]
    r1 = ruta_de[c]
    r2 = ruta_de[v]
    p1 = pos_de[c]
    p2 = pos_de[v]
    L1 = largo[r1]
    L2 = largo[r2]
    l1 = min(l1, L1 - p1 + 1)
    l2 = min(l2, L2 - p2 + 1)
    q1 = carga_pref[r1, p1 + l1 - 1] - carga_pref[r1, p1 - 1]
    q2 = carga_pref[r2, p2 + l2 - 1] - carga_pref[r2, p2 - 1]
    d1 = dep_ruta[r1]
    d2 = dep_ruta[r2]
    # Paso 1: armar las secuencias nuevas en arreglos auxiliares.
    n1 = np.empty(L1 - l1 + l2, dtype=np.int64)
    n2 = np.empty(L2 - l2 + l1, dtype=np.int64)
    n1[:p1 - 1] = rutas[r1, 1:p1]
    n1[p1 - 1:p1 - 1 + l2] = rutas[r2, p2:p2 + l2]
    n1[p1 - 1 + l2:] = rutas[r1, p1 + l1:L1 + 1]
    n2[:p2 - 1] = rutas[r2, 1:p2]
    n2[p2 - 1:p2 - 1 + l1] = rutas[r1, p1:p1 + l1]
    n2[p2 - 1 + l1:] = rutas[r2, p2 + l2:L2 + 1]
    # Paso 2: escribirlas y actualizar cargas, distancias y posiciones.
    _escribir_fila(r1, d1, n1, L1, E)
    _escribir_fila(r2, d2, n2, L2, E)
    if d1 != d2:
        carga_dep[d1] += q2 - q1
        carga_dep[d2] += q1 - q2
    recalcular_ruta(r1, E, I)
    recalcular_ruta(r2, E, I)


@njit(cache=True)
def cerrar_reinsertando(i, E, I, prioridad, ancho):
    """N4 (VNS02): cierra el depósito i quitando sus rutas y reinserta cada uno
    de sus clientes, en el orden de 'prioridad' (números aleatorios por
    cliente), en la posición factible más barata:
      - dentro de una ruta de otro depósito abierto, si cabe en Q, en W del
        depósito y en el ancho de la fila; o
      - en una ruta nueva [d, c, d] de un depósito abierto d != i con
        vehículos libres (V_d) y capacidad (W_d).
    Devuelve (True, delta del costo) si todos caben. Si alguno no cabe
    devuelve (False, 0) y deja el estado a medio modificar: quien llama lo
    restaura (la sacudida se rechaza)."""
    rutas, largo, dep_ruta, carga_ruta, dist_ruta = E[0], E[1], E[2], E[3], E[4]
    carga_dep, nrutas_dep = E[8], E[9]
    D, q, f, W, V, Q, g = I[0], I[1], I[2], I[3], I[4], I[5], I[6]
    m = W.shape[0]
    K = largo.shape[0]
    mm = q.shape[0] - prioridad.shape[0]         # = m (los clientes empiezan en m)
    # Paso 1: sacar los clientes de i y liberar sus ranuras.
    n_c = 0
    for k in range(K):
        if largo[k] > 0 and dep_ruta[k] == i:
            n_c += largo[k]
    cl = np.empty(n_c, dtype=np.int64)
    dc = 0.0
    t = 0
    for k in range(K):
        if largo[k] > 0 and dep_ruta[k] == i:
            dc -= dist_ruta[k] + g               # desaparece la ruta
            for p in range(1, largo[k] + 1):
                cl[t] = rutas[k, p]
                t += 1
            for p in range(largo[k] + 2):
                rutas[k, p] = -1
            largo[k] = 0
            dep_ruta[k] = -1
            carga_ruta[k] = 0
            dist_ruta[k] = 0.0
    dc -= f[i]                                   # el depósito se cierra
    carga_dep[i] = 0
    nrutas_dep[i] = 0
    clave = np.empty(n_c, dtype=np.float64)
    for t in range(n_c):
        clave[t] = prioridad[cl[t] - mm]
    cl = cl[np.argsort(clave, kind="mergesort")]
    # Paso 2: reinserción, cliente por cliente.
    for t in range(n_c):
        c = cl[t]
        qc = q[c]
        mejor = np.inf
        mk = -1
        mp = -1
        md = -1
        for k in range(K):                       # (a) dentro de una ruta existente
            L = largo[k]
            if L == 0:
                continue
            d = dep_ruta[k]
            if carga_ruta[k] + qc > Q or carga_dep[d] + qc > W[d] or L + 1 > ancho - 2:
                continue
            for p in range(1, L + 2):
                a = rutas[k, p - 1]
                b = rutas[k, p]
                costo = D[a, c] + D[c, b] - D[a, b]
                if costo < mejor - EPS:          # desempate: la primera encontrada
                    mejor = costo
                    mk = k
                    mp = p
        for d in range(m):                       # (b) en una ruta nueva
            if d == i or nrutas_dep[d] == 0:
                continue
            if nrutas_dep[d] + 1 > V[d] or carga_dep[d] + qc > W[d]:
                continue
            costo = D[d, c] + D[c, d] + g
            if costo < mejor - EPS:
                mejor = costo
                mk = -1
                md = d
        if mejor == np.inf:
            return False, 0.0                    # no cabe: la sacudida se rechaza
        dc += mejor
        if mk >= 0:
            L = largo[mk]
            for p in range(L + 1, mp - 1, -1):   # desplazar a la derecha desde el depósito final
                rutas[mk, p + 1] = rutas[mk, p]
            rutas[mk, mp] = c
            largo[mk] = L + 1
            carga_dep[dep_ruta[mk]] += qc
            recalcular_ruta(mk, E, I)
        else:
            r = -1
            for k in range(K):                   # primera ranura libre
                if largo[k] == 0 and dep_ruta[k] == -1:
                    r = k
                    break
            rutas[r, 0] = md
            rutas[r, 1] = c
            rutas[r, 2] = md
            largo[r] = 1
            dep_ruta[r] = md
            nrutas_dep[md] += 1
            carga_dep[md] += qc
            recalcular_ruta(r, E, I)
    return True, dc


# =============================================================================
# 2. SACUDIDAS (devuelven movimientos aplicados, candidatos rechazados y delta)
# =============================================================================

def sacudida_relocate(est: Estado, vec, rng, s: int, par: ParametrosVNS, buf, bufd):
    """N1: s relocates aleatorios granulares. Para cada movimiento se sortea un
    cliente y se elige al azar entre sus inserciones factibles (equivale a
    sortear inserciones y descartar las infactibles); si el cliente no tiene
    ninguna, se sortea otro, hasta 'intentos' veces."""
    m, N = est.inst.m, est.inst.N
    hechos = rech = 0
    dc = 0.0
    for _ in range(s):
        for _t in range(par.intentos):
            c = int(rng.integers(m, N))
            n_f, n_t = candidatos_relocate(c, est.E, est.I, vec, est.ancho, buf, bufd)
            rech += n_t - n_f
            if n_f:
                k = int(rng.integers(n_f))
                aplicar_relocate(c, int(buf[k, 0]), int(buf[k, 1]), -1, est.E, est.I)
                dc += float(bufd[k])
                hechos += 1
                break
        else:
            break                                # sin movimiento factible: se corta la sacudida
    return hechos, rech, dc


def sacudida_swap(est: Estado, vec, rng, s: int, par: ParametrosVNS, buf, bufd):
    """N2: s swaps aleatorios granulares (misma regla de sorteo que N1)."""
    m, N = est.inst.m, est.inst.N
    hechos = rech = 0
    dc = 0.0
    for _ in range(s):
        for _t in range(par.intentos):
            c = int(rng.integers(m, N))
            n_f, n_t = candidatos_swap(c, est.E, est.I, vec, buf, bufd)
            rech += n_t - n_f
            if n_f:
                k = int(rng.integers(n_f))
                aplicar_swap(c, int(buf[k, 0]), est.E, est.I)
                dc += float(bufd[k])
                hechos += 1
                break
        else:
            break
    return hechos, rech, dc


def sacudida_segmentos(est: Estado, vec, rng, s: int, par: ParametrosVNS):
    """N3: s intercambios de segmentos. Se sortean un cliente c, uno de sus
    vecinos v y los largos l1, l2 en [1, largo_segmento]; si el intercambio
    es infactible (o c y v están en la misma ruta) se descarta y se sortea
    otro, hasta 'intentos' veces."""
    m, N = est.inst.m, est.inst.N
    hechos = rech = 0
    dc = 0.0
    for _ in range(s):
        for _t in range(par.intentos):
            c = int(rng.integers(m, N))
            v = int(vec[c, rng.integers(vec.shape[1])])
            l1 = int(rng.integers(1, par.largo_segmento + 1))
            l2 = int(rng.integers(1, par.largo_segmento + 1))
            d, dq, dw = delta_segmentos(c, l1, v, l2, est.E, est.I, est.ancho)
            if d == np.inf or dq > 0 or dw > 0:
                rech += 1
                continue
            aplicar_segmentos(c, l1, v, l2, est.E, est.I)
            dc += float(d)
            hechos += 1
            break
        else:
            break
    return hechos, rech, dc


def operaciones_n4(est: Estado, cap: np.ndarray, demanda: float) -> list[tuple[int, int, int]]:
    """Operaciones de depósito candidatas de N4, en orden fijo. Se omiten los
    cierres e intercambios que dejarían la capacidad efectiva abierta por
    debajo de la demanda (condición necesaria de factibilidad, P21): con
    rechazo, se descartarían de todos modos."""
    abiertos = np.flatnonzero(est.nrutas_dep > 0)
    cerrados = np.flatnonzero(est.nrutas_dep == 0)
    cap_ab = float(cap[abiertos].sum())
    ops = [(DEP_ABRIR, -1, int(j)) for j in cerrados]
    if len(abiertos) >= 2:
        ops += [(DEP_CERRAR, int(i), -1) for i in abiertos if cap_ab - cap[i] >= demanda]
    ops += [(DEP_INTERCAMBIAR, int(i), int(j)) for i in abiertos for j in cerrados
            if cap_ab - cap[i] + cap[j] >= demanda]
    return ops


def sacudida_deposito(est: Estado, respaldo: Estado, rng, par: ParametrosVNS,
                      cap: np.ndarray, demanda: float):
    """N4: una operación de depósito al azar (VNS02). 'respaldo' es la
    solución actual, para restaurar 'est' si una reinserción no cabe."""
    E, I = est.E, est.I
    if par.n4 == "rutas":                        # comparador: operaciones de la etapa 1 (D21)
        m = est.inst.m
        abiertos = np.flatnonzero(est.nrutas_dep > 0)
        ops = [(DEP_CERRAR, int(i), -1) for i in abiertos]
        ops += [(DEP_INTERCAMBIAR, int(i), int(j)) for i in abiertos for j in range(m) if est.nrutas_dep[j] == 0]
        ops += [(DEP_ABRIR, -1, int(j)) for j in range(m) if est.nrutas_dep[j] == 0]
        fact = []
        for op in ops:
            d = delta_deposito(op[0], op[1], op[2], E, I)
            if d[0] != np.inf and d[2] <= 0 and d[3] <= 0:
                fact.append((op, float(d[0])))
        if not fact:
            return 0, len(ops), 0.0
        op, d = fact[int(rng.integers(len(fact)))]
        aplicar_deposito(op[0], op[1], op[2], E, I)
        return 1, len(ops) - len(fact), d

    ops = operaciones_n4(est, cap, demanda)
    if not ops:
        return 0, 0, 0.0
    rech = 0
    for _t in range(par.intentos):
        tipo, i, j = ops[int(rng.integers(len(ops)))]
        dc = 0.0
        if tipo in (DEP_ABRIR, DEP_INTERCAMBIAR):  # abrir j moviendo rutas completas (D21)
            d = delta_deposito(DEP_ABRIR, -1, j, E, I)
            if d[0] == np.inf or d[2] > 0 or d[3] > 0:
                rech += 1
                continue
            aplicar_deposito(DEP_ABRIR, -1, j, E, I)
            dc += float(d[0])
            if tipo == DEP_ABRIR:
                return 1, rech, dc
        if est.nrutas_dep[i] > 0:                # cerrar i reinsertando sus clientes
            ok, d = cerrar_reinsertando(i, E, I, rng.random(est.inst.n), est.ancho)
            if not ok:
                est.copiar_desde(respaldo)       # rechazo: se deshace todo el intento
                rech += 1
                continue
            dc += float(d)
        return 1, rech, dc
    return 0, rech, 0.0


# =============================================================================
# 3. LA VNS
# =============================================================================

class VNS:
    """Una corrida de la VNS general sobre una instancia (ver encabezado)."""

    def __init__(self, inst: Instancia, semilla: int, parametros: ParametrosVNS | None = None,
                 vecinos: np.ndarray | None = None):
        self.inst = inst
        self.semilla = int(semilla)
        self.par = parametros or ParametrosVNS()
        if self.par.n4 not in ("clientes", "rutas"):
            raise ValueError("n4 debe ser 'clientes' o 'rutas'")
        if not self.par.vecindarios or any(v not in NOMBRES_VEC for v in self.par.vecindarios):
            raise ValueError(f"vecindarios válidos: {NOMBRES_VEC}")
        a, b = self.par.intensidad
        if not 1 <= a <= b:
            raise ValueError("la intensidad debe ser un rango [a, b] con 1 <= a <= b")
        self.rng = np.random.default_rng(self.semilla)
        self.vecinos = vecinos if vecinos is not None else listas_vecinos(inst, self.par.k_vecinos)
        self.cap = capacidad_efectiva(inst).astype(np.float64)
        self.demanda = float(inst.q[inst.m:].sum())

    def _sacudir(self, nombre: str, est: Estado, respaldo: Estado, s: int, buf, bufd):
        if nombre == "relocate":
            return sacudida_relocate(est, self.vecinos, self.rng, s, self.par, buf, bufd)
        if nombre == "swap":
            return sacudida_swap(est, self.vecinos, self.rng, s, self.par, buf, bufd)
        if nombre == "segmentos":
            return sacudida_segmentos(est, self.vecinos, self.rng, s, self.par)
        return sacudida_deposito(est, respaldo, self.rng, self.par, self.cap, self.demanda)

    def correr(self, sol_inicial: Solucion | None = None) -> ResultadoVNS:
        par, inst = self.par, self.inst
        t0 = time.perf_counter()
        # Solución inicial: constructiva + VND con la misma semilla (plan; igual
        # que la línea base de la etapa 2), dentro del tiempo de la corrida.
        sol_c, _ = constructiva(inst)
        costo_constructiva = sol_c.costo()
        if sol_inicial is None:
            act = Estado.desde_solucion(sol_c)
            vnd(act, self.vecinos, np.random.default_rng(self.semilla))
        else:
            act = Estado.desde_solucion(sol_inicial)
        if not act.es_factible():
            raise ValueError("la VNS (rechazo) necesita una solución inicial factible")
        trab = act.copia()                       # x' y x'' se construyen aquí
        f_act = act.costo()
        costo_inicial = f_act
        kmax = len(par.vecindarios)
        cont = {v: dict(intentos=0, fallidas=0, movimientos=0, rechazos=0, mejoras=0, monto=0.0)
                for v in par.vecindarios}
        conf_vis = {(act.nrutas_dep > 0).tobytes()}
        conf_acep = set(conf_vis)
        buf = np.empty((2 * self.vecinos.shape[1] + 2, 2), dtype=np.int64)
        bufd = np.empty(2 * self.vecinos.shape[1] + 2, dtype=np.float64)
        filas: list[np.ndarray] = []
        bloque = np.empty((4096, len(CAMPOS_TRAZA)), dtype=np.float64)
        nb = 0
        it_mejor, t_mejor = 0, 0.0

        k = 0
        it = 0
        while it < par.max_iteraciones and time.perf_counter() - t0 < par.tiempo_max:
            it += 1
            nombre = par.vecindarios[k]
            c = cont[nombre]
            s = int(self.rng.integers(par.intensidad[0], par.intensidad[1] + 1))
            # (a) Sacudida: x' al azar en N_k(x), con rechazo.
            trab.copiar_desde(act)
            hechos, rech, dc = self._sacudir(nombre, trab, act, s, buf, bufd)
            c["intentos"] += 1
            c["movimientos"] += hechos
            c["rechazos"] += rech
            mejora = 0
            if hechos == 0:                      # ningún punto factible: siguiente vecindario
                c["fallidas"] += 1
                f_sac = f_vnd = -1.0
                dep = -1
                k = (k + 1) % kmax
            else:
                f_sac = f_act + dc
                if trab.excesos() != (0, 0, 0):
                    raise RuntimeError(f"la sacudida {nombre} produjo una solución infactible")
                # (b) Búsqueda local: VND de la etapa 2 en modo estricto.
                res = vnd(trab, self.vecinos, self.rng)
                if abs(res.costo_inicial - f_sac) > 1e-4:
                    raise RuntimeError(f"el delta de la sacudida {nombre} no coincide con el recálculo")
                f_vnd = res.costo_final
                if trab.excesos() != (0, 0, 0):
                    raise RuntimeError("el VND produjo una solución infactible")
                abiertos = trab.nrutas_dep > 0
                dep = int(abiertos.sum())
                conf_vis.add(abiertos.tobytes())
                # (c) Mover o no.
                if f_vnd < f_act - EPS:
                    act.copiar_desde(trab)
                    c["mejoras"] += 1
                    c["monto"] += f_act - f_vnd
                    f_act = f_vnd
                    mejora = 1
                    it_mejor, t_mejor = it, time.perf_counter() - t0
                    conf_acep.add(abiertos.tobytes())
                    k = 0                        # volver a N1
                else:
                    k = (k + 1) % kmax           # siguiente vecindario (tras N_kmax, N1)
            bloque[nb] = (it, par.vecindarios.index(nombre) + 1, hechos, rech, f_sac, f_vnd, f_act, mejora,
                          dep, time.perf_counter() - t0)
            nb += 1
            if nb == bloque.shape[0]:
                filas.append(bloque.copy())
                nb = 0
        filas.append(bloque[:nb].copy())

        # Control final de la evaluación incremental.
        if not act.es_factible() or abs(act.costo() - f_act) > 1e-4:
            raise RuntimeError("la solución final no es factible o su costo no coincide con el seguido")
        for v in cont.values():
            v["monto"] = round(v["monto"], 4)
        sol = act.a_solucion()
        return ResultadoVNS(
            solucion=sol, costo=sol.costo(), semilla=self.semilla, iteraciones=it,
            tiempo=time.perf_counter() - t0, tiempo_mejor=t_mejor, iteracion_mejor=it_mejor,
            costo_inicial=costo_inicial, costo_constructiva=costo_constructiva, por_vecindario=cont,
            configuraciones_visitadas=len(conf_vis), configuraciones_aceptadas=len(conf_acep),
            traza=np.vstack(filas), parametros=asdict(par))


def vns(inst: Instancia, semilla: int, parametros: ParametrosVNS | None = None,
        vecinos: np.ndarray | None = None, sol_inicial: Solucion | None = None) -> ResultadoVNS:
    """Envoltorio: una corrida de la VNS."""
    return VNS(inst, semilla, parametros, vecinos).correr(sol_inicial)


__all__ = ["CAMPOS_TRAZA", "NOMBRES_VEC", "ParametrosVNS", "ResultadoVNS", "VNS", "aplicar_segmentos",
           "candidatos_relocate", "candidatos_swap", "cerrar_reinsertando", "delta_segmentos",
           "operaciones_n4", "sacudida_deposito", "vns"]
