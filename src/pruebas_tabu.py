# =============================================================================
#  pruebas_tabu.py — Pruebas de la búsqueda tabú (etapa 5) y de los recorridos
#  compartidos optimizados (T1)
#
#  A. Núcleos
#     A1. Los recorridos mejor_* de clrp_movimientos (deltas en línea, T1) dan
#         exactamente lo mismo que los recorridos originales aprobados en la
#         etapa 1 (incluidos abajo como _ref_*, que llaman a los delta_*), en
#         estados factibles e infactibles y en los cuatro modos (estricto o
#         penalizado; primera o mejor mejora).
#     A2. El núcleo tabú mejor_admisible da lo mismo que una versión de
#         referencia que usa los delta_* aprobados (_ref_mejor_admisible).
#     A3. Lista tabú y aspiración en un caso diseñado: un movimiento tabú no
#         se elige, salvo que lleve a una factible mejor que la mejor conocida.
#     A4. Operaciones de depósito: condición de cobertura (TS04) y tabú de
#         estado del depósito.
#     A5. Regla de la penalización adaptativa (actualizar_lambdas).
#  B. Corridas completas en instancias aleatorias: la mejor reportada es
#     factible (verificador propio) y no peor que la inicial; el costo seguido
#     con los deltas coincide con el recálculo (lo comprueba el módulo);
#     determinismo con la misma semilla; reproducción por iteraciones (AG03);
#     la variante estricta nunca es infactible y la adaptativa alterna.
#  C. Núcleos compilados = Python puro (misma corrida con y sin Numba).
#
#  Uso: python src/pruebas_tabu.py        (código de salida 1 si algo falla)
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager

import numpy as np

import clrp_estado
import clrp_movimientos as MOV
import clrp_tabu as TB
from clrp_base import verificar_solucion
from clrp_constructiva import constructiva
from clrp_estado import NUMBA_DISPONIBLE, Estado, listas_vecinos, njit
from clrp_movimientos import (EPS_MEJORA, _valor, delta_2opt, delta_2opt_estrella, delta_relocate,
                              delta_swap, DEP_ABRIR, DEP_CERRAR)
from clrp_tabu import (OPT, OPTE, REL, SWP, ParametrosTabu, actualizar_lambdas, busqueda_tabu,
                       mejor_admisible, mejor_deposito_admisible)
from clrp_vnd import vnd
from pruebas_aco import instancia_ajustada
from pruebas_constructiva import crear_instancia, instancia_aleatoria

SEMILLA = 20265
EPS = 1e-6

# =============================================================================
# Implementaciones de referencia (código original aprobado, sin cambios salvo
# el nombre): recorren los vecindarios llamando a los delta_* de la etapa 1.
# =============================================================================

@njit(cache=True)
def _ref_mejor_relocate(E, I, vecinos, orden, lambdas, estricto, primera_mejora, ancho):
    """Recorre el vecindario granular de relocate.

    Para cada cliente c (en el orden dado) se evalúa:
      - insertarlo justo antes y justo después de cada uno de sus vecinos;
      - moverlo a una ruta nueva en su propio depósito.
    Devuelve (valor, c, r2, j, d2, d_costo, d_Q, d_W, d_V) del mejor
    movimiento con valor < -EPS_MEJORA, o c = -1 si ninguno mejora. Con
    primera_mejora=True devuelve el primero que mejora.
    """
    largo, dep_ruta, ruta_de, pos_de = E[1], E[2], E[6], E[7]
    mejor_val = -EPS_MEJORA
    m_c, m_r2, m_j, m_d2 = -1, -1, -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    K = vecinos.shape[1]
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        for t in range(-1, 2 * K):
            if t == -1:                          # ruta nueva en el depósito de c
                if largo[r1] == 1:
                    continue                     # ya está sola: no cambiaría nada
                r2, j, d2 = -1, 0, dep_ruta[r1]
            else:
                v = vecinos[c, t // 2]
                r2 = ruta_de[v]
                j = pos_de[v] + (t % 2)          # t par: antes de v; t impar: después de v
                d2 = -1
                if r2 != r1 and largo[r2] + 1 > ancho - 2:
                    continue                     # la ruta destino no cabe en la fila
            dc, dq, dw, dv = delta_relocate(c, r2, j, d2, E, I)
            val = _valor(dc, dq, dw, dv, lambdas, estricto)
            if val < mejor_val:
                mejor_val = val
                m_c, m_r2, m_j, m_d2 = c, r2, j, d2
                m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
                if primera_mejora:
                    return mejor_val, m_c, m_r2, m_j, m_d2, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_c, m_r2, m_j, m_d2, m_dc, m_dq, m_dw, m_dv


@njit(cache=True)
def _ref_mejor_swap(E, I, vecinos, orden, lambdas, estricto, primera_mejora):
    """Recorre el vecindario granular de swap.

    Para cada cliente c y cada vecino v se evalúan tres intercambios, para que
    c termine en la zona de v: con v (c ocupa el lugar de v), con el anterior
    de v (c queda justo antes de v) y con el siguiente de v (c queda justo
    después). Se omiten los depósitos y el propio c.
    Devuelve (valor, c, d, d_costo, d_Q, d_W, d_V) con c = -1 si ninguno mejora.
    """
    rutas, ruta_de, pos_de = E[0], E[6], E[7]
    m = I[2].shape[0]                            # los nodos < m son depósitos
    mejor_val = -EPS_MEJORA
    m_c, m_d = -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    for idx in range(orden.shape[0]):
        c = orden[idx]
        for t in range(vecinos.shape[1]):
            v = vecinos[c, t]
            rv = ruta_de[v]
            kv = pos_de[v]
            for opcion in range(3):
                if opcion == 0:
                    d = v
                elif opcion == 1:
                    d = rutas[rv, kv - 1]        # anterior de v
                else:
                    d = rutas[rv, kv + 1]        # siguiente de v
                if d < m or d == c:
                    continue
                dc, dq, dw, dv = delta_swap(c, d, E, I)
                val = _valor(dc, dq, dw, dv, lambdas, estricto)
                if val < mejor_val:
                    mejor_val = val
                    m_c, m_d = c, d
                    m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
                    if primera_mejora:
                        return mejor_val, m_c, m_d, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_c, m_d, m_dc, m_dq, m_dw, m_dv


@njit(cache=True)
def _ref_mejor_2opt(E, I, vecinos, orden, lambdas, estricto, primera_mejora):
    """Recorre el vecindario granular de 2-opt.

    Para cada cliente c y cada vecino v en su misma ruta se evalúan las dos
    inversiones que dejan a c y v contiguos. Si c está en la posición a y v en
    la b (a < b): invertir a+1..b crea la arista (x_a, x_b) dejando el tramo
    después de x_a; invertir a..b-1 crea la misma arista dejando el tramo antes.
    Devuelve (valor, r, i, k, d_costo, 0, 0, 0) con r = -1 si ninguno mejora.
    """
    ruta_de, pos_de = E[6], E[7]
    mejor_val = -EPS_MEJORA
    m_r, m_i, m_k = -1, -1, -1
    m_dc = 0.0
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r = ruta_de[c]
        pc = pos_de[c]
        for t in range(vecinos.shape[1]):
            v = vecinos[c, t]
            if ruta_de[v] != r:
                continue
            pv = pos_de[v]
            a = pc if pc < pv else pv
            b = pv if pc < pv else pc
            for opcion in range(2):
                i = a + 1 if opcion == 0 else a
                k = b if opcion == 0 else b - 1
                if i >= k:
                    continue                     # tramo de un solo nodo: no cambia nada
                dc = delta_2opt(r, i, k, E, I)[0]
                val = _valor(dc, 0, 0, 0, lambdas, estricto)
                if val < mejor_val:
                    mejor_val = val
                    m_r, m_i, m_k = r, i, k
                    m_dc = dc
                    if primera_mejora:
                        return mejor_val, m_r, m_i, m_k, m_dc, 0, 0, 0
    return mejor_val, m_r, m_i, m_k, m_dc, 0, 0, 0


@njit(cache=True)
def _ref_mejor_2opt_estrella(E, I, vecinos, orden, lambdas, estricto, primera_mejora, ancho):
    """Recorre el vecindario granular de 2-opt*.

    Para cada cliente c (ruta r1, posición pc) y cada vecino v en otra ruta
    (r2, posición pv) se evalúan los dos cortes que dejan a c y v contiguos:
      (i, k) = (pc, pv-1): r1 queda … c, v, … (c seguido de la cola de r2 desde v)
      (i, k) = (pc-1, pv): r2 queda … v, c, … (v seguido de la cola de r1 desde c)
    Devuelve (valor, r1, i, r2, k, d_costo, d_Q, d_W, d_V) con r1 = -1 si ninguno mejora.
    """
    largo, ruta_de, pos_de = E[1], E[6], E[7]
    mejor_val = -EPS_MEJORA
    m_r1, m_i, m_r2, m_k = -1, -1, -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        pc = pos_de[c]
        L1 = largo[r1]
        for t in range(vecinos.shape[1]):
            v = vecinos[c, t]
            r2 = ruta_de[v]
            if r2 == r1:
                continue
            pv = pos_de[v]
            L2 = largo[r2]
            for opcion in range(2):
                i = pc if opcion == 0 else pc - 1
                k = pv - 1 if opcion == 0 else pv
                if i + L2 - k > ancho - 2 or k + L1 - i > ancho - 2:
                    continue                     # alguna ruta nueva no cabe en la fila
                dc, dq, dw, dv = delta_2opt_estrella(r1, i, r2, k, E, I)
                val = _valor(dc, dq, dw, dv, lambdas, estricto)
                if val < mejor_val:
                    mejor_val = val
                    m_r1, m_i, m_r2, m_k = r1, i, r2, k
                    m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
                    if primera_mejora:
                        return mejor_val, m_r1, m_i, m_r2, m_k, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_r1, m_i, m_r2, m_k, m_dc, m_dq, m_dw, m_dv


@njit(cache=True)
def _ref_mejor_admisible(E, I, vecinos, orden, lam, T, it, costo, ex, mejor_fact, ancho, estricto):
    """Mejor vecino admisible de relocate, swap, 2-opt y 2-opt* (aunque empeore).
    Devuelve (val, tipo, a, b, c, d, dc, dq, dw, dv, tabu_aspirado)."""
    rutas, largo, dep_ruta, ruta_de, pos_de = E[0], E[1], E[2], E[6], E[7]
    m = I[2].shape[0]
    K = vecinos.shape[1]
    bv = np.inf
    bt, ba, bb, bc, bd = -1, -1, -1, -1, -1
    bdc, bdq, bdw, bdv = 0.0, 0, 0, 0
    basp = False
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        pc = pos_de[c]
        L1 = largo[r1]
        # ---- relocate
        for t in range(-1, 2 * K):
            if t == -1:
                if L1 == 1:
                    continue
                r2, j, d2 = -1, 0, dep_ruta[r1]
            else:
                v = vecinos[c, t // 2]
                r2 = ruta_de[v]
                j = pos_de[v] + (t % 2)
                d2 = -1
                if r2 != r1 and largo[r2] + 1 > ancho - 2:
                    continue
            dc, dq, dw, dv = delta_relocate(c, r2, j, d2, E, I)
            if estricto and (dq > 0 or dw > 0 or dv > 0):
                continue
            val = (dc + lam[0] * dq + lam[1] * dw + lam[2] * dv)
            if val >= bv:
                continue
            asp = False
            if r2 == r1:
                if val >= -EPS:          # intra-ruta: solo si mejora
                    continue
            elif r2 >= 0 and T[c, r2] > it:
                if not (ex[0] + dq == 0 and ex[1] + dw == 0 and ex[2] + dv == 0 and costo + dc < mejor_fact - 1e-6):
                    continue
                asp = True
            bv = val; bt, ba, bb, bc, bd = REL, c, r2, j, d2
            bdc, bdq, bdw, bdv = dc, dq, dw, dv; basp = asp
        # ---- swap, 2-opt y 2-opt* con cada vecino
        for t in range(K):
            v = vecinos[c, t]
            rv = ruta_de[v]
            kv = pos_de[v]
            for op in range(3):
                if op == 0:
                    d = v
                elif op == 1:
                    d = rutas[rv, kv - 1]
                else:
                    d = rutas[rv, kv + 1]
                if d < m or d == c:
                    continue
                dc, dq, dw, dv = delta_swap(c, d, E, I)
                if estricto and (dq > 0 or dw > 0 or dv > 0):
                    continue
                val = (dc + lam[0] * dq + lam[1] * dw + lam[2] * dv)
                if val >= bv:
                    continue
                asp = False
                rd = ruta_de[d]
                if rd == r1:
                    if val >= -EPS:
                        continue
                elif T[c, rd] > it or T[d, r1] > it:
                    if not (ex[0] + dq == 0 and ex[1] + dw == 0 and ex[2] + dv == 0 and costo + dc < mejor_fact - 1e-6):
                        continue
                    asp = True
                bv = val; bt, ba, bb, bc, bd = SWP, c, d, -1, -1
                bdc, bdq, bdw, bdv = dc, dq, dw, dv; basp = asp
            if rv == r1:
                # 2-opt (intra): solo si mejora
                a = pc if pc < kv else kv
                b = kv if pc < kv else pc
                for op in range(2):
                    i = a + 1 if op == 0 else a
                    k = b if op == 0 else b - 1
                    if i >= k:
                        continue
                    dc = delta_2opt(r1, i, k, E, I)[0]
                    if dc >= -EPS or dc >= bv:
                        continue
                    bv = dc; bt, ba, bb, bc, bd = OPT, r1, i, k, -1
                    bdc, bdq, bdw, bdv = dc, 0, 0, 0; basp = False
            else:
                L2 = largo[rv]
                for op in range(2):
                    i = pc if op == 0 else pc - 1
                    k = kv - 1 if op == 0 else kv
                    if i + L2 - k > ancho - 2 or k + L1 - i > ancho - 2:
                        continue
                    dc, dq, dw, dv = delta_2opt_estrella(r1, i, rv, k, E, I)
                    if estricto and (dq > 0 or dw > 0 or dv > 0):
                        continue
                    val = (dc + lam[0] * dq + lam[1] * dw + lam[2] * dv)
                    if val >= bv:
                        continue
                    asp = False
                    # cabezas de las colas que cambian de ruta
                    tab = False
                    if i < L1 and T[rutas[r1, i + 1], rv] > it:
                        tab = True
                    if k < L2 and T[rutas[rv, k + 1], r1] > it:
                        tab = True
                    if tab:
                        if not (ex[0] + dq == 0 and ex[1] + dw == 0 and ex[2] + dv == 0 and costo + dc < mejor_fact - 1e-6):
                            continue
                        asp = True
                    bv = val; bt, ba, bb, bc, bd = OPTE, r1, i, rv, k
                    bdc, bdq, bdw, bdv = dc, dq, dw, dv; basp = asp
    return bv, bt, ba, bb, bc, bd, bdc, bdq, bdw, bdv, basp


# =============================================================================
# Utilidades
# =============================================================================

@contextmanager
def python_puro():
    """Reemplaza los núcleos compilados por su versión en Python (py_func)."""
    modulos = (TB, MOV, clrp_estado)
    originales = [(mod, k, v) for mod in modulos for k, v in vars(mod).items() if hasattr(v, "py_func")]
    try:
        for mod, k, v in originales:
            setattr(mod, k, v.py_func)
        yield
    finally:
        for mod, k, v in originales:
            setattr(mod, k, v)


def estado_inicial(inst, semilla: int) -> tuple[Estado, np.ndarray]:
    vec = listas_vecinos(inst, 25)
    sol, _ = constructiva(inst)
    est = Estado.desde_solucion(sol)
    vnd(est, vec, np.random.default_rng(semilla))
    return est, vec


def paso_penalizado(est, vec, T, it, rng, lam, costo, ex, bt: TB.BusquedaTabu, perm):
    """Aplica el mejor admisible con pesos dados (para visitar estados infactibles)."""
    cl = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    r = mejor_admisible(est.E, est.I, vec, rng.permutation(cl), lam, T, it, costo, ex, costo,
                        est.ancho, False)
    if r[1] < 0:
        return costo
    bt._aplicar(est, r, T, it, perm)
    ex += np.array(r[7:10], dtype=np.int64)
    return costo + r[6]


# =============================================================================
# A. Núcleos
# =============================================================================

def parte_a(rng, n_inst: int, pasos: int) -> list[str]:
    fallos: list[str] = []
    print("\nA1-A2. Recorridos optimizados = referencia (estados factibles e infactibles)")
    comp1 = comp2 = 0
    for k in range(n_inst):
        inst = (instancia_aleatoria if k % 2 == 0 else instancia_ajustada)(rng, k)
        est, vec = estado_inicial(inst, k)
        bt = TB.BusquedaTabu(inst, k, ParametrosTabu(), vec)
        perm = TB._Azar(np.random.default_rng(k), 7, 15)
        T = np.zeros((inst.N, inst.n), dtype=np.int64)
        costo, ex = est.costo(), np.array(est.excesos(), dtype=np.int64)
        cl = np.arange(inst.m, inst.N, dtype=np.int64)
        for it in range(1, pasos + 1):
            orden = rng.permutation(cl)
            lam = 10.0 ** rng.uniform(-2, 3, 3)
            for estr in (True, False):
                for pm in (True, False):
                    for nombre, extra in (("mejor_relocate", (est.ancho,)), ("mejor_swap", ()),
                                          ("mejor_2opt", ()), ("mejor_2opt_estrella", (est.ancho,))):
                        args = (est.E, est.I, vec, orden, lam, estr, pm) + extra
                        a = getattr(MOV, nombre)(*args)
                        b = globals()["_ref_" + nombre](*args)
                        comp1 += 1
                        if a != b:
                            fallos.append(f"A1 {inst.nombre} {nombre}: {a} != {b}")
                mf = costo - 50.0 if it % 3 == 0 else costo + 50.0   # con y sin aspiración posible
                a = mejor_admisible(est.E, est.I, vec, orden, lam, T, it, costo, ex, mf, est.ancho, estr)
                b = _ref_mejor_admisible(est.E, est.I, vec, orden, lam, T, it, costo, ex, mf, est.ancho, estr)
                comp2 += 1
                if a != b:
                    fallos.append(f"A2 {inst.nombre}: {a} != {b}")
            costo = paso_penalizado(est, vec, T, it, rng, np.array([0.5, 0.5, 0.5]), costo, ex, bt, perm)
        if est.revisar() or abs(est.costo() - costo) > 1e-6 or tuple(ex) != est.excesos():
            fallos.append(f"A1 {inst.nombre}: el estado quedó incoherente tras los pasos")
    print(f"   {comp1} comparaciones de recorridos compartidos y {comp2} del núcleo tabú: "
          f"{'OK, idénticos' if not fallos else f'{len(fallos)} diferencias'}")

    # A3. Lista tabú y aspiración en un caso diseñado.
    print("\nA3. Lista tabú y aspiración")
    inst = crear_instancia("tabu_a3", [[0, 0], [100, 0]],
                           [[10, 0], [12, 0], [88, 0], [90, 0], [50, 1]], [1, 1, 1, 1, 1], 10,
                           g=0.0, f=[10.0, 10.0], W=[50, 50], V=[5, 5])
    from clrp_base import Solucion
    m = inst.m
    sol = Solucion.desde_listas(inst, [(0, [m, m + 1]), (1, [m + 2, m + 3, m + 4])])
    est = Estado.desde_solucion(sol)
    vec = listas_vecinos(inst, 4)
    cl = np.arange(m, inst.N, dtype=np.int64)
    lam = np.ones(3)
    ex = np.zeros(3, dtype=np.int64)
    c0 = est.costo()
    T = np.zeros((inst.N, inst.n), dtype=np.int64)
    libre = mejor_admisible(est.E, est.I, vec, cl, lam, T, 1, c0, ex, c0, est.ancho, False)
    # el mejor movimiento libre lleva al cliente del centro (m+4) a la ruta 0
    # (puede ser un relocate o un 2-opt* equivalente; se comprueba el efecto)
    prueba = est.copia()
    TB.BusquedaTabu(inst, 0, ParametrosTabu(), vec)._aplicar(prueba, libre, T.copy(), 1, TB._Azar(np.random.default_rng(0), 7, 15))
    ok_libre = libre[6] < 0 and int(prueba.ruta_de[m + 4]) == 0
    T[m + 4, 0] = 10                                       # ahora es tabú volver a la ruta 0
    tabu_sin = mejor_admisible(est.E, est.I, vec, cl, lam, T, 1, c0, ex, c0 - 1000.0, est.ancho, False)
    tabu_con = mejor_admisible(est.E, est.I, vec, cl, lam, T, 1, c0, ex, c0, est.ancho, False)
    expira = mejor_admisible(est.E, est.I, vec, cl, lam, T, 10, c0, ex, c0 - 1000.0, est.ancho, False)
    prueba = est.copia()
    TB.BusquedaTabu(inst, 0, ParametrosTabu(), vec)._aplicar(prueba, tabu_sin, T.copy(), 1, TB._Azar(np.random.default_rng(0), 7, 15))
    ok_sin = int(prueba.ruta_de[m + 4]) != 0 and not tabu_sin[10]
    ok_con = tabu_con[1:7] == libre[1:7] and tabu_con[10]
    ok_exp = expira[1:7] == libre[1:7] and not expira[10]
    for ok, txt in ((ok_libre, "mejor movimiento libre"), (ok_sin, "tabú sin aspiración se descarta"),
                    (ok_con, "tabú con aspiración se admite"), (ok_exp, "el tabú expira en su iteración")):
        print(f"   {txt}: {'OK' if ok else 'FALLO'}")
        if not ok:
            fallos.append(f"A3: {txt}")
    # Un movimiento que empeora se elige si es el mejor admisible (nada mejora).
    est2 = est.copia()
    MOV.relocate_aplicar(est2, m + 4, 0, 3)
    while True:
        mv = MOV.relocate_mejor(est2, vec, estricto=True)
        if mv is None:
            break
        MOV.relocate_aplicar(est2, mv.c, mv.r2, mv.j, mv.d2)
    r = mejor_admisible(est2.E, est2.I, vec, cl, lam, np.zeros_like(T), 1, est2.costo(), ex,
                        est2.costo(), est2.ancho, True)
    ok_peor = r[1] >= 0 and r[0] > -EPS
    print(f"   en un óptimo local se elige el mejor vecino aunque empeore: {'OK' if ok_peor else 'FALLO'}")
    if not ok_peor:
        fallos.append("A3: no elige un vecino que empeora en un óptimo local")

    # A4. Operaciones de depósito: cobertura y tabú.
    print("\nA4. Operaciones de depósito: cobertura (TS04) y tabú de estado")
    inst = crear_instancia("tabu_a4", [[0, 0], [50, 0], [100, 0]],
                           [[2, 1], [3, 2], [48, 1], [52, 2], [98, 1], [97, 2]], [5, 5, 5, 5, 5, 5], 10,
                           g=0.0, f=[100.0, 5000.0, 100.0], W=[15, 15, 15], V=[2, 2, 2])
    m = inst.m
    sol = Solucion.desde_listas(inst, [(0, [m, m + 1]), (1, [m + 2, m + 3]), (2, [m + 4, m + 5])])
    est = Estado.desde_solucion(sol)
    cap = np.minimum(inst.W, inst.V * inst.Q).astype(np.float64)   # 15 + 15 + 15 = 45 >= 30
    Tdep = np.zeros(m, dtype=np.int64)
    ex = np.zeros(3, dtype=np.int64)
    c0 = est.costo()
    sin_cob = mejor_deposito_admisible(est.E, est.I, np.ones(3), Tdep, 1, c0, ex, c0, False, cap, -1.0)
    con_cob = mejor_deposito_admisible(est.E, est.I, np.ones(3), Tdep, 1, c0, ex, c0, False, cap, 30.0)
    # cerrar el depósito caro (1) ahorra 5000 y deja 30 de capacidad: cubre 30
    ok1 = sin_cob[1] == DEP_CERRAR and sin_cob[2] == 1 and con_cob[1] == DEP_CERRAR and con_cob[2] == 1
    con_cob2 = mejor_deposito_admisible(est.E, est.I, np.ones(3), Tdep, 1, c0, ex, c0, False, cap, 31.0)
    ok2 = not (con_cob2[1] == DEP_CERRAR)                  # con demanda 31 ningún cierre cubre
    Tdep[1] = 5
    tabu = mejor_deposito_admisible(est.E, est.I, np.ones(3), Tdep, 1, c0, ex, c0 - 1e9, False, cap, 30.0)
    ok3 = not (tabu[1] == DEP_CERRAR and tabu[2] == 1)
    for ok, txt in ((ok1, "cierra el depósito caro cuando la cobertura lo permite"),
                    (ok2, "ningún cierre si dejaría la capacidad abierta bajo la demanda"),
                    (ok3, "un depósito tabú no cambia de estado sin aspiración")):
        print(f"   {txt}: {'OK' if ok else 'FALLO'}")
        if not ok:
            fallos.append(f"A4: {txt}")

    # A5. Regla de la penalización adaptativa.
    print("\nA5. Penalización adaptativa (Talbi, ej. 1.39)")
    lam = np.array([4.0, 4.0, 4.0])
    ventana = np.zeros((10, 3), dtype=np.bool_)
    ventana[:, 0] = True                                   # Q violada siempre -> sube
    ventana[3, 1] = True                                   # W violada a veces -> igual
    actualizar_lambdas(lam, ventana, 2.0, 1.0, 1e6)        # V nunca violada -> baja
    ok = lam.tolist() == [8.0, 4.0, 2.0]
    lam2 = np.array([1.0, 1e6, 1.0])
    ventana[:] = False
    ventana[:, 1] = True
    actualizar_lambdas(lam2, ventana, 2.0, 1.0, 1e6)       # topes: piso 1 y techo 1e6
    ok = ok and lam2.tolist() == [1.0, 1e6, 1.0]
    print(f"   sube, se mantiene, baja y respeta los topes: {'OK' if ok else 'FALLO'}")
    if not ok:
        fallos.append(f"A5: pesos {lam.tolist()} y {lam2.tolist()}")
    return fallos


# =============================================================================
# B. Corridas completas
# =============================================================================

def parte_b(rng, n_inst: int, iteraciones: int) -> list[str]:
    fallos: list[str] = []
    print(f"\nB. Corridas completas en {n_inst} instancias aleatorias ({iteraciones} iteraciones)")
    alternan = 0
    for k in range(n_inst):
        inst = (instancia_aleatoria if k % 3 else instancia_ajustada)(rng, 100 + k)
        sem = int(rng.integers(1 << 30))
        vec = listas_vecinos(inst, 25)
        base = dict(tiempo_max=float("inf"), max_iteraciones=iteraciones, iter_sin_mejora=150)
        res = {}
        for pen in ("adaptativa", "estricta"):
            r1 = busqueda_tabu(inst, sem, ParametrosTabu(penalizacion=pen, **base), vec)
            r2 = busqueda_tabu(inst, sem, ParametrosTabu(penalizacion=pen, **base), vec)
            res[pen] = r1
            v = verificar_solucion(r1.solucion)
            if not v.factible or abs(v.costo_recalculado - r1.costo) > 1e-4:
                fallos.append(f"B {inst.nombre} {pen}: la mejor reportada no es factible")
            if r1.costo > r1.costo_inicial + 1e-6:
                fallos.append(f"B {inst.nombre} {pen}: peor que la solución inicial")
            if r1.costo != r2.costo or not np.array_equal(r1.traza[:, :-1], r2.traza[:, :-1]):
                fallos.append(f"B {inst.nombre} {pen}: no es determinista")
        fact = res["adaptativa"].traza[:, 3]
        if res["estricta"].traza[:, 3].min() < 1:
            fallos.append(f"B {inst.nombre}: la variante estricta visitó soluciones infactibles")
        alternan += int(fact.min() == 0 and fact.max() == 1)
        print(f"   {inst.nombre:14s} n={inst.n:3d}: inicial {res['adaptativa'].costo_inicial:9.2f} | "
              f"adaptativa {res['adaptativa'].costo:9.2f} ({100 * (1 - fact.mean()):4.1f} % infactibles, "
              f"{res['adaptativa'].cambios_factibilidad} cambios) | estricta {res['estricta'].costo:9.2f}")
    print(f"   instancias donde la adaptativa alterna entre factible e infactible: {alternan} de {n_inst}")
    if alternan < n_inst // 2:
        fallos.append(f"B: la adaptativa alterna solo en {alternan} de {n_inst} instancias")

    # B2. Reproducción por iteraciones (AG03): una corrida con límite de tiempo
    # se repite con max_iteraciones = las que completó y sin límite de tiempo.
    print("\nB2. Reproducción por iteraciones")
    for k in range(3):
        inst = instancia_aleatoria(rng, 200 + k)
        vec = listas_vecinos(inst, 25)
        sem = int(rng.integers(1 << 30))
        r = busqueda_tabu(inst, sem, ParametrosTabu(tiempo_max=0.5, iter_sin_mejora=150), vec)
        r2 = busqueda_tabu(inst, sem, ParametrosTabu(tiempo_max=float("inf"), max_iteraciones=r.iteraciones,
                                                     iter_sin_mejora=150), vec)
        ok = r.costo == r2.costo and np.array_equal(r.traza[:, :-1], r2.traza[:, :-1])
        print(f"   {inst.nombre}: {r.iteraciones} iteraciones -> {'OK, idéntica' if ok else 'DISTINTA'}")
        if not ok:
            fallos.append(f"B2 {inst.nombre}: no se reproduce por iteraciones")
    return fallos


# =============================================================================
# C. Compilado = Python puro
# =============================================================================

def parte_c(rng) -> list[str]:
    if not NUMBA_DISPONIBLE:
        print("\nC. Omitida: Numba no está instalada")
        return []
    print("\nC. Núcleos compilados = Python puro")
    casos = [(g(rng, 300 + k), int(rng.integers(1 << 30)))
             for k, g in enumerate((instancia_aleatoria, instancia_ajustada))]

    def ejecutar():
        salida = []
        for inst, sem in casos:
            par = ParametrosTabu(tiempo_max=float("inf"), max_iteraciones=120, iter_sin_mejora=40,
                                 frecuencia_deposito=25)
            r = busqueda_tabu(inst, sem, par, listas_vecinos(inst, 25))
            salida.append((r.costo, r.traza[:, :-1].tolist()))
        return salida

    compilado = ejecutar()
    with python_puro():
        puro = ejecutar()
    iguales = compilado == puro
    print(f"   2 corridas de 120 iteraciones: {'OK, idénticas' if iguales else 'DISTINTAS'}")
    return [] if iguales else ["C: resultados distintos entre Numba y Python puro"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de la búsqueda tabú (etapa 5)")
    ap.add_argument("--instancias-a", type=int, default=8, help="instancias para A1-A2")
    ap.add_argument("--pasos", type=int, default=40, help="pasos por instancia en A1-A2")
    ap.add_argument("--instancias-b", type=int, default=9, help="instancias para B")
    ap.add_argument("--iteraciones", type=int, default=1500, help="iteraciones por corrida en B")
    args = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")
    resultado = {"A": parte_a(rng, args.instancias_a, args.pasos),
                 "B": parte_b(rng, args.instancias_b, args.iteraciones), "C": parte_c(rng)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
