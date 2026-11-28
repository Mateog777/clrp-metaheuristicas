# =============================================================================
#  clrp_movimientos.py — ETAPA 1, pasos 5 y 8: movimientos con evaluación delta
#
#  Cada movimiento tiene tres piezas compiladas con Numba:
#    delta_*    cuánto cambian el costo y los excesos (Q, W, V) si se aplica,
#               sin modificar el estado.
#    aplicar_*  lo aplica y actualiza solo las rutas y depósitos afectados.
#    mejor_*    recorre el vecindario granular completo (listas de vecinos) y
#               devuelve el mejor movimiento, o el primero que mejora.
#  Más funciones envoltorio en Python que validan los argumentos.
#
#  Movimientos implementados hasta ahora:
#    1. RELOCATE — sacar un cliente de su ruta e insertarlo en otra posición:
#       en la misma ruta, en otra ruta (del mismo u otro depósito) o en una
#       ruta nueva.
#    2. SWAP — intercambiar las posiciones de dos clientes, en la misma ruta
#       o en rutas distintas (del mismo u otro depósito).
#    3. 2-OPT — invertir un tramo dentro de una ruta (solo distancias simétricas).
#    4. 2-OPT* — intercambiar las colas de dos rutas; incluye fusionar dos
#       rutas en una y que dos rutas intercambien sus depósitos.
#    5. OPERACIONES DE DEPÓSITO — cerrar un depósito, abrir uno o cambiar uno
#       abierto por uno cerrado, moviendo rutas completas.
#
#  Manejo de restricciones: los deltas devuelven el cambio en los excesos
#  sobre Q, W_i y V_i. Así cada metaheurística decide qué hacer con ellos:
#  rechazarlos (VNS), penalizarlos (búsqueda tabú, genético) o evitarlos.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from clrp_estado import SIN_RUTA, Estado, njit, recalcular_ruta

# Un movimiento "mejora" solo si baja el valor en más de esta cantidad; evita
# ciclos por errores de redondeo de punto flotante (las distancias son
# múltiplos de 0.1, así que una mejora real nunca es menor que 1e-6).
EPS_MEJORA = 1e-6


class Delta(NamedTuple):
    """Cambio que produciría un movimiento."""
    costo: float      # cambio en el objetivo del reto
    exceso_Q: int     # cambio en el exceso total sobre la capacidad del vehículo
    exceso_W: int     # cambio en el exceso total sobre la capacidad de los depósitos
    exceso_V: int     # cambio en el exceso total sobre el límite de vehículos


class MovSwap(NamedTuple):
    """Movimiento swap encontrado por el recorrido del vecindario."""
    valor: float      # costo + penalización (lo que se minimiza)
    c: int            # primer cliente
    d: int            # segundo cliente
    delta: Delta


class Mov2Opt(NamedTuple):
    """Movimiento 2-opt: invertir las posiciones i..k de la ruta r."""
    valor: float
    r: int
    i: int
    k: int
    delta: Delta


class Mov2OptEstrella(NamedTuple):
    """Movimiento 2-opt*: cortar r1 tras la posición i y r2 tras la posición k
    e intercambiar las colas."""
    valor: float
    r1: int
    i: int
    r2: int
    k: int
    delta: Delta


class MovDeposito(NamedTuple):
    """Operación de depósito: tipo (CERRAR, ABRIR, INTERCAMBIAR), i (depósito
    que se cierra o se cambia) y j (depósito que se abre)."""
    valor: float
    tipo: int
    i: int
    j: int
    delta: Delta


class MovRelocate(NamedTuple):
    """Movimiento relocate encontrado por el recorrido del vecindario."""
    valor: float      # costo + penalización (lo que se minimiza)
    c: int            # cliente que se mueve
    r2: int           # ranura de la ruta destino; -1 = ruta nueva
    j: int            # posición de inserción en r2 (antes del nodo que hoy ocupa j)
    d2: int           # depósito de la ruta nueva (solo si r2 = -1)
    delta: Delta


@njit(cache=True)
def _exceso(x, limite):
    """Parte de x que sobrepasa el límite (0 si no lo sobrepasa)."""
    return x - limite if x > limite else 0


@njit(cache=True)
def _valor(dc, dq, dw, dv, lambdas, estricto):
    """Valor a minimizar de un movimiento.

    estricto=True: se descarta (valor infinito) cualquier movimiento que
    aumente algún exceso; si el estado es factible, equivale a rechazar todo
    movimiento infactible (estrategia de rechazo).
    estricto=False: costo + lambda_Q*dQ + lambda_W*dW + lambda_V*dV
    (estrategia de penalización).
    """
    if estricto:
        if dq > 0 or dw > 0 or dv > 0:
            return np.inf
        return dc
    return dc + lambdas[0] * dq + lambdas[1] * dw + lambdas[2] * dv


@njit(cache=True)
def _ranura_libre(E):
    """Primera ranura sin ruta. Siempre existe porque hay n ranuras."""
    largo, dep_ruta = E[1], E[2]
    for k in range(largo.shape[0]):
        if largo[k] == 0 and dep_ruta[k] == SIN_RUTA:
            return k
    return -1


# =============================================================================
# 1. RELOCATE
# =============================================================================
#  Notación: el cliente c está en la ruta r1, posición i, entre p y s.
#  Se inserta en la ruta r2 en la posición j, es decir, entre a = rutas[r2, j-1]
#  y b = rutas[r2, j]. Con r2 = -1 se crea una ruta nueva [d2, c, d2].
#
#  Delta del costo:
#    quitar c:    D[p,s] - D[p,c] - D[c,s]
#    insertar c:  D[a,c] + D[c,b] - D[a,b]        (ruta nueva: D[d2,c] + D[c,d2] + g)
#    - g          si la ruta de origen queda vacía
#    - f[d1]      si además era la última ruta de su depósito (y d2 != d1)
#    + f[d2]      si el depósito destino estaba cerrado (solo con ruta nueva)
#  En la misma ruta, si j = i o j = i+1 el cliente queda donde estaba (delta 0);
#  en otro caso las aristas que se quitan y se agregan son todas distintas y
#  la fórmula anterior es exacta.
# =============================================================================

@njit(cache=True)
def delta_relocate(c, r2, j, d2, E, I):
    """Delta (costo, exceso_Q, exceso_W, exceso_V) de reubicar c sin aplicar."""
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    ruta_de, pos_de, carga_dep, nrutas_dep = E[6], E[7], E[8], E[9]
    D, q, f, W, V, Q, g = I[0], I[1], I[2], I[3], I[4], I[5], I[6]

    r1 = ruta_de[c]
    i = pos_de[c]
    d1 = dep_ruta[r1]
    qc = q[c]
    p = rutas[r1, i - 1]
    s = rutas[r1, i + 1]

    # Caso A: dentro de la misma ruta (no cambian cargas ni número de rutas).
    if r2 == r1:
        if j == i or j == i + 1:
            return 0.0, 0, 0, 0
        a = rutas[r1, j - 1]
        b = rutas[r1, j]
        return (D[p, s] - D[p, c] - D[c, s]) + (D[a, c] + D[c, b] - D[a, b]), 0, 0, 0

    # Caso B: hacia otra ruta existente o hacia una ruta nueva.
    nueva = r2 < 0
    vacia = largo[r1] == 1                       # la ruta de origen se queda sin clientes
    if not nueva:
        d2 = dep_ruta[r2]

    delta = D[p, s] - D[p, c] - D[c, s]          # quitar c
    if nueva:
        delta += D[d2, c] + D[c, d2] + g         # ruta nueva [d2, c, d2]
    else:
        a = rutas[r2, j - 1]
        b = rutas[r2, j]
        delta += D[a, c] + D[c, b] - D[a, b]     # insertar entre a y b
    if vacia:
        delta -= g                               # desaparece una ruta
        if d1 != d2 and nrutas_dep[d1] == 1:
            delta -= f[d1]                       # y con ella se cierra su depósito
    if nrutas_dep[d2] == 0:
        delta += f[d2]                           # se abre el depósito destino

    # Cambio en los excesos.
    carga2 = 0 if nueva else carga_ruta[r2]
    d_q = (_exceso(carga_ruta[r1] - qc, Q) - _exceso(carga_ruta[r1], Q)
           + _exceso(carga2 + qc, Q) - _exceso(carga2, Q))
    d_w = 0
    if d1 != d2:
        d_w = (_exceso(carga_dep[d1] - qc, W[d1]) - _exceso(carga_dep[d1], W[d1])
               + _exceso(carga_dep[d2] + qc, W[d2]) - _exceso(carga_dep[d2], W[d2]))
    pierde = -1 if vacia else 0                  # rutas que pierde d1
    gana = 1 if nueva else 0                     # rutas que gana d2
    if d1 == d2:
        n = nrutas_dep[d1]
        d_v = _exceso(n + pierde + gana, V[d1]) - _exceso(n, V[d1])
    else:
        d_v = (_exceso(nrutas_dep[d1] + pierde, V[d1]) - _exceso(nrutas_dep[d1], V[d1])
               + _exceso(nrutas_dep[d2] + gana, V[d2]) - _exceso(nrutas_dep[d2], V[d2]))
    return delta, d_q, d_w, d_v


@njit(cache=True)
def aplicar_relocate(c, r2, j, d2, E, I):
    """Aplica el relocate y actualiza solo las rutas y depósitos afectados."""
    rutas, largo, dep_ruta, carga_ruta, dist_ruta = E[0], E[1], E[2], E[3], E[4]
    ruta_de, pos_de, carga_dep, nrutas_dep = E[6], E[7], E[8], E[9]
    q = I[1]

    r1 = ruta_de[c]
    i = pos_de[c]
    L1 = largo[r1]
    d1 = dep_ruta[r1]
    qc = q[c]

    # Caso A: misma ruta -> se desplazan los clientes entre i y j.
    if r2 == r1:
        if j == i or j == i + 1:
            return
        if j < i:                                # c se adelanta a la posición j
            for t in range(i, j, -1):
                rutas[r1, t] = rutas[r1, t - 1]
            rutas[r1, j] = c
        else:                                    # c se atrasa: queda antes del nodo de j
            for t in range(i, j - 1):
                rutas[r1, t] = rutas[r1, t + 1]
            rutas[r1, j - 1] = c
        recalcular_ruta(r1, E, I)
        return

    # Caso especial: c estaba solo y pasa a una ruta nueva -> se reutiliza la
    # ranura y solo cambia el depósito.
    if L1 == 1 and r2 < 0:
        rutas[r1, 0] = d2
        rutas[r1, 2] = d2
        dep_ruta[r1] = d2
        carga_dep[d1] -= qc
        nrutas_dep[d1] -= 1
        carga_dep[d2] += qc
        nrutas_dep[d2] += 1
        recalcular_ruta(r1, E, I)
        return

    # Paso 1: quitar c de r1 (desplazar a la izquierda, incluido el depósito final).
    for t in range(i, L1 + 1):
        rutas[r1, t] = rutas[r1, t + 1]
    rutas[r1, L1 + 1] = SIN_RUTA
    largo[r1] = L1 - 1
    carga_dep[d1] -= qc
    if L1 == 1:                                  # la ruta quedó vacía: liberar la ranura
        rutas[r1, 0] = SIN_RUTA
        rutas[r1, 1] = SIN_RUTA
        dep_ruta[r1] = SIN_RUTA
        carga_ruta[r1] = 0
        dist_ruta[r1] = 0.0
        nrutas_dep[d1] -= 1
    else:
        recalcular_ruta(r1, E, I)

    # Paso 2: insertar c.
    if r2 >= 0:                                  # en una ruta existente, posición j
        L2 = largo[r2]
        for t in range(L2 + 1, j - 1, -1):       # desplazar a la derecha desde el depósito final
            rutas[r2, t + 1] = rutas[r2, t]
        rutas[r2, j] = c
        largo[r2] = L2 + 1
        d2 = dep_ruta[r2]
    else:                                        # en una ruta nueva [d2, c, d2]
        r2 = _ranura_libre(E)
        rutas[r2, 0] = d2
        rutas[r2, 1] = c
        rutas[r2, 2] = d2
        largo[r2] = 1
        dep_ruta[r2] = d2
        nrutas_dep[d2] += 1
    carga_dep[d2] += qc
    recalcular_ruta(r2, E, I)


@njit(cache=True)
def mejor_relocate(E, I, vecinos, orden, lambdas, estricto, primera_mejora, ancho):
    """Recorre el vecindario granular de relocate.

    Para cada cliente c (en el orden dado) se evalúa:
      - insertarlo justo antes y justo después de cada uno de sus vecinos;
      - moverlo a una ruta nueva en su propio depósito.
    Devuelve (valor, c, r2, j, d2, d_costo, d_Q, d_W, d_V) del mejor
    movimiento con valor < -EPS_MEJORA, o c = -1 si ninguno mejora. Con
    primera_mejora=True devuelve el primero que mejora.

    Rendimiento (T1, etapa 5): las fórmulas de delta_relocate están escritas
    aquí en línea, con el mismo orden de operaciones, porque llamar a una
    función compilada con los arreglos del estado cuesta 120-160 ns por
    movimiento (Numba ajusta el conteo de referencias de cada arreglo) y en
    línea cuesta unos 10 ns. Los resultados son idénticos (pruebas_tabu.py,
    parte A).
    """
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    ruta_de, pos_de, carga_dep, nrutas_dep = E[6], E[7], E[8], E[9]
    D, q, f, W, V, Q, g = I[0], I[1], I[2], I[3], I[4], I[5], I[6]
    mejor_val = -EPS_MEJORA
    m_c, m_r2, m_j, m_d2 = -1, -1, -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    K = vecinos.shape[1]
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        i = pos_de[c]
        d1 = dep_ruta[r1]
        qc = q[c]
        p = rutas[r1, i - 1]
        s = rutas[r1, i + 1]
        vacia = largo[r1] == 1                   # la ruta de origen quedaría sin clientes
        quitar = D[p, s] - D[p, c] - D[c, s]
        cr1 = carga_ruta[r1]
        for t in range(-1, 2 * K):
            if t == -1:                          # ruta nueva en el depósito de c
                if vacia:
                    continue                     # ya está sola: no cambiaría nada
                r2, j, d2 = -1, 0, d1
            else:
                v = vecinos[c, t // 2]
                r2 = ruta_de[v]
                j = pos_de[v] + (t % 2)          # t par: antes de v; t impar: después de v
                d2 = -1
                if r2 != r1 and largo[r2] + 1 > ancho - 2:
                    continue                     # la ruta destino no cabe en la fila
            # --- delta (fórmulas de delta_relocate) ---
            if r2 == r1:                         # misma ruta: no cambian cargas ni rutas
                if j == i or j == i + 1:
                    continue                     # el cliente queda donde estaba
                a = rutas[r1, j - 1]
                b = rutas[r1, j]
                dc = (D[p, s] - D[p, c] - D[c, s]) + (D[a, c] + D[c, b] - D[a, b])
                dq, dw, dv = 0, 0, 0
            else:
                nueva = r2 < 0
                dd = d2 if nueva else dep_ruta[r2]   # depósito destino
                dc = quitar
                if nueva:
                    dc += D[dd, c] + D[c, dd] + g
                else:
                    a = rutas[r2, j - 1]
                    b = rutas[r2, j]
                    dc += D[a, c] + D[c, b] - D[a, b]
                if vacia:
                    dc -= g
                    if d1 != dd and nrutas_dep[d1] == 1:
                        dc -= f[d1]
                if nrutas_dep[dd] == 0:
                    dc += f[dd]
                carga2 = 0 if nueva else carga_ruta[r2]
                dq = (_exceso(cr1 - qc, Q) - _exceso(cr1, Q)
                      + _exceso(carga2 + qc, Q) - _exceso(carga2, Q))
                dw = 0
                if d1 != dd:
                    dw = (_exceso(carga_dep[d1] - qc, W[d1]) - _exceso(carga_dep[d1], W[d1])
                          + _exceso(carga_dep[dd] + qc, W[dd]) - _exceso(carga_dep[dd], W[dd]))
                pierde = -1 if vacia else 0
                gana = 1 if nueva else 0
                if d1 == dd:
                    nn = nrutas_dep[d1]
                    dv = _exceso(nn + pierde + gana, V[d1]) - _exceso(nn, V[d1])
                else:
                    dv = (_exceso(nrutas_dep[d1] + pierde, V[d1]) - _exceso(nrutas_dep[d1], V[d1])
                          + _exceso(nrutas_dep[dd] + gana, V[dd]) - _exceso(nrutas_dep[dd], V[dd]))
            # --- valor (regla de _valor) ---
            if estricto:
                if dq > 0 or dw > 0 or dv > 0:
                    continue
                val = dc
            else:
                val = dc + lambdas[0] * dq + lambdas[1] * dw + lambdas[2] * dv
            if val < mejor_val:
                mejor_val = val
                m_c, m_r2, m_j, m_d2 = c, r2, j, d2
                m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
                if primera_mejora:
                    return mejor_val, m_c, m_r2, m_j, m_d2, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_c, m_r2, m_j, m_d2, m_dc, m_dq, m_dw, m_dv


# ---- envoltorios en Python (validan argumentos) ------------------------------

def _validar_relocate(est: Estado, c: int, r2: int, j: int, d2: int) -> None:
    inst = est.inst
    if not inst.m <= c < inst.N:
        raise ValueError(f"{c} no es un cliente")
    if r2 >= 0:
        L2 = int(est.largo[r2])
        if L2 == 0:
            raise ValueError(f"la ranura {r2} no tiene ruta")
        if not 1 <= j <= L2 + 1:
            raise ValueError(f"posición {j} fuera de 1..{L2 + 1}")
        if r2 != est.ruta_de[c] and L2 + 1 > est.ancho - 2:
            raise ValueError("la ruta destino no cabe en el ancho de la matriz")
    elif not 0 <= d2 < inst.m:
        raise ValueError(f"depósito {d2} inválido para la ruta nueva")


def relocate_delta(est: Estado, c: int, r2: int, j: int, d2: int = -1) -> Delta:
    """Delta de reubicar el cliente c en la ruta r2, posición j (r2=-1: ruta nueva en d2)."""
    _validar_relocate(est, c, r2, j, d2)
    return Delta(*delta_relocate(c, r2, j, d2, est.E, est.I))


def relocate_aplicar(est: Estado, c: int, r2: int, j: int, d2: int = -1) -> None:
    """Aplica el relocate sobre el estado."""
    _validar_relocate(est, c, r2, j, d2)
    aplicar_relocate(c, r2, j, d2, est.E, est.I)


def relocate_mejor(est: Estado, vecinos: np.ndarray, orden: np.ndarray | None = None,
                   lambdas=(0.0, 0.0, 0.0), estricto: bool = True,
                   primera_mejora: bool = False) -> MovRelocate | None:
    """Mejor relocate del vecindario granular, o None si ninguno mejora."""
    if orden is None:
        orden = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    r = mejor_relocate(est.E, est.I, vecinos, orden, np.asarray(lambdas, dtype=np.float64),
                       estricto, primera_mejora, est.ancho)
    if r[1] < 0:
        return None
    return MovRelocate(float(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]),
                       Delta(float(r[5]), int(r[6]), int(r[7]), int(r[8])))


# =============================================================================
# 2. SWAP
# =============================================================================
#  Notación: c está en la ruta r1, posición i, entre p1 y s1; d está en la
#  ruta r2, posición k, entre p2 y s2. Cada uno pasa a ocupar el lugar del otro.
#
#  Delta del costo (caso general):
#    (D[p1,d] + D[d,s1] - D[p1,c] - D[c,s1]) + (D[p2,c] + D[c,s2] - D[p2,d] - D[d,s2])
#  La fórmula es exacta en rutas distintas y en la misma ruta cuando c y d no
#  son contiguos (también con un solo nodo entre ellos: las aristas compartidas
#  se cancelan). Si son contiguos (… p1, c, d, s2 …  ->  … p1, d, c, s2 …):
#    D[p1,d] + D[d,c] + D[c,s2] - D[p1,c] - D[c,d] - D[d,s2]
#  El swap nunca vacía ni crea rutas, así que no cambian g, f_i ni el exceso
#  sobre V; solo pueden cambiar las cargas de las rutas y de los depósitos.
# =============================================================================

@njit(cache=True)
def delta_swap(c, d, E, I):
    """Delta (costo, exceso_Q, exceso_W, exceso_V) de intercambiar c y d sin aplicar."""
    rutas, dep_ruta, carga_ruta = E[0], E[2], E[3]
    ruta_de, pos_de, carga_dep = E[6], E[7], E[8]
    D, q, W, Q = I[0], I[1], I[3], I[5]

    r1 = ruta_de[c]
    i = pos_de[c]
    r2 = ruta_de[d]
    k = pos_de[d]

    # Caso A: misma ruta (no cambian las cargas).
    if r1 == r2:
        if i > k:                                # ordenar para que c vaya antes que d
            c, d = d, c
            i, k = k, i
        p1 = rutas[r1, i - 1]
        s2 = rutas[r1, k + 1]
        if k == i + 1:                           # contiguos
            dc = D[p1, d] + D[d, c] + D[c, s2] - D[p1, c] - D[c, d] - D[d, s2]
        else:
            s1 = rutas[r1, i + 1]
            p2 = rutas[r1, k - 1]
            dc = (D[p1, d] + D[d, s1] - D[p1, c] - D[c, s1]) + \
                 (D[p2, c] + D[c, s2] - D[p2, d] - D[d, s2])
        return dc, 0, 0, 0

    # Caso B: rutas distintas.
    p1 = rutas[r1, i - 1]
    s1 = rutas[r1, i + 1]
    p2 = rutas[r2, k - 1]
    s2 = rutas[r2, k + 1]
    dc = (D[p1, d] + D[d, s1] - D[p1, c] - D[c, s1]) + \
         (D[p2, c] + D[c, s2] - D[p2, d] - D[d, s2])
    qc = q[c]
    qd = q[d]
    d_q = (_exceso(carga_ruta[r1] - qc + qd, Q) - _exceso(carga_ruta[r1], Q)
           + _exceso(carga_ruta[r2] - qd + qc, Q) - _exceso(carga_ruta[r2], Q))
    d_w = 0
    d1 = dep_ruta[r1]
    d2 = dep_ruta[r2]
    if d1 != d2:                                 # los clientes cambian de depósito
        d_w = (_exceso(carga_dep[d1] - qc + qd, W[d1]) - _exceso(carga_dep[d1], W[d1])
               + _exceso(carga_dep[d2] - qd + qc, W[d2]) - _exceso(carga_dep[d2], W[d2]))
    return dc, d_q, d_w, 0


@njit(cache=True)
def aplicar_swap(c, d, E, I):
    """Intercambia c y d y actualiza las rutas y depósitos afectados."""
    rutas, dep_ruta = E[0], E[2]
    ruta_de, pos_de, carga_dep = E[6], E[7], E[8]
    q = I[1]
    r1 = ruta_de[c]
    i = pos_de[c]
    r2 = ruta_de[d]
    k = pos_de[d]
    rutas[r1, i] = d
    rutas[r2, k] = c
    recalcular_ruta(r1, E, I)                    # actualiza también ruta_de y pos_de
    if r2 != r1:
        recalcular_ruta(r2, E, I)
        d1 = dep_ruta[r1]
        d2 = dep_ruta[r2]
        if d1 != d2:
            carga_dep[d1] += q[d] - q[c]
            carga_dep[d2] += q[c] - q[d]


@njit(cache=True)
def mejor_swap(E, I, vecinos, orden, lambdas, estricto, primera_mejora):
    """Recorre el vecindario granular de swap.

    Para cada cliente c y cada vecino v se evalúan tres intercambios, para que
    c termine en la zona de v: con v (c ocupa el lugar de v), con el anterior
    de v (c queda justo antes de v) y con el siguiente de v (c queda justo
    después). Se omiten los depósitos y el propio c.
    Devuelve (valor, c, d, d_costo, d_Q, d_W, d_V) con c = -1 si ninguno mejora.
    Las fórmulas de delta_swap están en línea (T1, ver mejor_relocate).
    """
    rutas, dep_ruta, carga_ruta = E[0], E[2], E[3]
    ruta_de, pos_de, carga_dep = E[6], E[7], E[8]
    D, q, W, Q = I[0], I[1], I[3], I[5]
    m = I[2].shape[0]                            # los nodos < m son depósitos
    mejor_val = -EPS_MEJORA
    m_c, m_d = -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        i = pos_de[c]
        p1 = rutas[r1, i - 1]
        s1 = rutas[r1, i + 1]
        qc = q[c]
        d1 = dep_ruta[r1]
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
                k = pos_de[d]                    # d está en la ruta rv
                if rv == r1:                     # misma ruta (caso A de delta_swap)
                    x, y, ix, ky = c, d, i, k
                    if ix > ky:                  # x va antes que y
                        x, y = y, x
                        ix, ky = ky, ix
                    a1 = rutas[r1, ix - 1]
                    b2 = rutas[r1, ky + 1]
                    if ky == ix + 1:             # contiguos
                        dc = D[a1, y] + D[y, x] + D[x, b2] - D[a1, x] - D[x, y] - D[y, b2]
                    else:
                        b1 = rutas[r1, ix + 1]
                        a2 = rutas[r1, ky - 1]
                        dc = (D[a1, y] + D[y, b1] - D[a1, x] - D[x, b1]) + \
                             (D[a2, x] + D[x, b2] - D[a2, y] - D[y, b2])
                    dq, dw = 0, 0
                else:                            # rutas distintas (caso B)
                    p2 = rutas[rv, k - 1]
                    s2 = rutas[rv, k + 1]
                    dc = (D[p1, d] + D[d, s1] - D[p1, c] - D[c, s1]) + \
                         (D[p2, c] + D[c, s2] - D[p2, d] - D[d, s2])
                    qd = q[d]
                    dq = (_exceso(carga_ruta[r1] - qc + qd, Q) - _exceso(carga_ruta[r1], Q)
                          + _exceso(carga_ruta[rv] - qd + qc, Q) - _exceso(carga_ruta[rv], Q))
                    dw = 0
                    d2 = dep_ruta[rv]
                    if d1 != d2:                 # los clientes cambian de depósito
                        dw = (_exceso(carga_dep[d1] - qc + qd, W[d1]) - _exceso(carga_dep[d1], W[d1])
                              + _exceso(carga_dep[d2] - qd + qc, W[d2]) - _exceso(carga_dep[d2], W[d2]))
                if estricto:
                    if dq > 0 or dw > 0:
                        continue
                    val = dc
                else:
                    val = dc + lambdas[0] * dq + lambdas[1] * dw + lambdas[2] * 0
                if val < mejor_val:
                    mejor_val = val
                    m_c, m_d = c, d
                    m_dc, m_dq, m_dw, m_dv = dc, dq, dw, 0
                    if primera_mejora:
                        return mejor_val, m_c, m_d, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_c, m_d, m_dc, m_dq, m_dw, m_dv


# ---- envoltorios en Python (validan argumentos) ------------------------------

def _validar_swap(est: Estado, c: int, d: int) -> None:
    inst = est.inst
    if not (inst.m <= c < inst.N and inst.m <= d < inst.N):
        raise ValueError(f"{c} y {d} deben ser clientes")
    if c == d:
        raise ValueError("un swap necesita dos clientes distintos")


def swap_delta(est: Estado, c: int, d: int) -> Delta:
    """Delta de intercambiar los clientes c y d."""
    _validar_swap(est, c, d)
    return Delta(*delta_swap(c, d, est.E, est.I))


def swap_aplicar(est: Estado, c: int, d: int) -> None:
    """Aplica el swap sobre el estado."""
    _validar_swap(est, c, d)
    aplicar_swap(c, d, est.E, est.I)


def swap_mejor(est: Estado, vecinos: np.ndarray, orden: np.ndarray | None = None,
               lambdas=(0.0, 0.0, 0.0), estricto: bool = True,
               primera_mejora: bool = False) -> MovSwap | None:
    """Mejor swap del vecindario granular, o None si ninguno mejora."""
    if orden is None:
        orden = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    r = mejor_swap(est.E, est.I, vecinos, orden, np.asarray(lambdas, dtype=np.float64),
                   estricto, primera_mejora)
    if r[1] < 0:
        return None
    return MovSwap(float(r[0]), int(r[1]), int(r[2]),
                   Delta(float(r[3]), int(r[4]), int(r[5]), int(r[6])))


# =============================================================================
# 3. 2-OPT (dentro de una ruta)
# =============================================================================
#  Invierte el tramo de las posiciones i..k (1 <= i < k <= L) de la ruta r:
#    … a, x_i, …, x_k, b …   ->   … a, x_k, …, x_i, b …
#  Con distancias simétricas solo cambian dos aristas:
#    delta = D[a,x_k] + D[x_i,b] - D[a,x_i] - D[x_k,b]
#  Con distancias asimétricas también cambiaría el costo de todas las aristas
#  internas del tramo; por eso los envoltorios exigen una matriz simétrica
#  (las 10 instancias de práctica son COORDS, es decir, simétricas).
#  No cambia cargas ni número de rutas: los excesos no cambian.
# =============================================================================

@njit(cache=True)
def delta_2opt(r, i, k, E, I):
    """Delta (costo, 0, 0, 0) de invertir las posiciones i..k de la ruta r."""
    rutas = E[0]
    D = I[0]
    a = rutas[r, i - 1]
    xi = rutas[r, i]
    xk = rutas[r, k]
    b = rutas[r, k + 1]
    return D[a, xk] + D[xi, b] - D[a, xi] - D[xk, b], 0, 0, 0


@njit(cache=True)
def aplicar_2opt(r, i, k, E, I):
    """Invierte el tramo i..k en su lugar y recalcula la ruta."""
    rutas = E[0]
    lo, hi = i, k
    while lo < hi:
        aux = rutas[r, lo]
        rutas[r, lo] = rutas[r, hi]
        rutas[r, hi] = aux
        lo += 1
        hi -= 1
    recalcular_ruta(r, E, I)


@njit(cache=True)
def mejor_2opt(E, I, vecinos, orden, lambdas, estricto, primera_mejora):
    """Recorre el vecindario granular de 2-opt.

    Para cada cliente c y cada vecino v en su misma ruta se evalúan las dos
    inversiones que dejan a c y v contiguos. Si c está en la posición a y v en
    la b (a < b): invertir a+1..b crea la arista (x_a, x_b) dejando el tramo
    después de x_a; invertir a..b-1 crea la misma arista dejando el tramo antes.
    Devuelve (valor, r, i, k, d_costo, 0, 0, 0) con r = -1 si ninguno mejora.
    """
    rutas, ruta_de, pos_de = E[0], E[6], E[7]
    D = I[0]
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
                x0 = rutas[r, i - 1]             # fórmula de delta_2opt en línea (T1)
                xi = rutas[r, i]
                xk = rutas[r, k]
                x1 = rutas[r, k + 1]
                dc = D[x0, xk] + D[xi, x1] - D[x0, xi] - D[xk, x1]
                if estricto:
                    val = dc
                else:
                    val = dc + lambdas[0] * 0 + lambdas[1] * 0 + lambdas[2] * 0
                if val < mejor_val:
                    mejor_val = val
                    m_r, m_i, m_k = r, i, k
                    m_dc = dc
                    if primera_mejora:
                        return mejor_val, m_r, m_i, m_k, m_dc, 0, 0, 0
    return mejor_val, m_r, m_i, m_k, m_dc, 0, 0, 0


def _exigir_simetria(inst) -> None:
    """2-opt solo es exacto con distancias simétricas; se comprueba una vez."""
    simetrica = inst.__dict__.get("_simetrica")
    if simetrica is None:
        simetrica = bool(np.array_equal(inst.D, inst.D.T))
        inst.__dict__["_simetrica"] = simetrica
    if not simetrica:
        raise ValueError("2-opt está implementado solo para distancias simétricas (COORDS); "
                         "esta instancia tiene una matriz asimétrica")


def _validar_2opt(est: Estado, r: int, i: int, k: int) -> None:
    _exigir_simetria(est.inst)
    L = int(est.largo[r])
    if L == 0 or not 1 <= i < k <= L:
        raise ValueError(f"tramo {i}..{k} inválido para una ruta de {L} clientes")


def dos_opt_delta(est: Estado, r: int, i: int, k: int) -> Delta:
    """Delta de invertir las posiciones i..k de la ruta r."""
    _validar_2opt(est, r, i, k)
    return Delta(*delta_2opt(r, i, k, est.E, est.I))


def dos_opt_aplicar(est: Estado, r: int, i: int, k: int) -> None:
    _validar_2opt(est, r, i, k)
    aplicar_2opt(r, i, k, est.E, est.I)


def dos_opt_mejor(est: Estado, vecinos: np.ndarray, orden: np.ndarray | None = None,
                  lambdas=(0.0, 0.0, 0.0), estricto: bool = True,
                  primera_mejora: bool = False) -> Mov2Opt | None:
    """Mejor 2-opt del vecindario granular, o None si ninguno mejora."""
    _exigir_simetria(est.inst)
    if orden is None:
        orden = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    r = mejor_2opt(est.E, est.I, vecinos, orden, np.asarray(lambdas, dtype=np.float64),
                   estricto, primera_mejora)
    if r[1] < 0:
        return None
    return Mov2Opt(float(r[0]), int(r[1]), int(r[2]), int(r[3]),
                   Delta(float(r[4]), int(r[5]), int(r[6]), int(r[7])))


# =============================================================================
# 4. 2-OPT* (entre dos rutas)
# =============================================================================
#  Se corta r1 (depósito d1) tras la posición i y r2 (depósito d2) tras la k:
#    r1 = d1, A, B, d1      A = x_1..x_i,  B = x_{i+1}..x_{L1}
#    r2 = d2, C, E, d2      C = y_1..y_k,  E = y_{k+1}..y_{L2}
#  y se intercambian las colas:  r1' = d1, A, E, d1    r2' = d2, C, B, d2.
#  Las colas conservan su sentido, así que sus aristas internas no cambian
#  (el delta es exacto también con distancias asimétricas). Solo cambia cómo
#  se engancha cada cola a su nuevo prefijo y a qué depósito regresa:
#    enganche(a, T, d) = D[a, primero(T)] + D[ultimo(T), d]   si T no es vacía
#                      = D[a, d]                              si T es vacía
#    delta = enganche(x_i, E, d1) + enganche(y_k, B, d2)
#          - enganche(x_i, B, d1) - enganche(y_k, E, d2)
#  con x_0 = d1 e y_0 = d2. Casos especiales que salen de la misma fórmula:
#    - i = 0 y k = L2 (o k = 0 e i = L1): una ruta queda vacía y la otra es la
#      concatenación de ambas (fusión de rutas): -g, y -f si se cierra un depósito.
#    - i = 0 y k = 0 con d1 != d2: las dos rutas intercambian depósitos.
# =============================================================================

@njit(cache=True)
def _enganche(D, a, primero, ultimo, vacia, d):
    """Costo de unir el nodo a con una cola y volver al depósito d."""
    if vacia:
        return D[a, d]
    return D[a, primero] + D[ultimo, d]


@njit(cache=True)
def delta_2opt_estrella(r1, i, r2, k, E, I):
    """Delta (costo, exceso_Q, exceso_W, exceso_V) de intercambiar colas."""
    rutas, largo, dep_ruta, carga_ruta, carga_pref = E[0], E[1], E[2], E[3], E[5]
    carga_dep, nrutas_dep = E[8], E[9]
    D, f, W, V, Q, g = I[0], I[2], I[3], I[4], I[5], I[6]

    L1 = largo[r1]
    L2 = largo[r2]
    d1 = dep_ruta[r1]
    d2 = dep_ruta[r2]
    a = rutas[r1, i]                             # x_i (d1 si i = 0)
    u = rutas[r2, k]                             # y_k (d2 si k = 0)
    vacia_b = i == L1
    vacia_e = k == L2
    b_ini, b_fin = rutas[r1, i + 1], rutas[r1, L1]
    e_ini, e_fin = rutas[r2, k + 1], rutas[r2, L2]

    dc = (_enganche(D, a, e_ini, e_fin, vacia_e, d1) + _enganche(D, u, b_ini, b_fin, vacia_b, d2)
          - _enganche(D, a, b_ini, b_fin, vacia_b, d1) - _enganche(D, u, e_ini, e_fin, vacia_e, d2))

    # Rutas que quedan vacías (fusión) y depósitos que se cierran.
    vacia1 = i + (L2 - k) == 0
    vacia2 = k + (L1 - i) == 0
    if vacia1:
        dc -= g
        if d1 != d2 and nrutas_dep[d1] == 1:
            dc -= f[d1]
    if vacia2:
        dc -= g
        if d1 != d2 and nrutas_dep[d2] == 1:
            dc -= f[d2]

    # Cargas: cola de r1 = carga total - carga acumulada hasta i.
    cola_b = carga_ruta[r1] - carga_pref[r1, i]
    cola_e = carga_ruta[r2] - carga_pref[r2, k]
    nueva1 = carga_pref[r1, i] + cola_e
    nueva2 = carga_pref[r2, k] + cola_b
    d_q = (_exceso(nueva1, Q) + _exceso(nueva2, Q)
           - _exceso(carga_ruta[r1], Q) - _exceso(carga_ruta[r2], Q))
    d_w = 0
    pierde1 = -1 if vacia1 else 0
    pierde2 = -1 if vacia2 else 0
    if d1 != d2:
        d_w = (_exceso(carga_dep[d1] + cola_e - cola_b, W[d1]) - _exceso(carga_dep[d1], W[d1])
               + _exceso(carga_dep[d2] + cola_b - cola_e, W[d2]) - _exceso(carga_dep[d2], W[d2]))
        d_v = (_exceso(nrutas_dep[d1] + pierde1, V[d1]) - _exceso(nrutas_dep[d1], V[d1])
               + _exceso(nrutas_dep[d2] + pierde2, V[d2]) - _exceso(nrutas_dep[d2], V[d2]))
    else:
        n = nrutas_dep[d1]
        d_v = _exceso(n + pierde1 + pierde2, V[d1]) - _exceso(n, V[d1])
    return dc, d_q, d_w, d_v


@njit(cache=True)
def _escribir_fila(r, d, nodos, largo_viejo, E):
    """Escribe la ruta r = [d, nodos..., d] y limpia lo que sobraba de la fila."""
    rutas, largo = E[0], E[1]
    L = nodos.shape[0]
    rutas[r, 0] = d
    for t in range(L):
        rutas[r, t + 1] = nodos[t]
    rutas[r, L + 1] = d
    for t in range(L + 2, largo_viejo + 2):
        rutas[r, t] = SIN_RUTA
    largo[r] = L


@njit(cache=True)
def aplicar_2opt_estrella(r1, i, r2, k, E, I):
    """Intercambia las colas de r1 y r2 y actualiza rutas y depósitos."""
    rutas, largo, dep_ruta, carga_ruta, dist_ruta, carga_pref = E[0], E[1], E[2], E[3], E[4], E[5]
    carga_dep, nrutas_dep = E[8], E[9]
    L1 = largo[r1]
    L2 = largo[r2]
    d1 = dep_ruta[r1]
    d2 = dep_ruta[r2]
    cola_b = carga_ruta[r1] - carga_pref[r1, i]
    cola_e = carga_ruta[r2] - carga_pref[r2, k]

    # Paso 1: armar las nuevas secuencias (A + E y C + B) en arreglos auxiliares.
    nueva1 = np.empty(i + L2 - k, dtype=np.int64)
    nueva2 = np.empty(k + L1 - i, dtype=np.int64)
    nueva1[:i] = rutas[r1, 1:i + 1]
    nueva1[i:] = rutas[r2, k + 1:L2 + 1]
    nueva2[:k] = rutas[r2, 1:k + 1]
    nueva2[k:] = rutas[r1, i + 1:L1 + 1]

    # Paso 2: escribirlas en sus filas.
    _escribir_fila(r1, d1, nueva1, L1, E)
    _escribir_fila(r2, d2, nueva2, L2, E)
    if d1 != d2:
        carga_dep[d1] += cola_e - cola_b
        carga_dep[d2] += cola_b - cola_e

    # Paso 3: recalcular las rutas no vacías y liberar la que quedó vacía.
    for r, d in ((r1, d1), (r2, d2)):
        if largo[r] > 0:
            recalcular_ruta(r, E, I)
        else:
            rutas[r, 0] = SIN_RUTA
            rutas[r, 1] = SIN_RUTA
            dep_ruta[r] = SIN_RUTA
            carga_ruta[r] = 0
            dist_ruta[r] = 0.0
            nrutas_dep[d] -= 1


@njit(cache=True)
def mejor_2opt_estrella(E, I, vecinos, orden, lambdas, estricto, primera_mejora, ancho):
    """Recorre el vecindario granular de 2-opt*.

    Para cada cliente c (ruta r1, posición pc) y cada vecino v en otra ruta
    (r2, posición pv) se evalúan los dos cortes que dejan a c y v contiguos:
      (i, k) = (pc, pv-1): r1 queda … c, v, … (c seguido de la cola de r2 desde v)
      (i, k) = (pc-1, pv): r2 queda … v, c, … (v seguido de la cola de r1 desde c)
    Devuelve (valor, r1, i, r2, k, d_costo, d_Q, d_W, d_V) con r1 = -1 si ninguno mejora.
    """
    rutas, largo, dep_ruta, carga_ruta, carga_pref = E[0], E[1], E[2], E[3], E[5]
    ruta_de, pos_de, carga_dep, nrutas_dep = E[6], E[7], E[8], E[9]
    D, f, W, V, Q, g = I[0], I[2], I[3], I[4], I[5], I[6]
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
                # --- fórmulas de delta_2opt_estrella en línea (T1) ---
                d1 = dep_ruta[r1]
                d2 = dep_ruta[r2]
                a = rutas[r1, i]                 # x_i (d1 si i = 0)
                u = rutas[r2, k]                 # y_k (d2 si k = 0)
                vacia_b = i == L1
                vacia_e = k == L2
                b_ini, b_fin = rutas[r1, i + 1], rutas[r1, L1]
                e_ini, e_fin = rutas[r2, k + 1], rutas[r2, L2]
                g1 = D[a, d1] if vacia_e else D[a, e_ini] + D[e_fin, d1]
                g2 = D[u, d2] if vacia_b else D[u, b_ini] + D[b_fin, d2]
                g3 = D[a, d1] if vacia_b else D[a, b_ini] + D[b_fin, d1]
                g4 = D[u, d2] if vacia_e else D[u, e_ini] + D[e_fin, d2]
                dc = g1 + g2 - g3 - g4
                vacia1 = i + (L2 - k) == 0
                vacia2 = k + (L1 - i) == 0
                if vacia1:
                    dc -= g
                    if d1 != d2 and nrutas_dep[d1] == 1:
                        dc -= f[d1]
                if vacia2:
                    dc -= g
                    if d1 != d2 and nrutas_dep[d2] == 1:
                        dc -= f[d2]
                cola_b = carga_ruta[r1] - carga_pref[r1, i]
                cola_e = carga_ruta[r2] - carga_pref[r2, k]
                nueva1 = carga_pref[r1, i] + cola_e
                nueva2 = carga_pref[r2, k] + cola_b
                dq = (_exceso(nueva1, Q) + _exceso(nueva2, Q)
                      - _exceso(carga_ruta[r1], Q) - _exceso(carga_ruta[r2], Q))
                dw = 0
                pierde1 = -1 if vacia1 else 0
                pierde2 = -1 if vacia2 else 0
                if d1 != d2:
                    dw = (_exceso(carga_dep[d1] + cola_e - cola_b, W[d1]) - _exceso(carga_dep[d1], W[d1])
                          + _exceso(carga_dep[d2] + cola_b - cola_e, W[d2]) - _exceso(carga_dep[d2], W[d2]))
                    dv = (_exceso(nrutas_dep[d1] + pierde1, V[d1]) - _exceso(nrutas_dep[d1], V[d1])
                          + _exceso(nrutas_dep[d2] + pierde2, V[d2]) - _exceso(nrutas_dep[d2], V[d2]))
                else:
                    nn = nrutas_dep[d1]
                    dv = _exceso(nn + pierde1 + pierde2, V[d1]) - _exceso(nn, V[d1])
                if estricto:
                    if dq > 0 or dw > 0 or dv > 0:
                        continue
                    val = dc
                else:
                    val = dc + lambdas[0] * dq + lambdas[1] * dw + lambdas[2] * dv
                if val < mejor_val:
                    mejor_val = val
                    m_r1, m_i, m_r2, m_k = r1, i, r2, k
                    m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
                    if primera_mejora:
                        return mejor_val, m_r1, m_i, m_r2, m_k, m_dc, m_dq, m_dw, m_dv
    return mejor_val, m_r1, m_i, m_r2, m_k, m_dc, m_dq, m_dw, m_dv


def _validar_2opt_estrella(est: Estado, r1: int, i: int, r2: int, k: int) -> None:
    L1, L2 = int(est.largo[r1]), int(est.largo[r2])
    if r1 == r2 or L1 == 0 or L2 == 0:
        raise ValueError("2-opt* necesita dos rutas distintas y no vacías")
    if not (0 <= i <= L1 and 0 <= k <= L2):
        raise ValueError(f"cortes ({i}, {k}) fuera de rango para rutas de {L1} y {L2} clientes")
    if i + L2 - k > est.ancho - 2 or k + L1 - i > est.ancho - 2:
        raise ValueError("una de las rutas nuevas no cabe en el ancho de la matriz")


def dos_opt_estrella_delta(est: Estado, r1: int, i: int, r2: int, k: int) -> Delta:
    """Delta de intercambiar la cola de r1 (tras la posición i) con la de r2 (tras k)."""
    _validar_2opt_estrella(est, r1, i, r2, k)
    return Delta(*delta_2opt_estrella(r1, i, r2, k, est.E, est.I))


def dos_opt_estrella_aplicar(est: Estado, r1: int, i: int, r2: int, k: int) -> None:
    _validar_2opt_estrella(est, r1, i, r2, k)
    aplicar_2opt_estrella(r1, i, r2, k, est.E, est.I)


def dos_opt_estrella_mejor(est: Estado, vecinos: np.ndarray, orden: np.ndarray | None = None,
                           lambdas=(0.0, 0.0, 0.0), estricto: bool = True,
                           primera_mejora: bool = False) -> Mov2OptEstrella | None:
    """Mejor 2-opt* del vecindario granular, o None si ninguno mejora."""
    if orden is None:
        orden = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    r = mejor_2opt_estrella(est.E, est.I, vecinos, orden, np.asarray(lambdas, dtype=np.float64),
                            estricto, primera_mejora, est.ancho)
    if r[1] < 0:
        return None
    return Mov2OptEstrella(float(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[4]),
                           Delta(float(r[5]), int(r[6]), int(r[7]), int(r[8])))


# =============================================================================
# 5. OPERACIONES DE DEPÓSITO (mueven rutas completas)
# =============================================================================
#  Las tres operaciones reasignan un conjunto de rutas completas a otros
#  depósitos, sin cambiar el orden de sus clientes. Mover la ruta k del
#  depósito d al depósito t solo cambia sus dos aristas extremas:
#    D[t, primero] + D[ultimo, t] - D[d, primero] - D[ultimo, d]
#  y el delta total suma ese cambio para cada ruta movida, más +f de los
#  depósitos que se abren y -f de los que quedan sin rutas.
#
#    CERRAR i        cada ruta de i pasa al depósito abierto (distinto de i)
#                    con menor costo de extremos que aún tenga capacidad
#                    (W y V); si ninguno la tiene, al de menor costo. Las rutas
#                    se reparten de mayor a menor carga.
#    ABRIR j         pasan a j las rutas (de cualquier depósito) que ahorran
#                    acercándose a j, de mayor a menor ahorro, mientras quepan
#                    en W_j y V_j; si ninguna ahorra, la que menos pierde.
#    INTERCAMBIAR    todas las rutas del depósito abierto i pasan al cerrado j.
#  La selección de rutas es determinista, así que delta y aplicación eligen
#  exactamente las mismas rutas. Los órdenes usan mergesort (estable) para que
#  el resultado sea igual con y sin Numba.
# =============================================================================

DEP_CERRAR, DEP_ABRIR, DEP_INTERCAMBIAR = 0, 1, 2
NOMBRES_DEP = ("cerrar", "abrir", "intercambiar")


@njit(cache=True)
def _rutas_a_mover(tipo, i, j, E, I, sel, dest):
    """Llena sel (ranuras) y dest (depósito destino) y devuelve cuántas rutas
    se mueven, o -1 si la operación no es válida en este estado."""
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    carga_dep, nrutas_dep = E[8], E[9]
    D, W, V = I[0], I[3], I[4]
    m = W.shape[0]
    K = largo.shape[0]
    n_sel = 0

    if tipo == DEP_INTERCAMBIAR:
        if i == j or nrutas_dep[i] == 0 or nrutas_dep[j] > 0:
            return -1
        for k in range(K):
            if largo[k] > 0 and dep_ruta[k] == i:
                sel[n_sel] = k
                dest[n_sel] = j
                n_sel += 1
        return n_sel

    if tipo == DEP_CERRAR:
        if nrutas_dep[i] == 0:
            return -1
        otros = 0
        for t in range(m):
            if t != i and nrutas_dep[t] > 0:
                otros += 1
        if otros == 0:
            return -1                            # no hay a dónde mandar sus rutas
        cand = np.empty(nrutas_dep[i], dtype=np.int64)
        nc = 0
        for k in range(K):
            if largo[k] > 0 and dep_ruta[k] == i:
                cand[nc] = k
                nc += 1
        orden = np.argsort(-carga_ruta[cand], kind="mergesort")   # de mayor a menor carga
        carga = carga_dep.copy()
        nr = nrutas_dep.copy()
        for o in range(nc):
            k = cand[orden[o]]
            primero = rutas[k, 1]
            ultimo = rutas[k, largo[k]]
            mejor_t, mejor_c = -1, np.inf        # el más barato
            libre_t, libre_c = -1, np.inf        # el más barato con capacidad
            for t in range(m):
                if t == i or nrutas_dep[t] == 0:
                    continue
                costo = D[t, primero] + D[ultimo, t]
                if costo < mejor_c:
                    mejor_t, mejor_c = t, costo
                if carga[t] + carga_ruta[k] <= W[t] and nr[t] + 1 <= V[t] and costo < libre_c:
                    libre_t, libre_c = t, costo
            t = libre_t if libre_t >= 0 else mejor_t
            sel[n_sel] = k
            dest[n_sel] = t
            n_sel += 1
            carga[t] += carga_ruta[k]
            nr[t] += 1
        return n_sel

    # DEP_ABRIR
    if nrutas_dep[j] > 0:
        return -1
    nact = 0
    for k in range(K):
        if largo[k] > 0:
            nact += 1
    if nact == 0:
        return -1
    cand = np.empty(nact, dtype=np.int64)
    ahorro = np.empty(nact, dtype=np.float64)
    nc = 0
    for k in range(K):
        if largo[k] > 0:
            d = dep_ruta[k]
            primero = rutas[k, 1]
            ultimo = rutas[k, largo[k]]
            cand[nc] = k
            ahorro[nc] = D[j, primero] + D[ultimo, j] - D[d, primero] - D[ultimo, d]
            nc += 1
    orden = np.argsort(ahorro, kind="mergesort")  # de mayor a menor ahorro (más negativo primero)
    carga_j = 0
    nr_j = 0
    for o in range(nc):
        idx = orden[o]
        if ahorro[idx] >= 0:
            break
        k = cand[idx]
        if carga_j + carga_ruta[k] <= W[j] and nr_j + 1 <= V[j]:
            sel[n_sel] = k
            dest[n_sel] = j
            n_sel += 1
            carga_j += carga_ruta[k]
            nr_j += 1
    if n_sel == 0:                               # ninguna ahorra: la que menos pierde
        sel[0] = cand[orden[0]]
        dest[0] = j
        n_sel = 1
    return n_sel


@njit(cache=True)
def _delta_reasignacion(n_sel, sel, dest, E, I):
    """Delta exacto de mover las rutas sel[:n_sel] a los depósitos dest[:n_sel]."""
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    carga_dep, nrutas_dep = E[8], E[9]
    D, f, W, V = I[0], I[2], I[3], I[4]
    carga = carga_dep.copy()
    nr = nrutas_dep.copy()
    dc = 0.0
    for t in range(n_sel):
        k = sel[t]
        viejo = dep_ruta[k]
        nuevo = dest[t]
        primero = rutas[k, 1]
        ultimo = rutas[k, largo[k]]
        dc += D[nuevo, primero] + D[ultimo, nuevo] - D[viejo, primero] - D[ultimo, viejo]
        carga[viejo] -= carga_ruta[k]
        carga[nuevo] += carga_ruta[k]
        nr[viejo] -= 1
        nr[nuevo] += 1
    d_w = 0
    d_v = 0
    for d in range(f.shape[0]):
        if nrutas_dep[d] > 0 and nr[d] == 0:
            dc -= f[d]                           # el depósito se cierra
        elif nrutas_dep[d] == 0 and nr[d] > 0:
            dc += f[d]                           # el depósito se abre
        d_w += _exceso(carga[d], W[d]) - _exceso(carga_dep[d], W[d])
        d_v += _exceso(nr[d], V[d]) - _exceso(nrutas_dep[d], V[d])
    return dc, 0, d_w, d_v


@njit(cache=True)
def delta_deposito(tipo, i, j, E, I):
    """Delta de una operación de depósito; costo infinito si no es válida."""
    K = E[1].shape[0]
    sel = np.empty(K, dtype=np.int64)
    dest = np.empty(K, dtype=np.int64)
    n_sel = _rutas_a_mover(tipo, i, j, E, I, sel, dest)
    if n_sel <= 0:
        return np.inf, 0, 0, 0
    return _delta_reasignacion(n_sel, sel, dest, E, I)


@njit(cache=True)
def aplicar_deposito(tipo, i, j, E, I):
    """Aplica la operación: cambia el depósito de cada ruta seleccionada."""
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    carga_dep, nrutas_dep = E[8], E[9]
    K = largo.shape[0]
    sel = np.empty(K, dtype=np.int64)
    dest = np.empty(K, dtype=np.int64)
    n_sel = _rutas_a_mover(tipo, i, j, E, I, sel, dest)   # se eligen antes de modificar nada
    for t in range(n_sel):
        k = sel[t]
        viejo = dep_ruta[k]
        nuevo = dest[t]
        rutas[k, 0] = nuevo
        rutas[k, largo[k] + 1] = nuevo
        dep_ruta[k] = nuevo
        carga_dep[viejo] -= carga_ruta[k]
        carga_dep[nuevo] += carga_ruta[k]
        nrutas_dep[viejo] -= 1
        nrutas_dep[nuevo] += 1
        recalcular_ruta(k, E, I)


@njit(cache=True)
def mejor_deposito(E, I, lambdas, estricto):
    """Evalúa todas las operaciones de depósito válidas y devuelve la mejor.

    Son a lo sumo m cierres o aperturas más (abiertos x cerrados) intercambios;
    con m <= 28 se evalúan todas. Devuelve (valor, tipo, i, j, d_costo, d_Q,
    d_W, d_V) con tipo = -1 si ninguna mejora.
    """
    nrutas_dep = E[9]
    m = nrutas_dep.shape[0]
    ops = np.empty((m * m + m, 3), dtype=np.int64)
    n_ops = 0
    for a in range(m):
        if nrutas_dep[a] > 0:
            ops[n_ops, 0], ops[n_ops, 1], ops[n_ops, 2] = DEP_CERRAR, a, -1
            n_ops += 1
            for b in range(m):
                if nrutas_dep[b] == 0:
                    ops[n_ops, 0], ops[n_ops, 1], ops[n_ops, 2] = DEP_INTERCAMBIAR, a, b
                    n_ops += 1
        else:
            ops[n_ops, 0], ops[n_ops, 1], ops[n_ops, 2] = DEP_ABRIR, -1, a
            n_ops += 1
    mejor_val = -EPS_MEJORA
    m_tipo, m_i, m_j = -1, -1, -1
    m_dc, m_dq, m_dw, m_dv = 0.0, 0, 0, 0
    for o in range(n_ops):
        dc, dq, dw, dv = delta_deposito(ops[o, 0], ops[o, 1], ops[o, 2], E, I)
        if dc == np.inf:
            continue
        val = _valor(dc, dq, dw, dv, lambdas, estricto)
        if val < mejor_val:
            mejor_val = val
            m_tipo, m_i, m_j = ops[o, 0], ops[o, 1], ops[o, 2]
            m_dc, m_dq, m_dw, m_dv = dc, dq, dw, dv
    return mejor_val, m_tipo, m_i, m_j, m_dc, m_dq, m_dw, m_dv


def _validar_deposito(est: Estado, tipo: int, i: int, j: int) -> None:
    abiertos = est.nrutas_dep > 0
    m = est.inst.m
    if tipo == DEP_CERRAR:
        ok = 0 <= i < m and abiertos[i] and abiertos.sum() >= 2
    elif tipo == DEP_ABRIR:
        ok = 0 <= j < m and not abiertos[j] and est.num_rutas() > 0
    elif tipo == DEP_INTERCAMBIAR:
        ok = 0 <= i < m and 0 <= j < m and abiertos[i] and not abiertos[j]
    else:
        ok = False
    if not ok:
        raise ValueError(f"operación de depósito inválida: tipo={tipo}, i={i}, j={j}")


def deposito_delta(est: Estado, tipo: int, i: int, j: int) -> Delta:
    """Delta de una operación de depósito (DEP_CERRAR i, DEP_ABRIR j, DEP_INTERCAMBIAR i->j)."""
    _validar_deposito(est, tipo, i, j)
    return Delta(*delta_deposito(tipo, i, j, est.E, est.I))


def deposito_aplicar(est: Estado, tipo: int, i: int, j: int) -> None:
    _validar_deposito(est, tipo, i, j)
    aplicar_deposito(tipo, i, j, est.E, est.I)


def deposito_mejor(est: Estado, vecinos: np.ndarray | None = None, orden: np.ndarray | None = None,
                   lambdas=(0.0, 0.0, 0.0), estricto: bool = True,
                   primera_mejora: bool = False) -> MovDeposito | None:
    """Mejor operación de depósito, o None si ninguna mejora.

    Recibe vecinos, orden y primera_mejora solo para tener la misma firma que
    los otros movimientos; siempre evalúa todas las operaciones.
    """
    r = mejor_deposito(est.E, est.I, np.asarray(lambdas, dtype=np.float64), estricto)
    if r[1] < 0:
        return None
    return MovDeposito(float(r[0]), int(r[1]), int(r[2]), int(r[3]),
                       Delta(float(r[4]), int(r[5]), int(r[6]), int(r[7])))
