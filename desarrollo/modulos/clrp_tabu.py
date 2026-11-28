# =============================================================================
#  clrp_tabu.py — ETAPA 5: búsqueda tabú con penalización adaptativa para el CLRP
#
#  Plantilla (Talbi, Alg. 2.9, p. 141; Gendreau, HB 2003, §3.6, p. 44):
#      s <- s0 (constructiva + VND, plan)
#      repetir
#          s' <- mejor vecino ADMISIBLE de s (no tabú, o tabú que cumple la
#                aspiración), aunque empeore              [HB p. 44; TA p. 140]
#          s  <- s';  actualizar la lista tabú y las memorias
#          ajustar los pesos de penalización (oscilación estratégica)
#          si hay estancamiento: diversificar
#      hasta el criterio de parada; devolver la mejor solución FACTIBLE
#
#  Vecindario de cada iteración (vecindario granular, listas de 25 vecinos;
#  listas de candidatos [HB p. 45]):
#    - relocate, swap, 2-opt y 2-opt* (etapa 1), evaluados todos y elegido
#      el mejor admisible;
#    - cada 50 iteraciones, en su lugar, las operaciones de depósito (cerrar,
#      abrir, intercambiar), análogas al Add/Drop/Swap del CPLP [HB p. 42].
#
#  Memoria de corto plazo (lista tabú):
#    - Atributo (cliente, ruta de origen) del plan: el tabú "más fuerte" de
#      Gendreau para el CVRP, (v1, R1): prohíbe llevar v1 de vuelta a R1 sin
#      importar su ruta actual [HB p. 43]. Se guarda en una matriz T[c, r] con
#      la iteración hasta la que es tabú (etiquetas de expiración, HB p. 44).
#      La ruta se identifica por su ranura en el Estado.
#    - Permanencia aleatoria uniforme en [7, 15] (TS robusta, TA p. 143,
#      ej. 2.28; HB pp. 43-44).
#    - Movimientos dentro de una misma ruta (2-opt, relocate y swap en la
#      misma ruta): no cambian ninguna asignación, así que el atributo no los
#      cubre; solo se admiten si mejoran, y por eso no pueden formar ciclos
#      (regla propia, TS01).
#    - Depósitos: lista tabú aparte sobre el estado (abierto o cerrado) del
#      depósito afectado, como en el Add/Drop/Swap del CPLP [HB p. 43]. Su
#      permanencia se mide en rondas de operaciones de depósito.
#  Aspiración por objetivo: un movimiento tabú se admite si lleva a una
#  solución factible mejor que la mejor factible conocida [HB p. 44; TA p. 141].
#
#  Manejo de restricciones: PENALIZACIÓN ADAPTATIVA [TA p. 51, ej. 1.39,
#  pp. 51-52; HB p. 47]. La búsqueda minimiza
#        f'(s) = f(s) + lambda_Q * exceso_Q + lambda_W * exceso_W + lambda_V * exceso_V
#  con un peso por restricción (como alpha y beta del ej. 1.39). Cada mu = 10
#  iteraciones, si las últimas mu soluciones violaron la restricción en todas,
#  su peso se multiplica por 2; si no la violaron en ninguna, se divide entre 2
#  (valores del ejemplo de Talbi: pesos iniciales 1 y factor 2). Así la
#  búsqueda oscila alrededor de la frontera de factibilidad (oscilación
#  estratégica [HB p. 47; TA p. 145]). La mejor solución FACTIBLE se guarda
#  aparte y es la única que se reporta.
#  Variante "estricta" (para la ablación de la etapa 8): se rechaza todo
#  movimiento que aumente un exceso (estrategia de rechazo).
#
#  Memoria de largo plazo y diversificación: se cuenta cuántas iteraciones ha
#  estado abierto cada depósito (memoria de frecuencia [TA p. 145; HB p. 46]).
#  Tras 500 iteraciones sin mejorar, se reinicia desde la mejor solución
#  factible [TA p. 144; HB p. 46] y se fuerza a abrir el depósito cerrado menos
#  usado (o, si todos están abiertos, a cerrar el más usado), como la
#  diversificación del CPLP de Gendreau: "abrir plantas en sitios rara vez
#  usados o cerrar las más usadas" [HB p. 46].
#
#  Condición de cobertura (regla propia, TS04): no se admiten cierres ni
#  intercambios de depósito que dejen la capacidad efectiva abierta,
#  sum min(W_i, V_i * Q), por debajo de la demanda total (la misma condición de
#  la constructiva, P21). Sin ella, cerrar un depósito podía dejar la solución
#  sin salida factible por ruteo y la penalización crecía sin control.
#
#  Parada y reproducción (AG03): tiempo máximo o número máximo de iteraciones,
#  el que llegue primero; con la semilla y las iteraciones registradas, la
#  corrida se reproduce idéntica en cualquier equipo.
#
#  Rendimiento (T1): las fórmulas de los deltas están escritas en línea dentro
#  del recorrido; son las mismas de clrp_movimientos.py, en el mismo orden de
#  operaciones, y las pruebas comprueban que el resultado es idéntico.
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
from clrp_estado import Estado, listas_vecinos, njit
from clrp_movimientos import (DEP_ABRIR, DEP_CERRAR, DEP_INTERCAMBIAR, NOMBRES_DEP, aplicar_2opt,
                              aplicar_2opt_estrella, aplicar_deposito, aplicar_relocate, aplicar_swap,
                              delta_deposito)
from clrp_vnd import vnd

EPS = 1e-6                                       # una mejora cuenta si baja más de esto (D12)
REL, SWP, OPT, OPTE, DEP, DIV = 0, 1, 2, 3, 4, 5  # tipos de movimiento (traza)
NOMBRES_MOV = ("relocate", "swap", "2opt", "2opt_estrella")
CAMPOS_TRAZA = ("iteracion", "costo", "mejor_factible", "factible", "exceso_Q", "exceso_W",
                "exceso_V", "lambda_Q", "lambda_W", "lambda_V", "depositos", "movimiento", "tiempo")
# La última columna (tiempo) es la única que cambia entre equipos; las comparaciones
# de reproducción usan traza[:, :-1].


@dataclass
class ParametrosTabu:
    """Parámetros de la búsqueda tabú. Los de la malla de la etapa 7 son la
    permanencia y las iteraciones sin mejora; el resto queda fijo."""
    permanencia: tuple[int, int] = (7, 15)        # TS robusta: uniforme en [min, max] (plan)
    iter_sin_mejora: int = 500                    # diversificar tras estas iteraciones (plan)
    frecuencia_deposito: int = 50                 # operaciones de depósito cada k iteraciones (plan)
    permanencia_deposito: tuple[int, int] = (2, 4)  # en rondas de operaciones de depósito (TS03)
    mu: int = 10                                  # ventana de la penalización adaptativa (TS02)
    factor: float = 2.0                           # multiplicar / dividir (TA p. 52)
    lambda_inicial: float = 1.0                   # TA p. 52
    lambda_min: float = 1.0                       # piso: no baja del valor inicial (TS02)
    lambda_max: float = 1e6
    penalizacion: str = "adaptativa"              # "adaptativa" | "estricta" (ablación)
    diversificacion: str = "frecuencia"           # "frecuencia" | "reinicio" | "no"
    cobertura: bool = True                        # condición de cobertura en depósitos (TS04)
    tiempo_max: float = 60.0                      # segundos (AG03)
    max_iteraciones: int = 10 ** 9                # (AG03)
    k_vecinos: int = 25                           # listas de candidatos (D11)


@dataclass
class ResultadoTabu:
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
    movimientos: dict = field(default_factory=dict)
    operaciones_deposito: dict = field(default_factory=dict)
    aspiraciones: int = 0
    diversificaciones: int = 0
    iteraciones_infactibles: int = 0
    cambios_factibilidad: int = 0                 # pasos factible <-> infactible (oscilación)
    configuraciones_deposito: int = 0             # conjuntos de depósitos abiertos distintos visitados
    traza: np.ndarray | None = None               # una fila por iteración, columnas CAMPOS_TRAZA
    parametros: dict = field(default_factory=dict)


# =============================================================================
# 1. NÚCLEO: MEJOR VECINO ADMISIBLE DE RUTEO
# =============================================================================

@njit(cache=True)
def _ex(x, limite):
    """Parte de x que sobrepasa el límite (0 si no lo sobrepasa)."""
    return x - limite if x > limite else 0


@njit(cache=True)
def mejor_admisible(E, I, vecinos, orden, lam, T, it, costo, ex, mejor_fact, ancho, estricto):
    """Recorre relocate, swap, 2-opt y 2-opt* y devuelve el mejor vecino
    ADMISIBLE por valor penalizado, aunque empeore.

    Admisible = no tabú, o tabú con aspiración (lleva a una solución factible
    de costo < mejor_fact). Los movimientos dentro de una misma ruta solo se
    admiten si mejoran (TS01). Con estricto=True se descarta todo movimiento
    que aumente algún exceso.
    Devuelve (valor, tipo, a, b, c, d, d_costo, d_Q, d_W, d_V, aspirado):
      relocate:  a = cliente, b = ruta destino (-1 = nueva), c = posición, d = depósito de la nueva
      swap:      a, b = clientes
      2-opt:     a = ruta, b..c = tramo invertido
      2-opt*:    a = r1, b = corte i, c = r2, d = corte k
    tipo = -1 si no hay ningún vecino admisible.
    """
    rutas, largo, dep_ruta, carga_ruta = E[0], E[1], E[2], E[3]
    carga_pref, ruta_de, pos_de, carga_dep, nrutas_dep = E[5], E[6], E[7], E[8], E[9]
    D, q, f, W, V, Q, g = I[0], I[1], I[2], I[3], I[4], I[5], I[6]
    m = f.shape[0]
    K = vecinos.shape[1]
    lq, lw, lv = lam[0], lam[1], lam[2]
    e0, e1, e2 = ex[0], ex[1], ex[2]
    bv = np.inf                                  # mejor valor admisible (puede ser > 0)
    bt, ba, bb, bc, bd = -1, -1, -1, -1, -1
    bdc, bdq, bdw, bdv = 0.0, 0, 0, 0
    basp = False
    for idx in range(orden.shape[0]):
        c = orden[idx]
        r1 = ruta_de[c]
        i = pos_de[c]
        L1 = largo[r1]
        d1 = dep_ruta[r1]
        qc = q[c]
        p = rutas[r1, i - 1]
        s = rutas[r1, i + 1]
        quitar = D[p, s] - D[p, c] - D[c, s]
        vacia = L1 == 1
        cr1 = carga_ruta[r1]
        # ---------------- RELOCATE (fórmulas de delta_relocate) ----------------
        for t in range(-1, 2 * K):
            if t == -1:                          # ruta nueva en el depósito de c
                if vacia:
                    continue
                r2 = -1
                j = 0
                d2 = d1
            else:
                v = vecinos[c, t // 2]
                r2 = ruta_de[v]
                j = pos_de[v] + (t % 2)          # antes o después del vecino v
                if r2 == r1:                     # misma ruta: solo si mejora (TS01)
                    if j == i or j == i + 1:
                        continue
                    a = rutas[r1, j - 1]
                    b = rutas[r1, j]
                    dc = (D[p, s] - D[p, c] - D[c, s]) + (D[a, c] + D[c, b] - D[a, b])
                    if dc >= -EPS or dc >= bv:
                        continue
                    bv = dc
                    bt, ba, bb, bc, bd = REL, c, r2, j, -1
                    bdc, bdq, bdw, bdv = dc, 0, 0, 0
                    basp = False
                    continue
                if largo[r2] + 1 > ancho - 2:
                    continue                     # la ruta destino no cabe en la fila
                d2 = dep_ruta[r2]
            nueva = r2 < 0
            delta = quitar
            if nueva:
                delta += D[d2, c] + D[c, d2] + g
            else:
                a = rutas[r2, j - 1]
                b = rutas[r2, j]
                delta += D[a, c] + D[c, b] - D[a, b]
            if vacia:
                delta -= g
                if d1 != d2 and nrutas_dep[d1] == 1:
                    delta -= f[d1]
            if nrutas_dep[d2] == 0:
                delta += f[d2]
            carga2 = 0 if nueva else carga_ruta[r2]
            d_q = (_ex(cr1 - qc, Q) - _ex(cr1, Q) + _ex(carga2 + qc, Q) - _ex(carga2, Q))
            d_w = 0
            if d1 != d2:
                d_w = (_ex(carga_dep[d1] - qc, W[d1]) - _ex(carga_dep[d1], W[d1])
                       + _ex(carga_dep[d2] + qc, W[d2]) - _ex(carga_dep[d2], W[d2]))
            pierde = -1 if vacia else 0
            gana = 1 if nueva else 0
            if d1 == d2:
                nn = nrutas_dep[d1]
                d_v = _ex(nn + pierde + gana, V[d1]) - _ex(nn, V[d1])
            else:
                d_v = (_ex(nrutas_dep[d1] + pierde, V[d1]) - _ex(nrutas_dep[d1], V[d1])
                       + _ex(nrutas_dep[d2] + gana, V[d2]) - _ex(nrutas_dep[d2], V[d2]))
            if estricto and (d_q > 0 or d_w > 0 or d_v > 0):
                continue
            val = delta + lq * d_q + lw * d_w + lv * d_v
            if val >= bv:
                continue
            asp = False
            if (not nueva) and T[c, r2] > it:    # tabú: c no puede volver a r2
                if not (e0 + d_q == 0 and e1 + d_w == 0 and e2 + d_v == 0
                        and costo + delta < mejor_fact - EPS):
                    continue
                asp = True                       # aspiración por objetivo
            bv = val
            bt, ba, bb, bc, bd = REL, c, r2, j, (d2 if nueva else -1)
            bdc, bdq, bdw, bdv = delta, d_q, d_w, d_v
            basp = asp
        # ---------------- SWAP, 2-OPT y 2-OPT* con cada vecino ----------------
        for t in range(K):
            v = vecinos[c, t]
            rv = ruta_de[v]
            kv = pos_de[v]
            # ---- swap con v, con su anterior y con su siguiente (delta_swap)
            for op in range(3):
                if op == 0:
                    dd = v
                elif op == 1:
                    dd = rutas[rv, kv - 1]
                else:
                    dd = rutas[rv, kv + 1]
                if dd < m or dd == c:
                    continue
                k = pos_de[dd]                   # dd está en la ruta rv
                if rv == r1:                     # misma ruta: solo si mejora (TS01)
                    x, y, ix, ky = c, dd, i, k
                    if ix > ky:
                        x, y = y, x
                        ix, ky = ky, ix
                    a1 = rutas[r1, ix - 1]
                    b2 = rutas[r1, ky + 1]
                    if ky == ix + 1:
                        dc = D[a1, y] + D[y, x] + D[x, b2] - D[a1, x] - D[x, y] - D[y, b2]
                    else:
                        b1 = rutas[r1, ix + 1]
                        a2 = rutas[r1, ky - 1]
                        dc = (D[a1, y] + D[y, b1] - D[a1, x] - D[x, b1]) + \
                             (D[a2, x] + D[x, b2] - D[a2, y] - D[y, b2])
                    if dc >= -EPS or dc >= bv:
                        continue
                    bv = dc
                    bt, ba, bb, bc, bd = SWP, c, dd, -1, -1
                    bdc, bdq, bdw, bdv = dc, 0, 0, 0
                    basp = False
                    continue
                p2 = rutas[rv, k - 1]
                s2 = rutas[rv, k + 1]
                dc = (D[p, dd] + D[dd, s] - D[p, c] - D[c, s]) + \
                     (D[p2, c] + D[c, s2] - D[p2, dd] - D[dd, s2])
                qd = q[dd]
                d_q = (_ex(cr1 - qc + qd, Q) - _ex(cr1, Q)
                       + _ex(carga_ruta[rv] - qd + qc, Q) - _ex(carga_ruta[rv], Q))
                d_w = 0
                dr = dep_ruta[rv]
                if d1 != dr:
                    d_w = (_ex(carga_dep[d1] - qc + qd, W[d1]) - _ex(carga_dep[d1], W[d1])
                           + _ex(carga_dep[dr] - qd + qc, W[dr]) - _ex(carga_dep[dr], W[dr]))
                if estricto and (d_q > 0 or d_w > 0):
                    continue
                val = dc + lq * d_q + lw * d_w
                if val >= bv:
                    continue
                asp = False
                if T[c, rv] > it or T[dd, r1] > it:   # algún cliente vuelve a una ruta tabú
                    if not (e0 + d_q == 0 and e1 + d_w == 0 and e2 == 0
                            and costo + dc < mejor_fact - EPS):
                        continue
                    asp = True
                bv = val
                bt, ba, bb, bc, bd = SWP, c, dd, -1, -1
                bdc, bdq, bdw, bdv = dc, d_q, d_w, 0
                basp = asp
            if rv == r1:
                # ---- 2-opt (delta_2opt), dentro de la ruta: solo si mejora (TS01)
                aa = i if i < kv else kv
                bb2 = kv if i < kv else i
                for op in range(2):
                    ii = aa + 1 if op == 0 else aa
                    kk = bb2 if op == 0 else bb2 - 1
                    if ii >= kk:
                        continue
                    x0 = rutas[r1, ii - 1]
                    xi = rutas[r1, ii]
                    xk = rutas[r1, kk]
                    x1 = rutas[r1, kk + 1]
                    dc = D[x0, xk] + D[xi, x1] - D[x0, xi] - D[xk, x1]
                    if dc >= -EPS or dc >= bv:
                        continue
                    bv = dc
                    bt, ba, bb, bc, bd = OPT, r1, ii, kk, -1
                    bdc, bdq, bdw, bdv = dc, 0, 0, 0
                    basp = False
            else:
                # ---- 2-opt* (delta_2opt_estrella): intercambio de colas
                r2 = rv
                L2 = largo[r2]
                d2 = dep_ruta[r2]
                for op in range(2):
                    ii = i if op == 0 else i - 1
                    kk = kv - 1 if op == 0 else kv
                    if ii + L2 - kk > ancho - 2 or kk + L1 - ii > ancho - 2:
                        continue
                    a = rutas[r1, ii]
                    u = rutas[r2, kk]
                    vacia_b = ii == L1
                    vacia_e = kk == L2
                    b_ini = rutas[r1, ii + 1]
                    b_fin = rutas[r1, L1]
                    e_ini = rutas[r2, kk + 1]
                    e_fin = rutas[r2, L2]
                    g1 = D[a, d1] if vacia_e else D[a, e_ini] + D[e_fin, d1]
                    g2 = D[u, d2] if vacia_b else D[u, b_ini] + D[b_fin, d2]
                    g3 = D[a, d1] if vacia_b else D[a, b_ini] + D[b_fin, d1]
                    g4 = D[u, d2] if vacia_e else D[u, e_ini] + D[e_fin, d2]
                    dc = g1 + g2 - g3 - g4
                    vacia1 = ii + (L2 - kk) == 0
                    vacia2 = kk + (L1 - ii) == 0
                    if vacia1:
                        dc -= g
                        if d1 != d2 and nrutas_dep[d1] == 1:
                            dc -= f[d1]
                    if vacia2:
                        dc -= g
                        if d1 != d2 and nrutas_dep[d2] == 1:
                            dc -= f[d2]
                    cola_b = cr1 - carga_pref[r1, ii]
                    cola_e = carga_ruta[r2] - carga_pref[r2, kk]
                    n1 = carga_pref[r1, ii] + cola_e
                    n2 = carga_pref[r2, kk] + cola_b
                    d_q = (_ex(n1, Q) + _ex(n2, Q) - _ex(cr1, Q) - _ex(carga_ruta[r2], Q))
                    d_w = 0
                    pierde1 = -1 if vacia1 else 0
                    pierde2 = -1 if vacia2 else 0
                    if d1 != d2:
                        d_w = (_ex(carga_dep[d1] + cola_e - cola_b, W[d1]) - _ex(carga_dep[d1], W[d1])
                               + _ex(carga_dep[d2] + cola_b - cola_e, W[d2]) - _ex(carga_dep[d2], W[d2]))
                        d_v = (_ex(nrutas_dep[d1] + pierde1, V[d1]) - _ex(nrutas_dep[d1], V[d1])
                               + _ex(nrutas_dep[d2] + pierde2, V[d2]) - _ex(nrutas_dep[d2], V[d2]))
                    else:
                        nn = nrutas_dep[d1]
                        d_v = _ex(nn + pierde1 + pierde2, V[d1]) - _ex(nn, V[d1])
                    if estricto and (d_q > 0 or d_w > 0 or d_v > 0):
                        continue
                    val = dc + lq * d_q + lw * d_w + lv * d_v
                    if val >= bv:
                        continue
                    asp = False
                    # Tabú si la cabeza de alguna cola vuelve a una ruta prohibida (TS01).
                    tab = (not vacia_b and T[b_ini, r2] > it) or (not vacia_e and T[e_ini, r1] > it)
                    if tab:
                        if not (e0 + d_q == 0 and e1 + d_w == 0 and e2 + d_v == 0
                                and costo + dc < mejor_fact - EPS):
                            continue
                        asp = True
                    bv = val
                    bt, ba, bb, bc, bd = OPTE, r1, ii, r2, kk
                    bdc, bdq, bdw, bdv = dc, d_q, d_w, d_v
                    basp = asp
    return bv, bt, ba, bb, bc, bd, bdc, bdq, bdw, bdv, basp


# =============================================================================
# 2. NÚCLEO: MEJOR OPERACIÓN DE DEPÓSITO ADMISIBLE
# =============================================================================

@njit(cache=True)
def mejor_deposito_admisible(E, I, lam, Tdep, it, costo, ex, mejor_fact, estricto, cap, demanda):
    """Evalúa todas las operaciones de depósito y devuelve la mejor admisible
    por valor penalizado (aunque empeore).

    Tabú: cambiar el estado de un depósito con Tdep[i] > it [HB p. 43], salvo
    aspiración. Cobertura (TS04): con demanda > 0 se descartan los cierres e
    intercambios que dejarían sum(cap de los abiertos) < demanda.
    Devuelve (valor, tipo, i, j, d_costo, d_Q, d_W, d_V); tipo = -1 si no hay.
    """
    nrutas_dep = E[9]
    m = nrutas_dep.shape[0]
    cap_abierta = 0.0
    for x in range(m):
        if nrutas_dep[x] > 0:
            cap_abierta += cap[x]
    bv = np.inf
    bt, bi, bj = -1, -1, -1
    bdc, bdq, bdw, bdv = 0.0, 0, 0, 0
    for a in range(m):
        for b in range(-1, m):
            if nrutas_dep[a] > 0:
                if b == -1:
                    tipo, i, j = DEP_CERRAR, a, -1
                elif nrutas_dep[b] == 0:
                    tipo, i, j = DEP_INTERCAMBIAR, a, b
                else:
                    continue
            else:
                if b != -1:
                    continue
                tipo, i, j = DEP_ABRIR, -1, a
            if tipo != DEP_ABRIR and demanda > 0:
                nueva_cap = cap_abierta - cap[i] + (cap[j] if j >= 0 else 0.0)
                if nueva_cap < demanda:
                    continue                     # no cubriría la demanda (TS04)
            dc, dq, dw, dv = delta_deposito(tipo, i, j, E, I)
            if dc == np.inf:
                continue
            if estricto and (dq > 0 or dw > 0 or dv > 0):
                continue
            val = dc + lam[0] * dq + lam[1] * dw + lam[2] * dv
            if val >= bv:
                continue
            tab = (i >= 0 and Tdep[i] > it) or (j >= 0 and Tdep[j] > it)
            if tab and not (ex[0] + dq == 0 and ex[1] + dw == 0 and ex[2] + dv == 0
                            and costo + dc < mejor_fact - EPS):
                continue
            bv = val
            bt, bi, bj = tipo, i, j
            bdc, bdq, bdw, bdv = dc, dq, dw, dv
    return bv, bt, bi, bj, bdc, bdq, bdw, bdv


# =============================================================================
# 3. PENALIZACIÓN ADAPTATIVA
# =============================================================================

def actualizar_lambdas(lam: np.ndarray, ventana: np.ndarray, factor: float,
                       lam_min: float, lam_max: float) -> None:
    """Regla del ej. 1.39 de Talbi (pp. 51-52), una vez por restricción.

    ventana[t, x] = True si la solución de la iteración t violaba la
    restricción x (0 = Q, 1 = W, 2 = V). Si la violaron todas las mu
    soluciones, lambda_x se multiplica por el factor; si no la violó
    ninguna, se divide. Modifica lam en su lugar.
    """
    for x in range(3):
        if ventana[:, x].all():
            lam[x] = min(lam[x] * factor, lam_max)
        elif not ventana[:, x].any():
            lam[x] = max(lam[x] / factor, lam_min)


# =============================================================================
# 4. LA BÚSQUEDA
# =============================================================================

class _Azar:
    """Permanencias aleatorias generadas por bloques con NumPy (AG15):
    mismo resultado con y sin Numba y menos llamadas al generador."""

    def __init__(self, rng: np.random.Generator, lo: int, hi: int, bloque: int = 4096):
        self.rng, self.lo, self.hi, self.bloque = rng, lo, hi, bloque
        self.buf = np.empty(0, dtype=np.int64)
        self.pos = 0

    def __call__(self) -> int:
        if self.pos >= self.buf.shape[0]:
            self.buf = self.rng.integers(self.lo, self.hi + 1, size=self.bloque)
            self.pos = 0
        self.pos += 1
        return int(self.buf[self.pos - 1])


class BusquedaTabu:
    """Una corrida de la búsqueda tabú sobre una instancia (ver encabezado)."""

    def __init__(self, inst: Instancia, semilla: int, parametros: ParametrosTabu | None = None,
                 vecinos: np.ndarray | None = None):
        self.inst = inst
        self.semilla = int(semilla)
        self.par = parametros or ParametrosTabu()
        if self.par.penalizacion not in ("adaptativa", "estricta"):
            raise ValueError("penalizacion debe ser 'adaptativa' o 'estricta'")
        if self.par.diversificacion not in ("frecuencia", "reinicio", "no"):
            raise ValueError("diversificacion debe ser 'frecuencia', 'reinicio' o 'no'")
        self.rng = np.random.default_rng(self.semilla)
        self.vecinos = vecinos if vecinos is not None else listas_vecinos(inst, self.par.k_vecinos)
        self.estricto = self.par.penalizacion == "estricta"
        self.cap = capacidad_efectiva(inst).astype(np.float64)
        self.demanda = float(inst.q[inst.m:].sum()) if self.par.cobertura else -1.0

    # ---- aplicar un movimiento de ruteo y registrar sus atributos tabú ----------
    def _aplicar(self, est: Estado, r, T: np.ndarray, it: int, permanencia: _Azar) -> None:
        tipo, a, b, c, d = int(r[1]), int(r[2]), int(r[3]), int(r[4]), int(r[5])
        E, I = est.E, est.I
        if tipo == REL:                                  # c = a sale de r1
            r1 = int(est.ruta_de[a])
            aplicar_relocate(a, b, c, d, E, I)
            if b != r1:
                T[a, r1] = it + permanencia()
        elif tipo == SWP:                                # a y b intercambian rutas
            r1, r2 = int(est.ruta_de[a]), int(est.ruta_de[b])
            aplicar_swap(a, b, E, I)
            if r1 != r2:
                T[a, r1] = it + permanencia()
                T[b, r2] = it + permanencia()
        elif tipo == OPT:                                # dentro de la ruta: sin atributo
            aplicar_2opt(a, b, c, E, I)
        else:                                            # 2-opt*: las cabezas de las colas
            r1, i, r2, k = a, b, c, d
            L1, L2 = int(est.largo[r1]), int(est.largo[r2])
            cab_b = int(est.rutas[r1, i + 1]) if i < L1 else -1
            cab_e = int(est.rutas[r2, k + 1]) if k < L2 else -1
            aplicar_2opt_estrella(r1, i, r2, k, E, I)
            if cab_b >= 0:
                T[cab_b, r1] = it + permanencia()
            if cab_e >= 0:
                T[cab_e, r2] = it + permanencia()

    # ---- diversificación por memoria de frecuencia [HB p. 46] ----------------
    def _diversificar(self, est: Estado, frec: np.ndarray, Tdep: np.ndarray, it: int,
                      lam: np.ndarray, perm_dep: _Azar):
        """Fuerza abrir el depósito cerrado (no tabú) menos usado; si todos
        están abiertos, cierra el más usado que respete la cobertura. Devuelve
        (tipo, i, j, delta) o None si no se aplicó nada."""
        m = self.inst.m
        abiertos = est.nrutas_dep > 0
        cerrados = [x for x in range(m) if not abiertos[x] and Tdep[x] <= it]
        if cerrados:
            j = min(cerrados, key=lambda x: (frec[x], x))
            op = (DEP_ABRIR, -1, j)
        else:
            cap_ab = float(self.cap[abiertos].sum())
            cand = [x for x in range(m) if abiertos[x] and Tdep[x] <= it and abiertos.sum() >= 2
                    and (self.demanda <= 0 or cap_ab - self.cap[x] >= self.demanda)]
            if not cand:
                return None
            i = max(cand, key=lambda x: (frec[x], -x))
            op = (DEP_CERRAR, i, -1)
        delta = delta_deposito(op[0], op[1], op[2], est.E, est.I)
        if delta[0] == np.inf or (self.estricto and (delta[1] > 0 or delta[2] > 0 or delta[3] > 0)):
            return None
        aplicar_deposito(op[0], op[1], op[2], est.E, est.I)
        for x in (op[1], op[2]):
            if x >= 0:
                Tdep[x] = it + perm_dep() * self.par.frecuencia_deposito
        return op + (delta,)

    # ---- ciclo principal -------------------------------------------------------
    def correr(self, sol_inicial: Solucion | None = None) -> ResultadoTabu:
        par, inst = self.par, self.inst
        t0 = time.perf_counter()
        sol_c, _ = constructiva(inst)
        costo_constructiva = sol_c.costo()
        if sol_inicial is None:                          # constructiva + VND (plan)
            est = Estado.desde_solucion(sol_c)
            vnd(est, self.vecinos, np.random.default_rng(self.semilla))
        else:
            est = Estado.desde_solucion(sol_inicial)
        if not est.es_factible():
            raise ValueError("la solución inicial debe ser factible")
        m, n, N = inst.m, inst.n, inst.N
        T = np.zeros((N, n), dtype=np.int64)            # T[c, r]: tabú hasta esa iteración
        Tdep = np.zeros(m, dtype=np.int64)               # tabú de estado de cada depósito
        frec = np.zeros(m, dtype=np.int64)               # memoria de frecuencia (largo plazo)
        lam = np.full(3, par.lambda_inicial, dtype=np.float64)
        if self.estricto:
            lam[:] = 0.0
        ventana = np.zeros((par.mu, 3), dtype=np.bool_)
        permanencia = _Azar(self.rng, *par.permanencia)
        perm_dep = _Azar(self.rng, *par.permanencia_deposito)
        clientes = np.arange(m, N, dtype=np.int64)

        costo = est.costo()
        ex = np.array(est.excesos(), dtype=np.int64)
        costo_inicial = costo
        mejor = est.copia()
        mejor_c, it_mejor, t_mejor = costo, 0, 0.0
        it_evento = 0                                    # última mejora o diversificación
        movs = {k: 0 for k in NOMBRES_MOV}
        ops_dep = {k: 0 for k in NOMBRES_DEP}
        aspiraciones = diversificaciones = infactibles = cambios_fact = 0
        configuraciones = {(est.nrutas_dep > 0).tobytes()}
        fact_prev = True
        filas: list[np.ndarray] = []
        bloque = np.empty((4096, len(CAMPOS_TRAZA)), dtype=np.float64)
        nb = 0

        it = 0
        while it < par.max_iteraciones and time.perf_counter() - t0 < par.tiempo_max:
            it += 1
            tipo_mov = -1
            # (1) Cada k iteraciones, el vecindario son las operaciones de depósito.
            if par.frecuencia_deposito and it % par.frecuencia_deposito == 0:
                r = mejor_deposito_admisible(est.E, est.I, lam, Tdep, it, costo, ex, mejor_c,
                                             self.estricto, self.cap, self.demanda)
                if r[1] >= 0:
                    tipo, i, j = int(r[1]), int(r[2]), int(r[3])
                    aplicar_deposito(tipo, i, j, est.E, est.I)
                    for x in (i, j):
                        if x >= 0:
                            Tdep[x] = it + perm_dep() * par.frecuencia_deposito
                    costo += r[4]
                    ex += np.array(r[5:8], dtype=np.int64)
                    ops_dep[NOMBRES_DEP[tipo]] += 1
                    tipo_mov = DEP
            # (2) Si no, el mejor vecino admisible de ruteo.
            if tipo_mov < 0:
                r = mejor_admisible(est.E, est.I, self.vecinos, self.rng.permutation(clientes), lam,
                                    T, it, costo, ex, mejor_c, est.ancho, self.estricto)
                if r[1] < 0:
                    break                                # vecindario bloqueado [BH p. 88]
                self._aplicar(est, r, T, it, permanencia)
                costo += r[6]
                ex += np.array(r[7:10], dtype=np.int64)
                tipo_mov = int(r[1])
                movs[NOMBRES_MOV[tipo_mov]] += 1
                aspiraciones += int(r[10])
            # (3) Memorias, archivo de la mejor factible y oscilación.
            factible = not ex.any()
            infactibles += not factible
            cambios_fact += factible != fact_prev
            fact_prev = factible
            abiertos = est.nrutas_dep > 0
            frec += abiertos
            configuraciones.add(abiertos.tobytes())
            if factible and costo < mejor_c - EPS:
                mejor.copiar_desde(est)
                mejor_c, it_mejor, t_mejor = costo, it, time.perf_counter() - t0
                it_evento = it
            if not self.estricto:
                ventana[(it - 1) % par.mu] = ex > 0
                if it % par.mu == 0:
                    actualizar_lambdas(lam, ventana, par.factor, par.lambda_min, par.lambda_max)
            # (4) Diversificación tras iter_sin_mejora iteraciones sin mejorar.
            if par.diversificacion != "no" and it - it_evento >= par.iter_sin_mejora:
                diversificaciones += 1
                it_evento = it
                est.copiar_desde(mejor)                  # reinicio desde la mejor [TA p. 144]
                costo = mejor_c
                ex[:] = 0
                tipo_mov = DIV
                if par.diversificacion == "frecuencia":
                    op = self._diversificar(est, frec, Tdep, it, lam, perm_dep)
                    if op is not None:
                        costo += op[3][0]
                        ex += np.array(op[3][1:4], dtype=np.int64)
                factible = not ex.any()
                configuraciones.add((est.nrutas_dep > 0).tobytes())
            # (5) Traza de la iteración.
            bloque[nb] = (it, costo, mejor_c, factible, ex[0], ex[1], ex[2], lam[0], lam[1], lam[2],
                          np.count_nonzero(est.nrutas_dep), tipo_mov, time.perf_counter() - t0)
            nb += 1
            if nb == bloque.shape[0]:
                filas.append(bloque.copy())
                nb = 0
        filas.append(bloque[:nb].copy())

        # Control de la evaluación incremental: el costo y los excesos seguidos
        # con los deltas deben coincidir con el recálculo completo.
        if abs(est.costo() - costo) > 1e-4 or tuple(int(x) for x in ex) != est.excesos():
            raise RuntimeError("el costo o los excesos seguidos con los deltas no coinciden")
        if not mejor.es_factible() or abs(mejor.costo() - mejor_c) > 1e-4:
            raise RuntimeError("la mejor solución guardada no es factible o su costo no coincide")
        sol = mejor.a_solucion()
        return ResultadoTabu(
            solucion=sol, costo=sol.costo(), semilla=self.semilla, iteraciones=it,
            tiempo=time.perf_counter() - t0, tiempo_mejor=t_mejor, iteracion_mejor=it_mejor,
            costo_inicial=costo_inicial, costo_constructiva=costo_constructiva, movimientos=movs,
            operaciones_deposito=ops_dep, aspiraciones=aspiraciones, diversificaciones=diversificaciones,
            iteraciones_infactibles=infactibles, cambios_factibilidad=cambios_fact,
            configuraciones_deposito=len(configuraciones), traza=np.vstack(filas), parametros=asdict(par))


def busqueda_tabu(inst: Instancia, semilla: int, parametros: ParametrosTabu | None = None,
                  vecinos: np.ndarray | None = None, sol_inicial: Solucion | None = None) -> ResultadoTabu:
    """Envoltorio: una corrida de la búsqueda tabú."""
    return BusquedaTabu(inst, semilla, parametros, vecinos).correr(sol_inicial)


__all__ = ["BusquedaTabu", "CAMPOS_TRAZA", "ParametrosTabu", "ResultadoTabu", "actualizar_lambdas",
           "busqueda_tabu", "mejor_admisible", "mejor_deposito_admisible"]
