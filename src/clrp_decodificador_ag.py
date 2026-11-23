# =============================================================================
#  clrp_decodificador_ag.py — ETAPA 3, paso 1: decodificador del algoritmo genético
#
#  Cromosoma (plan, etapa 3): un vector binario de depósitos (cuáles pueden
#  abrirse) y una GRAN RUTA, es decir, una permutación de todos los clientes.
#  El decodificador convierte el cromosoma en una solución completa del CLRP;
#  es la estrategia de DECODIFICACIÓN de restricciones [Talbi p. 53]: la
#  capacidad del vehículo Q se cumple siempre y W_i y V_i se cumplen siempre
#  que los depósitos disponibles tengan capacidad. El exceso que quede se
#  penaliza con pesos estáticos [Talbi p. 50; B-H p. 32] (AG04).
#
#  Tres decodificadores (decisión AG01)
#    A. Asignación en el orden de la gran ruta (decodificador del plan,
#       corregido). Cada cliente, en el orden de la gran ruta, va al depósito
#       disponible más cercano que pueda recibirlo, y cada depósito corta su
#       secuencia con el corte óptimo (P04b). Es una permutación leída por un
#       algoritmo voraz en su orden [M–C p. 109].
#       Corrección (AG09): "puede recibirlo" exige carga + q_c <= W_i y que el
#       depósito no necesite más de V_i rutas. Como cada cliente se agrega al
#       final de la secuencia de su depósito, el corte simple incremental da
#       exactamente r_min, y por el lema P14 basta exigir r_min <= V_i para
#       que el corte óptimo respete V_i. Sin esta regla casi todos los
#       individuos excedían V_i (anexo D del registro).
#    B. Primero rutear, luego asignar. Se corta TODA la gran ruta en rutas
#       con programación dinámica (cada tramo usa su mejor depósito
#       disponible, sin mirar W_i ni V_i); después cada ruta se asigna a un
#       depósito con espacio en W_i y se empaca en uno de sus V_i vehículos
#       por primer ajuste [Talbi p. 22], y cada depósito vuelve a cortar su
#       secuencia con el corte óptimo (P04b).
#    C. Se decodifica con A y con B y se queda la mejor: primero la factible
#       y, entre iguales, la de menor valor penalizado.
#  Según las propiedades de un decodificador [Talbi p. 53], A cumple mejor la
#  propiedad 1 (toda representación da una solución factible) y B la
#  propiedad 2 (toda solución factible tiene una representación: al
#  concatenar sus rutas, B la reproduce o la mejora si W_i y V_i no limitan).
#  C combina ambas.
#
#  Qué devuelve cada decodificador: la solución en tres arreglos
#    clientes  (n)    clientes agrupados por depósito (de menor a mayor) y por
#                     ruta, en el orden de visita;
#    inicios   (R+1)  la ruta k es clientes[inicios[k]:inicios[k+1]];
#    dep_ruta  (R)    depósito de cada ruta;
#  más el costo del reto, los excesos sobre W_i y V_i, cuántos depósitos
#  abrió el decodificador fuera del vector y cuántos clientes (A) o rutas (B)
#  tuvo que forzar.
#
#  Numba es opcional (D07). Los números aleatorios se generan con NumPy y se
#  pasan a los núcleos, así que con y sin Numba los resultados son idénticos.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_decodificadores import EPS_EMPATE, corte_optimo, secuencias_desde_solucion
from clrp_estado import NUMBA_DISPONIBLE, datos_instancia, njit

# Códigos que usan los núcleos (Numba no maneja cadenas con comodidad).
METODO_A, METODO_B, METODO_C = 0, 1, 2
METODOS = {"A": METODO_A, "B": METODO_B, "C": METODO_C}
NOMBRE_METODO = {METODO_A: "A", METODO_B: "B"}
ASIG_ARREPENTIMIENTO, ASIG_MAYOR_CARGA = 0, 1
REGLAS_ASIGNACION = {"arrepentimiento": ASIG_ARREPENTIMIENTO, "mayor_carga": ASIG_MAYOR_CARGA}

_NUEVA = -2          # marca interna de "abrir una ruta nueva"
_ENORME = 1e300      # arrepentimiento de una ruta que no cabe en ningún depósito


# =============================================================================
# 1. DATOS AUXILIARES
# =============================================================================

def depositos_por_distancia(inst: Instancia) -> np.ndarray:
    """Matriz (n, m): para cada cliente, los depósitos de más cercano a más lejano.

    Se usa la distancia de salida D[depósito, cliente], igual que P02 y D11;
    a igual distancia gana el depósito de menor índice (orden estable).
    """
    clientes = np.arange(inst.m, inst.N)
    dist = inst.D[np.ix_(np.arange(inst.m), clientes)].T          # (n, m)
    return np.argsort(dist, axis=1, kind="stable").astype(np.int64)


def lambdas_estaticos(inst: Instancia) -> np.ndarray:
    """Pesos estáticos de la penalización (AG04): [lambda_W, lambda_V].

    lambda_V = max f_i + g + 2 * max d(depósito, cliente): cota del costo de
    llevar una ruta sobrante a un depósito nuevo. lambda_W = lambda_V / Q por
    unidad de demanda (un vehículo lleno de exceso cuesta como una ruta de
    más). Son valores por defecto; se pueden pasar otros al decodificador y se
    ajustarán con análisis de sensibilidad [B-H p. 32] si hace falta.
    """
    dmax = float(inst.D[:inst.m, inst.m:].max()) if inst.n else 0.0
    lam_v = float(inst.f.max()) + float(inst.g) + 2.0 * dmax
    return np.array([lam_v / inst.Q, lam_v], dtype=np.float64)


# =============================================================================
# 2. AUXILIAR COMÚN: CORTAR LAS SECUENCIAS DE CADA DEPÓSITO
# =============================================================================

@njit(cache=True)
def _cortar_depositos(sec_dep, ini_dep, I, out_ini, out_dep):
    """Corta con el corte óptimo (P04b) la secuencia de cada depósito.

    sec_dep: clientes agrupados por depósito; el depósito i ocupa
    sec_dep[ini_dep[i]:ini_dep[i+1]]. Escribe las rutas en out_ini/out_dep
    y devuelve (R, costo, exceso_V). El costo incluye f_i de los depósitos
    con clientes y distancia + g * rutas de cada uno.
    """
    f, V = I[2], I[4]
    m = f.shape[0]
    cortes = np.zeros(sec_dep.shape[0] + 1, dtype=np.int64)
    R = 0
    costo = 0.0
    exceso_V = 0
    out_ini[0] = 0
    for i in range(m):
        a, b = ini_dep[i], ini_dep[i + 1]
        if b == a:
            continue
        sec = sec_dep[a:b]
        r, dist, cst, exv, fase = corte_optimo(i, sec, V[i], I, cortes)
        costo += f[i] + cst
        exceso_V += exv
        for k in range(r):                       # rutas del depósito, en orden
            out_dep[R] = i
            out_ini[R + 1] = a + cortes[k + 1]
            R += 1
    return R, costo, exceso_V


# =============================================================================
# 3. DECODIFICADOR A: ASIGNACIÓN EN EL ORDEN DE LA GRAN RUTA (AG09)
# =============================================================================
#  Cada depósito guarda sus "vehículos" en orden de creación, con su carga.
#  Para el cliente c (en el orden de la gran ruta) se recorren los depósitos
#  de más cercano a más lejano; el primero que pueda recibirlo se queda con él:
#    1. el depósito está disponible y carga + q_c <= W_i;
#    2. c cabe en el último vehículo (siguiente ajuste), o se puede abrir otro
#       sin pasar de V_i, o cabe en un vehículo anterior del mismo depósito
#       (primer ajuste: el primero, en orden de creación, donde cabe
#       [Talbi p. 22]).
#  Si ningún depósito disponible puede, se abre el depósito cerrado más
#  cercano que pueda recibirlo, y si tampoco hay, se fuerza (exceso
#  penalizado): al disponible más cercano con espacio en W_i, o al disponible
#  más cercano.
#  La secuencia de cada depósito es la concatenación de sus vehículos en orden
#  de creación. Cada vehículo respeta Q y hay a lo sumo V_i, así que el corte
#  simple de esa secuencia usa a lo sumo V_i rutas (mismo argumento del
#  escalón 3 de P24) y el corte óptimo nunca excede V_i salvo por un forzado.
#  Con control_V = False se reproduce el decodificador literal del plan (solo
#  se mira W_i y la secuencia es la subsecuencia de la gran ruta); se conserva
#  únicamente para la comparación del informe (AG13).
# =============================================================================

@njit(cache=True)
def nucleo_a(bits, gran_ruta, dep_orden, I, control_V):
    q, f, W, V, Q = I[1], I[2], I[3], I[4], I[5]
    m = f.shape[0]
    n = gran_ruta.shape[0]
    disponible = bits.copy()
    carga_dep = np.zeros(m, dtype=np.int64)
    nveh = np.zeros(m, dtype=np.int64)              # vehículos de cada depósito
    ultimo = np.full(m, -1, dtype=np.int64)         # id del último vehículo
    carga_veh = np.zeros(n, dtype=np.int64)         # a lo sumo un vehículo por cliente
    dep_veh = np.zeros(n, dtype=np.int64)
    veh_de = np.empty(n, dtype=np.int64)            # vehículo del cliente en la posición t
    nv = 0
    abiertos_extra = 0
    forzados = 0
    for t in range(n):
        c = gran_ruta[t]
        qc = q[c]
        d_sel = -1
        v_sel = -1
        # Pasos 1 y 2: depósitos disponibles, del más cercano al más lejano.
        for k in range(m):
            d = dep_orden[c - m, k]
            if not disponible[d] or carga_dep[d] + qc > W[d]:
                continue
            if nveh[d] > 0 and carga_veh[ultimo[d]] + qc <= Q:      # siguiente ajuste
                d_sel, v_sel = d, ultimo[d]
                break
            if not control_V or nveh[d] < V[d]:                     # vehículo nuevo
                d_sel, v_sel = d, _NUEVA
                break
            for v in range(nv):                                     # primer ajuste
                if dep_veh[v] == d and carga_veh[v] + qc <= Q:
                    d_sel, v_sel = d, v
                    break
            if d_sel >= 0:
                break
        # Respaldo 1: abrir el depósito cerrado más cercano que pueda recibirlo.
        if d_sel < 0 and control_V:
            for k in range(m):
                d = dep_orden[c - m, k]
                if not disponible[d] and W[d] >= qc and V[d] >= 1:
                    disponible[d] = True
                    abiertos_extra += 1
                    d_sel, v_sel = d, _NUEVA
                    break
        # Respaldo 2: forzar (el exceso se penaliza).
        if d_sel < 0:
            forzados += 1
            for k in range(m):                                      # espacio en W_i
                d = dep_orden[c - m, k]
                if disponible[d] and carga_dep[d] + qc <= W[d]:
                    d_sel = d
                    break
            if d_sel < 0:
                for k in range(m):                                  # cualquiera disponible
                    d = dep_orden[c - m, k]
                    if disponible[d]:
                        d_sel = d
                        break
            if d_sel < 0:                                           # vector vacío
                d_sel = dep_orden[c - m, 0]
                disponible[d_sel] = True
                abiertos_extra += 1
            if nveh[d_sel] > 0 and carga_veh[ultimo[d_sel]] + qc <= Q:
                v_sel = ultimo[d_sel]
            else:
                v_sel = _NUEVA
        if v_sel == _NUEVA:
            v_sel = nv
            nv += 1
            dep_veh[v_sel] = d_sel
            nveh[d_sel] += 1
            ultimo[d_sel] = v_sel
        carga_veh[v_sel] += qc
        carga_dep[d_sel] += qc
        veh_de[t] = v_sel

    # Secuencias: clientes por vehículo (orden de la gran ruta) y luego por
    # depósito (vehículos en orden de creación). Dos ordenamientos por conteo.
    ini_veh = np.zeros(nv + 1, dtype=np.int64)
    for t in range(n):
        ini_veh[veh_de[t] + 1] += 1
    for v in range(nv):
        ini_veh[v + 1] += ini_veh[v]
    pos = ini_veh[:nv].copy()
    por_veh = np.empty(n, dtype=np.int64)
    for t in range(n):
        v = veh_de[t]
        por_veh[pos[v]] = gran_ruta[t]
        pos[v] += 1
    ini_dep = np.zeros(m + 1, dtype=np.int64)
    for v in range(nv):
        ini_dep[dep_veh[v] + 1] += ini_veh[v + 1] - ini_veh[v]
    for i in range(m):
        ini_dep[i + 1] += ini_dep[i]
    pos_dep = ini_dep[:m].copy()
    clientes = np.empty(n, dtype=np.int64)
    for v in range(nv):
        d = dep_veh[v]
        for p in range(ini_veh[v], ini_veh[v + 1]):
            clientes[pos_dep[d]] = por_veh[p]
            pos_dep[d] += 1

    inicios = np.zeros(n + 1, dtype=np.int64)
    dep_ruta = np.zeros(n, dtype=np.int64)
    R, costo, exceso_V = _cortar_depositos(clientes, ini_dep, I, inicios, dep_ruta)
    exceso_W = 0
    for i in range(m):
        if carga_dep[i] > W[i]:
            exceso_W += carga_dep[i] - W[i]
    return clientes, inicios, dep_ruta, R, costo, exceso_W, exceso_V, abiertos_extra, forzados


# =============================================================================
# 4. DECODIFICADOR B: PRIMERO RUTEAR, LUEGO ASIGNAR
# =============================================================================
#  Paso 1 (corte global). Programación dinámica sobre toda la gran ruta:
#      F(0) = 0,  F(b) = min_{a<b} F(a) + c(a, b),
#      c(a, b) = g + interna(a, b) + min_{i disponible} [d(i, s_{a+1}) + d(s_b, i)]
#  con carga del tramo <= Q. Es la misma recurrencia del corte óptimo (P15)
#  con el depósito más barato de cada tramo; desempates como P18.
#  Paso 2 (asignación). Cada ruta del paso 1 se asigna a un depósito
#  disponible con espacio en W_i y se empaca en uno de sus vehículos por
#  primer ajuste [Talbi p. 22]: el primer vehículo donde cabe, o uno nuevo si
#  quedan de los V_i. Así varias rutas cortas pueden compartir un vehículo
#  (el paso 1 no conoce V_i y suele cortar de más). Orden de asignación por
#  defecto: arrepentimiento (primero la ruta con mayor diferencia entre su
#  segundo y su primer mejor depósito); alternativa: ruta más cargada primero
#  al depósito más barato (análoga a FFD [Talbi p. 22]). Si una ruta no cabe
#  en ningún depósito disponible, se abre el depósito cerrado que minimice
#  f_i + costo de la ruta; si tampoco hay, se fuerza al disponible más barato
#  (exceso penalizado).
#  Paso 3 (recorte). La secuencia de cada depósito es la concatenación de sus
#  vehículos (en orden de creación; dentro de cada uno, las rutas en el orden
#  de la gran ruta) y se corta con el corte óptimo (P04b). Cada vehículo
#  respeta Q y hay a lo sumo V_i, así que el corte simple de esa secuencia
#  usa a lo sumo V_i rutas (argumento del escalón 3 de P24) y el corte óptimo
#  respeta V_i; además puede volver a separar lo que el paso 2 juntó.
#  Si el vector no tiene ningún depósito, B no aplica (R = -1).
# =============================================================================

@njit(cache=True)
def corte_global(disponible, gran_ruta, I, inicios):
    """Paso 1 de B. Escribe los inicios de las rutas y devuelve (R, valor F(n))."""
    D, q, Q, g = I[0], I[1], I[5], I[6]
    n = gran_ruta.shape[0]
    abiertos = np.flatnonzero(disponible)
    F = np.full(n + 1, np.inf)
    NR = np.zeros(n + 1, dtype=np.int64)
    P = np.zeros(n + 1, dtype=np.int64)
    F[0] = 0.0
    for a in range(n):
        if F[a] == np.inf:
            continue
        primero = gran_ruta[a]
        carga = 0
        interna = 0.0
        for b in range(a + 1, n + 1):
            c = gran_ruta[b - 1]
            carga += q[c]
            if carga > Q:
                break
            if b > a + 1:
                interna += D[gran_ruta[b - 2], c]
            extremos = np.inf
            for i in abiertos:                   # mejor depósito para este tramo
                v = D[i, primero] + D[c, i]
                if v < extremos:
                    extremos = v
            candidato = F[a] + g + interna + extremos
            rutas = NR[a] + 1
            if candidato < F[b] - EPS_EMPATE or \
                    (candidato <= F[b] + EPS_EMPATE and rutas < NR[b]):
                F[b] = candidato
                NR[b] = rutas
                P[b] = a
    R = NR[n]
    b = n
    for k in range(R, 0, -1):
        inicios[k] = b
        b = P[b]
    inicios[0] = 0
    return R, F[n]


@njit(cache=True)
def _cabe(i, carga, disponible, libre_W, max_hueco, nveh, V):
    """True si una ruta de esa carga cabe en el depósito i: está disponible,
    tiene espacio en W_i y cabe en alguno de sus vehículos (max_hueco[i] es el
    mayor espacio libre entre ellos) o queda un vehículo de los V_i. O(1)."""
    return disponible[i] and libre_W[i] >= carga and (max_hueco[i] >= carga or nveh[i] < V[i])


@njit(cache=True)
def _dos_mejores(r, carga_r, extremo, disponible, libre_W, max_hueco, nveh, V):
    """Mejor y segundo mejor depósito donde cabe la ruta r: (b1, d1, b2, d2)."""
    b1 = np.inf
    b2 = np.inf
    d1 = -1
    d2 = -1
    for i in range(disponible.shape[0]):
        if not _cabe(i, carga_r[r], disponible, libre_W, max_hueco, nveh, V):
            continue
        v = extremo[r, i]
        if v < b1:
            b2, d2, b1, d1 = b1, d1, v, i
        elif v < b2:
            b2, d2 = v, i
    return b1, d1, b2, d2


@njit(cache=True)
def nucleo_b(bits, gran_ruta, I, regla):
    D, q, f, W, V, Q = I[0], I[1], I[2], I[3], I[4], I[5]
    m = f.shape[0]
    n = gran_ruta.shape[0]
    clientes = np.empty(n, dtype=np.int64)
    inicios = np.zeros(n + 1, dtype=np.int64)
    dep_ruta = np.zeros(n, dtype=np.int64)
    if not np.any(bits):
        return clientes, inicios, dep_ruta, -1, np.inf, 0, 0, 0, 0
    disponible = bits.copy()
    # Paso 1.
    ini_r = np.zeros(n + 1, dtype=np.int64)
    R, _ = corte_global(disponible, gran_ruta, I, ini_r)
    # Costo de cada ruta en cada depósito (solo cambian las aristas con el
    # depósito) y su carga.
    extremo = np.empty((R, m))
    carga_r = np.zeros(R, dtype=np.int64)
    for r in range(R):
        a, b = ini_r[r], ini_r[r + 1]
        for p in range(a, b):
            carga_r[r] += q[gran_ruta[p]]
        for i in range(m):
            extremo[r, i] = D[i, gran_ruta[a]] + D[gran_ruta[b - 1], i]
    # Paso 2. Estado de los vehículos de cada depósito.
    libre_W = W.copy()
    nveh = np.zeros(m, dtype=np.int64)
    carga_veh = np.zeros((m, R + 1), dtype=np.int64)
    max_hueco = np.full(m, -1, dtype=np.int64)            # -1: aún sin vehículos
    asignada = np.full(R, -1, dtype=np.int64)
    veh_local = np.full(R, -1, dtype=np.int64)
    # Dos mejores depósitos de cada ruta (para el arrepentimiento).
    b1 = np.empty(R)
    b2 = np.empty(R)
    d1 = np.full(R, -1, dtype=np.int64)
    d2 = np.full(R, -1, dtype=np.int64)
    if regla == ASIG_ARREPENTIMIENTO:
        for r in range(R):
            b1[r], d1[r], b2[r], d2[r] = _dos_mejores(r, carga_r, extremo, disponible, libre_W,
                                                      max_hueco, nveh, V)
    orden = np.argsort(-carga_r, kind="mergesort")          # regla de mayor carga
    abiertos_extra = 0
    forzados = 0
    for k in range(R):
        r = -1
        d = -1
        if regla == ASIG_MAYOR_CARGA:
            r = orden[k]
            mejor = np.inf
            for i in range(m):
                if extremo[r, i] < mejor and \
                        _cabe(i, carga_r[r], disponible, libre_W, max_hueco, nveh, V):
                    mejor = extremo[r, i]
                    d = i
        else:
            mejor_arr = -1.0
            for rr in range(R):
                if asignada[rr] >= 0:
                    continue
                if d1[rr] < 0:
                    arr = 2.0 * _ENORME                      # no cabe en ninguno: primero
                elif d2[rr] < 0:
                    arr = _ENORME                            # un solo depósito posible
                else:
                    arr = b2[rr] - b1[rr]
                if arr > mejor_arr:
                    mejor_arr = arr
                    r = rr
            d = d1[r]
        abrio = False
        if d < 0:                                            # abrir un depósito cerrado
            mejor = np.inf
            for i in range(m):
                if not disponible[i] and W[i] >= carga_r[r] and V[i] >= 1 \
                        and f[i] + extremo[r, i] < mejor:
                    mejor = f[i] + extremo[r, i]
                    d = i
            if d >= 0:
                disponible[d] = True
                abiertos_extra += 1
                abrio = True
        if d < 0:                                            # forzar (exceso penalizado)
            forzados += 1
            mejor = np.inf
            for i in range(m):
                if disponible[i] and extremo[r, i] < mejor:
                    mejor = extremo[r, i]
                    d = i
        # Primer ajuste dentro del depósito: el primer vehículo donde cabe; si
        # no cabe en ninguno, uno nuevo (si se forzó, puede pasar de V_i).
        kv = nveh[d]
        for kk in range(nveh[d]):
            if carga_veh[d, kk] + carga_r[r] <= Q:
                kv = kk
                break
        if kv == nveh[d]:
            nveh[d] += 1
        carga_veh[d, kv] += carga_r[r]
        libre_W[d] -= carga_r[r]
        asignada[r] = d
        veh_local[r] = kv
        max_hueco[d] = -1
        for kk in range(nveh[d]):
            if Q - carga_veh[d, kk] > max_hueco[d]:
                max_hueco[d] = Q - carga_veh[d, kk]
        if regla == ASIG_ARREPENTIMIENTO:
            # Solo cambió el espacio del depósito d (o apareció uno nuevo si se
            # abrió). Una ruta se recalcula si d era su mejor o su segundo
            # mejor depósito y ya no cabe en él; las demás conservan sus dos
            # mejores, porque los costos de cada ruta no cambian.
            for rr in range(R):
                if asignada[rr] >= 0:
                    continue
                if abrio or ((d1[rr] == d or d2[rr] == d) and
                             not _cabe(d, carga_r[rr], disponible, libre_W, max_hueco, nveh, V)):
                    b1[rr], d1[rr], b2[rr], d2[rr] = _dos_mejores(rr, carga_r, extremo, disponible,
                                                                  libre_W, max_hueco, nveh, V)
    # Paso 3: secuencia de cada depósito = sus vehículos en orden de creación,
    # cada uno con sus rutas en el orden de la gran ruta; luego el recorte.
    ini_dep = np.zeros(m + 1, dtype=np.int64)
    for r in range(R):
        ini_dep[asignada[r] + 1] += ini_r[r + 1] - ini_r[r]
    for i in range(m):
        ini_dep[i + 1] += ini_dep[i]
    pos = ini_dep[:m].copy()
    for i in range(m):
        for kv in range(nveh[i]):
            for r in range(R):
                if asignada[r] == i and veh_local[r] == kv:
                    for p in range(ini_r[r], ini_r[r + 1]):
                        clientes[pos[i]] = gran_ruta[p]
                        pos[i] += 1
    R2, costo, exceso_V = _cortar_depositos(clientes, ini_dep, I, inicios, dep_ruta)
    exceso_W = 0
    for i in range(m):
        if libre_W[i] < 0:
            exceso_W -= libre_W[i]
    return clientes, inicios, dep_ruta, R2, costo, exceso_W, exceso_V, abiertos_extra, forzados


# =============================================================================
# 5. DECODIFICADOR C: EL MEJOR DE A Y B
# =============================================================================

@njit(cache=True)
def _valor(costo, exceso_W, exceso_V, lambdas):
    """Valor penalizado = costo + lambda_W * exceso_W + lambda_V * exceso_V."""
    return costo + lambdas[0] * exceso_W + lambdas[1] * exceso_V


@njit(cache=True)
def nucleo_c(bits, gran_ruta, dep_orden, I, lambdas, regla):
    """Decodifica con A y con B y devuelve la mejor, más el método ganador.

    Criterio: la factible gana a la infactible; entre dos del mismo tipo, la
    de menor valor penalizado; si empatan, A (el decodificador del plan).
    """
    ra = nucleo_a(bits, gran_ruta, dep_orden, I, True)
    rb = nucleo_b(bits, gran_ruta, I, regla)
    if rb[3] < 0:                                   # B no aplica (vector vacío)
        return ra, METODO_A
    fact_a = ra[5] == 0 and ra[6] == 0
    fact_b = rb[5] == 0 and rb[6] == 0
    if fact_a != fact_b:
        return (ra, METODO_A) if fact_a else (rb, METODO_B)
    va = _valor(ra[4], ra[5], ra[6], lambdas)
    vb = _valor(rb[4], rb[5], rb[6], lambdas)
    if vb < va - EPS_EMPATE:
        return rb, METODO_B
    return ra, METODO_A


# =============================================================================
# 6. ENVOLTORIO EN PYTHON
# =============================================================================

class DecodificacionAG(NamedTuple):
    """Resultado de decodificar un cromosoma."""
    metodo: str              # decodificador pedido: "A", "B" o "C"
    ganador: str             # el que produjo la solución ("A" o "B")
    costo: float             # costo del reto
    valor: float             # costo + penalización estática
    exceso_W: int
    exceso_V: int
    abiertos_extra: int      # depósitos abiertos por el decodificador fuera del vector
    forzados: int            # clientes (A) o rutas (B) asignados con exceso
    clientes: np.ndarray     # ver encabezado del módulo
    inicios: np.ndarray
    dep_ruta: np.ndarray

    @property
    def factible(self) -> bool:
        return self.exceso_W == 0 and self.exceso_V == 0

    @property
    def num_rutas(self) -> int:
        return int(self.dep_ruta.shape[0])

    def depositos_usados(self, m: int) -> np.ndarray:
        """Vector binario de los depósitos con rutas (el fenotipo)."""
        usados = np.zeros(m, dtype=np.bool_)
        usados[self.dep_ruta] = True
        return usados

    def rutas(self) -> list[tuple[int, list[int]]]:
        return [(int(self.dep_ruta[k]), self.clientes[self.inicios[k]:self.inicios[k + 1]].tolist())
                for k in range(self.num_rutas)]

    def a_solucion(self, inst: Instancia) -> Solucion:
        return Solucion.desde_listas(inst, self.rutas())


class DecodificadorAG:
    """Prepara los datos de una instancia y decodifica cromosomas.

    lambdas: pesos [lambda_W, lambda_V]; por defecto lambdas_estaticos(inst).
    regla:   asignación de rutas de B, "arrepentimiento" o "mayor_carga".
    """

    def __init__(self, inst: Instancia, lambdas=None, regla: str = "arrepentimiento"):
        if regla not in REGLAS_ASIGNACION:
            raise ValueError(f"regla desconocida {regla!r}; usa {sorted(REGLAS_ASIGNACION)}")
        grandes = np.flatnonzero(inst.q[inst.m:] > inst.Q) + inst.m
        if grandes.size:
            raise ValueError(f"clientes con demanda mayor que Q: {grandes.tolist()[:10]}")
        self.inst = inst
        self.I = datos_instancia(inst)
        self.dep_orden = depositos_por_distancia(inst)
        self.lambdas = np.asarray(lambdas if lambdas is not None else lambdas_estaticos(inst),
                                  dtype=np.float64)
        self.regla = REGLAS_ASIGNACION[regla]

    def validar(self, bits, gran_ruta) -> tuple[np.ndarray, np.ndarray]:
        """Comprueba el cromosoma: m bits y una permutación de todos los clientes."""
        inst = self.inst
        bits = np.asarray(bits, dtype=np.bool_).reshape(-1)
        gr = np.asarray(gran_ruta, dtype=np.int64).reshape(-1)
        if bits.size != inst.m:
            raise ValueError(f"el vector de depósitos tiene {bits.size} posiciones y hay {inst.m}")
        if gr.size != inst.n or not np.array_equal(np.sort(gr), np.arange(inst.m, inst.N)):
            raise ValueError("la gran ruta debe ser una permutación de todos los clientes")
        return bits, gr

    def decodificar(self, bits, gran_ruta, metodo: str = "C", validar: bool = True,
                    control_V: bool = True) -> DecodificacionAG:
        """Decodifica el cromosoma (bits, gran_ruta) con el método pedido.

        control_V=False solo tiene sentido con el método A: reproduce el
        decodificador literal del plan (comparación del informe, AG13).
        """
        if metodo not in METODOS:
            raise ValueError(f"método desconocido {metodo!r}; usa {sorted(METODOS)}")
        if validar:
            bits, gran_ruta = self.validar(bits, gran_ruta)
        if metodo == "A":
            res, gan = nucleo_a(bits, gran_ruta, self.dep_orden, self.I, control_V), METODO_A
        elif metodo == "B":
            res, gan = nucleo_b(bits, gran_ruta, self.I, self.regla), METODO_B
            if res[3] < 0:
                raise ValueError("el decodificador B necesita al menos un depósito en el vector")
        else:
            res, gan = nucleo_c(bits, gran_ruta, self.dep_orden, self.I, self.lambdas, self.regla)
        clientes, inicios, dep_ruta, R, costo, ew, ev, extra, forz = res
        R = int(R)
        return DecodificacionAG(metodo, NOMBRE_METODO[int(gan)], float(costo),
                                float(_valor(costo, ew, ev, self.lambdas)), int(ew), int(ev),
                                int(extra), int(forz), clientes, inicios[:R + 1].copy(),
                                dep_ruta[:R].copy())


# =============================================================================
# 7. CODIFICACIÓN Y CROMOSOMAS INICIALES
# =============================================================================

def codificar(sol: Solucion) -> tuple[np.ndarray, np.ndarray]:
    """Cromosoma de una solución: depósitos con rutas y rutas concatenadas.

    La gran ruta agrupa las rutas por depósito (de menor a mayor índice), cada
    una en su orden de visita. La usan la siembra con la constructiva y la
    versión memética lamarckiana [Talbi p. 390].
    """
    inst = sol.inst
    secuencias = secuencias_desde_solucion(sol)
    bits = np.zeros(inst.m, dtype=np.bool_)
    bits[list(secuencias)] = True
    gran_ruta = np.array([c for d in sorted(secuencias) for c in secuencias[d]], dtype=np.int64)
    return bits, gran_ruta


def depositos_aleatorios(inst: Instancia, rng: np.random.Generator,
                         margen: float = 0.10) -> np.ndarray:
    """Vector de depósitos sesgado por costo: P01 aleatorizado (AG06).

    P01 abre en orden de f_i / W_i hasta que la capacidad efectiva cubre
    (1 + margen) veces la demanda. Aquí, en lugar de seguir ese orden, cada
    depósito siguiente se sortea entre los que faltan con probabilidad
    proporcional a W_i / f_i: es un voraz aleatorizado, que da diversidad a la
    población [Talbi p. 391].
    """
    cap = np.minimum(inst.W, inst.V * inst.Q).astype(np.float64)    # P21
    peso = inst.W / np.maximum(inst.f, 1e-9)
    faltan = list(range(inst.m))
    bits = np.zeros(inst.m, dtype=np.bool_)
    cubierta, meta = 0.0, (1.0 + margen) * inst.demanda_total
    while faltan and cubierta < meta:
        p = peso[faltan] / peso[faltan].sum()
        d = faltan.pop(int(rng.choice(len(faltan), p=p)))
        bits[d] = True
        cubierta += cap[d]
    return bits


@njit(cache=True)
def _vmc_aleatorio(D, vecinos, m, inicio, azar, r):
    """Vecino más cercano aleatorizado sobre todos los clientes.

    Desde 'inicio', en cada paso se elige al azar (con azar[t] en [0, 1))
    entre los r clientes no visitados más cercanos de la lista de vecinos. Si
    todos los vecinos ya se visitaron, se buscan los r más cercanos entre
    todos los clientes no visitados.
    """
    N = D.shape[0]
    n = N - m
    visitado = np.zeros(N, dtype=np.bool_)
    ruta = np.empty(n, dtype=np.int64)
    cand = np.empty(r, dtype=np.int64)
    dist_cand = np.empty(r)
    actual = inicio
    visitado[actual] = True
    ruta[0] = actual
    for t in range(1, n):
        k = 0
        for v in vecinos[actual]:
            if not visitado[v]:
                cand[k] = v
                k += 1
                if k == r:
                    break
        if k == 0:                                   # vecinos agotados: buscar en todos
            for v in range(m, N):
                if visitado[v]:
                    continue
                dv = D[actual, v]
                if k < r:                            # insertar ordenado (r es pequeño)
                    p = k
                    k += 1
                elif dv < dist_cand[r - 1]:
                    p = r - 1
                else:
                    continue
                while p > 0 and dist_cand[p - 1] > dv:
                    cand[p] = cand[p - 1]
                    dist_cand[p] = dist_cand[p - 1]
                    p -= 1
                cand[p] = v
                dist_cand[p] = dv
        actual = cand[int(azar[t] * k)]
        visitado[actual] = True
        ruta[t] = actual
    return ruta


def gran_ruta_vmc_aleatoria(inst: Instancia, vecinos: np.ndarray, rng: np.random.Generator,
                            r: int = 3) -> np.ndarray:
    """Gran ruta inicial por vecino más cercano aleatorizado (AG06, Talbi p. 391)."""
    inicio = int(rng.integers(inst.m, inst.N))
    azar = rng.random(inst.n)
    return _vmc_aleatorio(inst.D, vecinos, inst.m, inicio, azar, int(r))


def gran_ruta_aleatoria(inst: Instancia, rng: np.random.Generator) -> np.ndarray:
    """Permutación al azar de los clientes (solo como comparador de AG06)."""
    return rng.permutation(np.arange(inst.m, inst.N, dtype=np.int64))


__all__ = [
    "ASIG_ARREPENTIMIENTO", "ASIG_MAYOR_CARGA", "DecodificacionAG", "DecodificadorAG",
    "METODOS", "METODO_A", "METODO_B", "METODO_C", "NUMBA_DISPONIBLE", "REGLAS_ASIGNACION",
    "codificar", "corte_global", "depositos_aleatorios", "depositos_por_distancia",
    "gran_ruta_aleatoria", "gran_ruta_vmc_aleatoria", "lambdas_estaticos", "nucleo_a",
    "nucleo_b", "nucleo_c",
]
