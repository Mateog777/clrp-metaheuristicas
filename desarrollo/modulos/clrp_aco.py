# =============================================================================
#  clrp_aco.py — ETAPA 4: colonia de hormigas MAX-MIN (MMAS) para el CLRP
#
#  Estructura (esqueleto ACO de Dorigo y Stützle, Handbook 2010, cap. 8, Fig. 4;
#  plantilla de Talbi, Alg. 3.12, p. 241):
#      inicializar la feromona en tau_max                    [HB p. 263]
#      mientras no se cumpla el criterio de parada:
#          cada hormiga construye una solución factible       (preservación)
#          [opcional] búsqueda local a la mejor de la iteración (acción del demonio)
#          evaporar y depositar con la mejor de la iteración  (MMAS)
#          acotar la feromona en [tau_min, tau_max]
#      devolver la mejor solución encontrada
#
#  Construcción de una hormiga (tres tipos de componentes de solución, cada uno
#  con su feromona; modelo general de feromona sobre la instanciación de
#  variables de decisión, Dorigo y Stützle 2010, §3.1, y B-H pp. 94-99):
#    1. Depósitos: una variable binaria por depósito con feromona en cada valor
#       (abrir / no abrir) [B-H pp. 94-99]. Si la capacidad abierta no cubre la
#       demanda con un margen, se agregan depósitos por ruleta con
#       tau * capacidad / costo, como las hormigas del cubrimiento de conjuntos
#       agregan subconjuntos hasta cubrir con eta = d_i / c_i [HB 2003
#       pp. 266-268; Dorigo y Stützle 2010, §5.2].
#    2. Asignación: cada cliente, del más lejano al más cercano a los depósitos
#       abiertos (P22), elige un depósito con capacidad libre con la regla de
#       transición del Ant System (ec. 9.1) sobre los pares cliente-depósito,
#       como en el problema de asignación generalizada [HB 2003 pp. 265-266]:
#       el vecindario factible son los depósitos con capacidad suficiente.
#    3. Secuencia de cada depósito: desde el depósito, la hormiga elige el
#       siguiente cliente con la ec. 9.1 entre sus 25 vecinos más cercanos
#       (listas de candidatos [HB 2003 pp. 275-276]); solo si ninguno es
#       factible mira al resto de sus clientes. Un cliente es factible si
#       mantiene r_min <= V_i (lema P14: entonces existe un corte con a lo sumo
#       V_i rutas). La secuencia se corta en rutas con el corte óptimo P04b.
#
#  Manejo de restricciones: PRESERVACIÓN [Talbi p. 53]. Las restricciones se
#  imponen como duras en la política de construcción [HB 2003 pp. 256-257;
#  Dorigo y Stützle 2010, §3.2]: en cada paso solo entran componentes que
#  conservan la factibilidad (Q, W_i y V_i), así que nunca se genera ni se
#  evalúa una solución infactible. Si un cliente queda sin lugar (callejón
#  sin salida por el empaque de V_i), la hormiga aplica respaldos que también
#  conservan la factibilidad, en este orden (regla propia, ACO04):
#    a) otro depósito abierto que lo reciba al final de su secuencia;
#    b) una ruta (del corte simple) con holgura, dentro de su secuencia;
#    c) reempacar con FFD el depósito más cercano con espacio en W_i
#       (escalón 3 de P24; FFD en Talbi p. 22);
#    d) abrir un depósito cerrado.
#
#  MMAS [HB 2003 p. 263; Dorigo y Stützle 2010, §4.2.2]: solo deposita la
#  mejor hormiga de la iteración; la feromona se acota en [tau_min, tau_max] y
#  se inicializa en tau_max. Valores (ACO02, por revisar): tau_max = 1/(rho C*)
#  es el punto fijo de tau <- (1 - rho) tau + 1/C* (ec. 9.2 con una sola
#  hormiga que deposita siempre la misma arista); tau_min = tau_max / (2n) es
#  un valor propio. C* es el costo de la mejor solución encontrada (al inicio,
#  el de la constructiva).
#
#  Parada (AG03): tiempo máximo o número máximo de iteraciones, el que llegue
#  primero; cada corrida registra las iteraciones y las llamadas al VND, así
#  que con la misma semilla y esos topes se reproduce idéntica.
#  Reproducibilidad (AG15): los números aleatorios de cada hormiga se generan
#  con NumPy y se pasan al núcleo; mismos resultados con y sin Numba.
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
from clrp_decodificadores import corte_optimo
from clrp_estado import Estado, datos_instancia, listas_vecinos, njit
from clrp_vnd import vnd

EPS_MEJORA = 1e-6     # una mejora cuenta si baja más de esto (D12)
EPS_DIST = 0.05       # distancia mínima en eta = 1/d (dos nodos pueden coincidir)

# Códigos de los respaldos de preservación, para el registro.
RESPALDOS = ("final_secuencia", "ruta_con_holgura", "ffd", "apertura")


@dataclass
class ParametrosACO:
    """Parámetros del MMAS. Los de la malla de la etapa 7 son hormigas,
    (alpha, beta) y rho; el resto queda fijo."""
    hormigas: int = 20               # Talbi p. 247: [10, 50]
    alpha: float = 1.0               # peso de la feromona (ec. 9.1)
    beta: float = 2.0                # peso de la heurística eta = 1/d (ec. 9.1)
    rho: float = 0.05                # evaporación; Talbi p. 247: [0,01; 0,2]
    rho_depositos: float | None = None  # prueba de R3 (b): evaporación propia de los depósitos; None = rho
    razon_tau: float | None = None   # tau_max / tau_min; None = 2n (ACO02, por revisar)
    margen: float = 0.10             # cobertura de la demanda al elegir depósitos (P21)
    busqueda_local: str = "no"       # "no" | "mejor_iteracion" | "si_mejora" | "cada_k" (ACO05)
    k_busqueda: int = 10             # con "cada_k": VND a la mejor de la iteración cada k iteraciones
    tiempo_max: float = 60.0         # segundos (AG03)
    max_iteraciones: int = 10 ** 9   # (AG03)
    max_llamadas_vnd: int = 10 ** 9  # tope de llamadas al VND, para reproducir (AG03)
    k_vecinos: int = 25              # listas de candidatos (D11)


@dataclass
class ResultadoACO:
    """Lo que devuelve una corrida, para tablas, figuras y verificación."""
    solucion: Solucion
    costo: float
    semilla: int
    iteraciones: int                 # completadas (para reproducir, AG03)
    hormigas_construidas: int
    tiempo: float
    tiempo_mejor: float
    iteracion_mejor: int
    costo_constructiva: float
    vnd_llamadas: int = 0
    vnd_tiempo: float = 0.0
    respaldos: dict = field(default_factory=dict)   # veces que se usó cada respaldo
    hormigas_con_respaldo: int = 0
    hormigas_fallidas: int = 0       # debe ser 0 (preservación)
    traza: list[dict] = field(default_factory=list)
    parametros: dict = field(default_factory=dict)


# =============================================================================
# 1. NÚCLEOS COMPILADOS
# =============================================================================

@njit(cache=True)
def ruleta(w, k, u):
    """Índice t en [0, k) con probabilidad w[t] / suma(w[:k]); u ~ U[0, 1).
    Selección por probabilidad acumulada [B-H pp. 98-99]."""
    total = 0.0
    for t in range(k):
        total += w[t]
    x = u * total
    acumulado = 0.0
    for t in range(k):
        acumulado += w[t]
        if x < acumulado:
            return t
    return k - 1


@njit(cache=True)
def elegir_depositos(tau1, tau0, eta_dep, cap, demanda, margen, azar, pos):
    """Paso 1 de la construcción: qué depósitos abre la hormiga.

    1a. Cada depósito es una variable binaria con feromona tau1 (abrir) y tau0
        (no abrir); se abre con probabilidad tau1 / (tau1 + tau0) [B-H pp. 94-99].
    1b. Si la capacidad efectiva abierta no cubre (1 + margen) * demanda, se
        agregan depósitos cerrados por ruleta con peso tau1 * cap / f, como el
        cubrimiento de conjuntos con eta = d_i / c_i [HB 2003 pp. 266-268].
    """
    m = tau1.shape[0]
    abierto = np.zeros(m, dtype=np.bool_)
    total = 0.0
    for i in range(m):                                   # 1a
        if azar[pos] < tau1[i] / (tau1[i] + tau0[i]):
            abierto[i] = True
            total += cap[i]
        pos += 1
    w = np.empty(m)
    idx = np.empty(m, dtype=np.int64)
    while total < (1.0 + margen) * demanda:              # 1b
        k = 0
        for i in range(m):
            if not abierto[i]:
                w[k] = tau1[i] * eta_dep[i]
                idx[k] = i
                k += 1
        if k == 0:
            break                                        # ya están todos abiertos
        t = ruleta(w, k, azar[pos])
        pos += 1
        abierto[idx[t]] = True
        total += cap[idx[t]]
    return abierto, pos


@njit(cache=True)
def _cabe_al_final(lc, r, qj, Q, Vi):
    """¿Se puede agregar un cliente de demanda qj al final de una secuencia cuyo
    corte simple tiene r rutas y carga lc en la última? (lema P14)."""
    return (r > 0 and lc + qj <= Q) or r < Vi


@njit(cache=True)
def reempacar_ffd(buf, lon, i, j, q, Q, Vi):
    """Respaldo (c), escalón 3 de P24: agrega j a la secuencia del depósito i y
    la reempaca con FFD en a lo sumo Vi vehículos [Talbi p. 22]. Dentro de
    cada vehículo se conserva el orden que traía la secuencia. Devuelve True y
    reescribe buf[i] si cabe; si no, False y no cambia nada."""
    L = lon[i] + 1
    sec = np.empty(L, dtype=np.int64)
    for p in range(L - 1):
        sec[p] = buf[i, p]
    sec[L - 1] = j
    menos_q = np.empty(L)
    for p in range(L):
        menos_q[p] = -q[sec[p]]
    orden = np.argsort(menos_q, kind="mergesort")       # mayor demanda primero, estable
    vehiculo = np.empty(L, dtype=np.int64)
    carga = np.zeros(Vi, dtype=np.int64)
    nv = 0
    for t in range(L):
        p = orden[t]
        x = sec[p]
        puesto = False
        for b in range(nv):                              # primer ajuste
            if carga[b] + q[x] <= Q:
                carga[b] += q[x]
                vehiculo[p] = b
                puesto = True
                break
        if not puesto:
            if nv == Vi:
                return False
            carga[nv] = q[x]
            vehiculo[p] = nv
            nv += 1
    k = 0
    for b in range(nv):                                  # vehículos concatenados
        for p in range(L):
            if vehiculo[p] == b:
                buf[i, k] = sec[p]
                k += 1
    lon[i] = L
    return True


@njit(cache=True)
def construir_hormiga(abierto, I, NN, w_e, w_fuera, ETA_B, w_a, tau1, eta_dep, azar, pos):
    """Pasos 2 y 3 de la construcción (asignación, secuencias y corte P04b).

    Entradas: depósitos abiertos del paso 1 (se modifica si hay aperturas),
    datos I, listas de candidatos NN (N, K), pesos tau^alpha * eta^beta ya
    calculados para la iteración [HB 2003 p. 274]: w_e (aristas a vecinos),
    w_fuera (factor tau^alpha de las aristas que no están en las listas),
    ETA_B = eta^beta completa y w_a (m, n) de los pares depósito-cliente.
    Devuelve (clientes, inicios, dep_ruta, R, conteo de respaldos, falla, pos).
    """
    D, q, f, W, V, Q, g = I
    m = f.shape[0]
    N = D.shape[0]
    n = N - m
    K = NN.shape[1]
    respaldos = np.zeros(4, dtype=np.int64)
    vacio_i = np.empty(0, dtype=np.int64)
    cap = np.empty(m, dtype=np.int64)                    # capacidad efectiva (P21)
    for i in range(m):
        cap[i] = min(W[i], V[i] * Q)
    w = np.empty(m)
    idx = np.empty(m, dtype=np.int64)

    # ---- Paso 2: asignación (problema de asignación generalizada) ----------
    # 2a. Orden: del cliente más lejano a su depósito abierto más cercano al
    #     más cercano (P22: los difíciles primero).
    lejania = np.empty(n)
    for t in range(n):
        j = m + t
        cerca = 1e300
        for i in range(m):
            if abierto[i] and D[i, j] < cerca:
                cerca = D[i, j]
        lejania[t] = -cerca
    orden = np.argsort(lejania, kind="mergesort") + m
    asig = np.full(N, -1, dtype=np.int64)
    carga = np.zeros(m, dtype=np.int64)
    for t in range(n):
        j = orden[t]
        while True:
            # 2b. Vecindario factible: depósitos abiertos con capacidad libre.
            k = 0
            for i in range(m):
                if abierto[i] and carga[i] + q[j] <= cap[i]:
                    w[k] = w_a[i, j - m]
                    idx[k] = i
                    k += 1
            if k > 0:
                break
            # 2c. Ninguno puede: abrir un depósito cerrado que pueda recibirlo
            #     (ruleta con tau * cap / f * eta^beta; preservación).
            kk = 0
            for i in range(m):
                if not abierto[i] and q[j] <= cap[i]:
                    w[kk] = tau1[i] * eta_dep[i] * ETA_B[i, j]
                    idx[kk] = i
                    kk += 1
            if kk == 0:
                return vacio_i, np.zeros(1, np.int64), vacio_i, 0, respaldos, True, pos
            s = ruleta(w, kk, azar[pos])
            pos += 1
            abierto[idx[s]] = True
            respaldos[3] += 1
        # 2d. Regla de transición (ec. 9.1) sobre los depósitos factibles.
        s = ruleta(w, k, azar[pos])
        pos += 1
        asig[j] = idx[s]
        carga[idx[s]] += q[j]

    # ---- Paso 3: secuencia de cada depósito con r_min <= V_i ----------------
    visitado = np.zeros(N, dtype=np.bool_)
    buf = np.empty((m, n), dtype=np.int64)               # secuencia de cada depósito
    lon = np.zeros(m, dtype=np.int64)
    lc_d = np.zeros(m, dtype=np.int64)                   # carga de la última ruta del corte simple
    r_d = np.zeros(m, dtype=np.int64)                    # rutas del corte simple (r_min)
    lista = np.empty(n, dtype=np.int64)                  # clientes pendientes del depósito
    pos_lista = np.full(N, -1, dtype=np.int64)
    candw = np.empty(n + 1)
    candj = np.empty(n + 1, dtype=np.int64)
    pendientes = np.empty(n, dtype=np.int64)
    npend = 0
    for i in range(m):
        L = 0
        for j in range(m, N):
            if asig[j] == i:
                lista[L] = j
                pos_lista[j] = L
                L += 1
        if L == 0:
            continue
        resto = 0                                        # demanda que falta secuenciar
        for t in range(L):
            resto += q[lista[t]]
        actual = i
        lc = 0
        r = 0
        while L > 0:
            # Holgura: capacidad que queda en V_i vehículos menos la demanda que
            # falta. Abrir otra ruta desperdicia Q - lc; solo se permite si la
            # holgura lo cubre (si no, el resto ya no cabría).
            holgura = ((Q - lc) if r > 0 else 0) + (V[i] - r) * Q - resto
            desperdicio = (Q - lc) if r > 0 else 0
            nueva_ok = r < V[i] and holgura >= desperdicio
            # 3a. Candidatos: vecinos del nodo actual que pertenecen al depósito,
            #     no visitados y factibles.
            k = 0
            for t in range(K):
                b = NN[actual, t]
                if asig[b] == i and not visitado[b]:
                    if (r > 0 and lc + q[b] <= Q) or nueva_ok:
                        candw[k] = w_e[actual, t]
                        candj[k] = b
                        k += 1
            # 3b. Si ningún vecino sirve, el resto de los clientes del depósito
            #     [HB 2003 pp. 275-276].
            if k == 0:
                for t in range(L):
                    b = lista[t]
                    if (r > 0 and lc + q[b] <= Q) or nueva_ok:
                        candw[k] = w_fuera * ETA_B[actual, b]
                        candj[k] = b
                        k += 1
            if k == 0:
                break                                    # callejón sin salida: a respaldos
            # 3c. Regla de transición (ec. 9.1).
            s = ruleta(candw, k, azar[pos])
            pos += 1
            b = candj[s]
            if r > 0 and lc + q[b] <= Q:                 # sigue en la ruta del corte simple
                lc += q[b]
            else:                                        # empieza otra
                r += 1
                lc = q[b]
            resto -= q[b]
            visitado[b] = True
            buf[i, lon[i]] = b
            lon[i] += 1
            p = pos_lista[b]                             # quitar b de la lista en O(1)
            ultimo = lista[L - 1]
            lista[p] = ultimo
            pos_lista[ultimo] = p
            L -= 1
            actual = b
        lc_d[i] = lc
        r_d[i] = r
        for t in range(L):                               # los que no entraron
            pendientes[npend] = lista[t]
            npend += 1
            carga[i] -= q[lista[t]]
            asig[lista[t]] = -1

    # ---- Respaldos de preservación para los pendientes (ACO04) -------------
    probado = np.zeros(m, dtype=np.bool_)
    for t in range(npend):
        j = pendientes[t]
        modo = -1                                        # 0 final, 1 dentro de ruta, 2 FFD
        donde = -1
        elegido = -1
        while elegido < 0:
            # a) Depósito abierto más cercano que lo reciba al final de su secuencia.
            mejor = 1e300
            for i in range(m):
                if abierto[i] and carga[i] + q[j] <= W[i] and _cabe_al_final(lc_d[i], r_d[i], q[j], Q, V[i]):
                    if D[i, j] < mejor:
                        mejor = D[i, j]
                        elegido = i
            if elegido >= 0:
                modo = 0
                break
            # b) Dentro de una ruta del corte simple con holgura (no cambia r).
            for i in range(m):
                if abierto[i] and carga[i] + q[j] <= W[i] and D[i, j] < mejor:
                    cg = 0
                    for p in range(lon[i]):
                        x = buf[i, p]
                        if cg + q[x] > Q:                # termina una ruta en p
                            if cg + q[j] <= Q:
                                mejor = D[i, j]
                                elegido = i
                                donde = p
                                break
                            cg = 0
                        cg += q[x]
            if elegido >= 0:
                modo = 1
                break
            # c) Reempacar con FFD el depósito abierto más cercano con espacio en W.
            for intento in range(m):
                mejor = 1e300
                cand = -1
                for i in range(m):
                    if abierto[i] and not probado[i] and carga[i] + q[j] <= W[i] and D[i, j] < mejor:
                        mejor = D[i, j]
                        cand = i
                if cand < 0:
                    break
                probado[cand] = True
                if reempacar_ffd(buf, lon, cand, j, q, Q, V[cand]):
                    elegido = cand
                    break
            for i in range(m):
                probado[i] = False
            if elegido >= 0:
                modo = 2
                break
            # d) Abrir un depósito cerrado que pueda recibirlo y reintentar.
            kk = 0
            for i in range(m):
                if not abierto[i] and q[j] <= W[i]:
                    w[kk] = tau1[i] * eta_dep[i] * ETA_B[i, j]
                    idx[kk] = i
                    kk += 1
            if kk == 0:
                return vacio_i, np.zeros(1, np.int64), vacio_i, 0, respaldos, True, pos
            s = ruleta(w, kk, azar[pos])
            pos += 1
            abierto[idx[s]] = True
            respaldos[3] += 1
        i = elegido
        respaldos[modo] += 1
        if modo == 0:
            buf[i, lon[i]] = j
            lon[i] += 1
            if r_d[i] > 0 and lc_d[i] + q[j] <= Q:
                lc_d[i] += q[j]
            else:
                r_d[i] += 1
                lc_d[i] = q[j]
        else:
            if modo == 1:                                # insertar en la posición donde
                for p in range(lon[i], donde, -1):
                    buf[i, p] = buf[i, p - 1]
                buf[i, donde] = j
                lon[i] += 1
            # recalcular el corte simple del depósito (modos 1 y 2)
            cg = 0
            rr = 0
            for p in range(lon[i]):
                x = buf[i, p]
                if rr == 0 or cg + q[x] > Q:
                    rr += 1
                    cg = 0
                cg += q[x]
            r_d[i] = rr
            lc_d[i] = cg
        carga[i] += q[j]
        asig[j] = i

    # ---- Corte óptimo P04b de cada secuencia --------------------------------
    sec = np.empty(n, dtype=np.int64)
    ini = np.zeros(m + 1, dtype=np.int64)
    ns = 0
    for i in range(m):
        ini[i] = ns
        for p in range(lon[i]):
            sec[ns] = buf[i, p]
            ns += 1
    ini[m] = ns
    cortes = np.zeros(n + 1, dtype=np.int64)
    inicios = np.zeros(n + 1, dtype=np.int64)
    dep_ruta = np.empty(n, dtype=np.int64)
    R = 0
    for i in range(m):
        a = ini[i]
        b = ini[i + 1]
        if b == a:
            continue
        rr, dist, cst, exceso, fase = corte_optimo(i, sec[a:b], V[i], I, cortes)
        for t in range(rr):
            dep_ruta[R] = i
            inicios[R + 1] = a + cortes[t + 1]
            R += 1
    return sec, inicios, dep_ruta, R, respaldos, False, pos


@njit(cache=True)
def costo_rutas(clientes, inicios, dep_ruta, R, I):
    """Costo del reto: apertura de los depósitos usados + g por ruta + distancia
    (aristas ya redondeadas en D, sumadas en el orden de la ruta)."""
    D, q, f, W, V, Q, g = I
    usado = np.zeros(f.shape[0], dtype=np.bool_)
    c = 0.0
    for r in range(R):
        i = dep_ruta[r]
        usado[i] = True
        a = i
        for p in range(inicios[r], inicios[r + 1]):
            c += D[a, clientes[p]]
            a = clientes[p]
        c += D[a, i] + g
    for i in range(f.shape[0]):
        if usado[i]:
            c += f[i]
    return c


@njit(cache=True)
def _acotar(x, tmin, tmax):
    for t in range(x.size):
        v = x.flat[t]
        if v < tmin:
            x.flat[t] = tmin
        elif v > tmax:
            x.flat[t] = tmax


@njit(cache=True)
def actualizar_feromona(tau_e, tau_a, tau1, tau0, NN, clientes, inicios, dep_ruta, R,
                        rho, rho_d, delta, tmin, tmax, tmin_d, tmax_d, simetrica):
    """Evaporación y depósito MMAS con la solución dada (ec. 9.2 con una sola
    hormiga) y acotamiento en [tau_min, tau_max] [HB 2003 pp. 261-263].

    Componentes que reciben delta = 1/C:
      - aristas consecutivas de cada ruta y las del depósito al primer y al
        último cliente (en ambos sentidos si la matriz es simétrica, como en
        el TSP simétrico [Dorigo y Stützle 2010, nota 7]);
      - el par (depósito, cliente) de cada cliente servido (asignación);
      - el valor elegido de cada variable de depósito: tau1 si el depósito
        tiene rutas, tau0 si no.
    """
    m = tau1.shape[0]
    K = NN.shape[1]
    tau_e *= (1.0 - rho)
    tau_a *= (1.0 - rho)
    tau1 *= (1.0 - rho_d)
    tau0 *= (1.0 - rho_d)
    usado = np.zeros(m, dtype=np.bool_)
    for r in range(R):
        i = dep_ruta[r]
        usado[i] = True
        a = inicios[r]
        b = inicios[r + 1]
        anterior = i
        for p in range(a, b + 1):
            x = anterior
            y = clientes[p] if p < b else i
            for t in range(K):                           # x -> y si y está en la lista de x
                if NN[x, t] == y:
                    tau_e[x, t] += delta
                    break
            if simetrica:
                for t in range(K):                       # y -> x
                    if NN[y, t] == x:
                        tau_e[y, t] += delta
                        break
            if p < b:
                tau_a[i, clientes[p] - m] += delta
                anterior = clientes[p]
    for i in range(m):
        if usado[i]:
            tau1[i] += delta
        else:
            tau0[i] += delta
    _acotar(tau_e, tmin, tmax)
    _acotar(tau_a, tmin, tmax)
    _acotar(tau1, tmin_d, tmax_d)
    _acotar(tau0, tmin_d, tmax_d)


def entropia_depositos(tau1: np.ndarray, tau0: np.ndarray) -> float:
    """Entropía binaria media (en bits, entre 0 y 1) de la probabilidad de
    abrir cada depósito: 1 = la colonia no ha decidido; 0 = ya decidió."""
    p = np.clip(tau1 / (tau1 + tau0), 1e-12, 1 - 1e-12)
    return float(np.mean(-(p * np.log2(p) + (1 - p) * np.log2(1 - p))))


# =============================================================================
# 2. LA COLONIA
# =============================================================================

def _rutas_a_listas(cl, ini, dr, R) -> list[tuple[int, list[int]]]:
    return [(int(dr[r]), cl[ini[r]:ini[r + 1]].tolist()) for r in range(R)]


def _listas_a_arreglos(listas):
    cl = np.array([c for _, cs in listas for c in cs], dtype=np.int64)
    ini = np.cumsum([0] + [len(cs) for _, cs in listas]).astype(np.int64)
    dr = np.array([d for d, _ in listas], dtype=np.int64)
    return cl, ini, dr, len(listas)


class ColoniaCLRP:
    """Una corrida del MMAS sobre una instancia (ver encabezado)."""

    def __init__(self, inst: Instancia, semilla: int, parametros: ParametrosACO | None = None,
                 vecinos: np.ndarray | None = None):
        self.inst = inst
        self.semilla = int(semilla)
        self.par = parametros or ParametrosACO()
        if self.par.busqueda_local not in ("no", "mejor_iteracion", "si_mejora", "cada_k"):
            raise ValueError("busqueda_local debe ser 'no', 'mejor_iteracion', 'si_mejora' o 'cada_k'")
        self.rng = np.random.default_rng(self.semilla)
        self.I = datos_instancia(inst)
        m = inst.m
        self.NN = vecinos if vecinos is not None else listas_vecinos(inst, self.par.k_vecinos)
        # Heurística eta = 1/d elevada a beta (estática: se calcula una vez [HB 2003 p. 274]).
        self.ETA_B = (1.0 / np.maximum(inst.D, EPS_DIST)) ** self.par.beta
        self.eta_e = np.take_along_axis(self.ETA_B, self.NN, axis=1)
        self.eta_a = self.ETA_B[:m, m:].copy()
        self.cap = capacidad_efectiva(inst).astype(np.float64)
        self.eta_dep = self.cap / np.maximum(inst.f, 1e-9)        # capacidad / costo de apertura (plan)
        self.demanda = float(inst.q[m:].sum())
        self.simetrica = bool(np.array_equal(inst.D, inst.D.T))
        self.razon = self.par.razon_tau if self.par.razon_tau is not None else 2.0 * inst.n
        self.rho_d = self.par.rho_depositos if self.par.rho_depositos is not None else self.par.rho
        self.largo_azar = 2 * inst.n + 4 * m + 16                 # cota de números por hormiga

    # ---- límites MMAS (ACO02) ------------------------------------------------
    def _limites(self, C: float) -> tuple[float, float, float, float]:
        tmax = 1.0 / (self.par.rho * C)
        tmax_d = 1.0 / (self.rho_d * C)
        return tmax / self.razon, tmax, tmax_d / self.razon, tmax_d

    # ---- una hormiga -----------------------------------------------------------
    def hormiga(self, w_e, w_fuera, w_a, tau1, tau0):
        """Construye una solución completa. Devuelve (costo, cl, ini, dr, R, respaldos)."""
        azar = self.rng.random(self.largo_azar)
        abierto, pos = elegir_depositos(tau1, tau0, self.eta_dep, self.cap, self.demanda,
                                        self.par.margen, azar, 0)
        cl, ini, dr, R, resp, falla, pos = construir_hormiga(
            abierto, self.I, self.NN, w_e, w_fuera, self.ETA_B, w_a, tau1, self.eta_dep, azar, pos)
        if pos > self.largo_azar:
            raise RuntimeError("la hormiga usó más números aleatorios que la cota")
        if falla:
            # No ocurre en las 10 instancias; si ocurriera, la hormiga se descarta
            # y se reporta (la colonia nunca evalúa una solución infactible).
            return None
        return costo_rutas(cl, ini, dr, R, self.I), cl, ini[:R + 1].copy(), dr[:R].copy(), R, resp

    # ---- búsqueda local (acción del demonio, ACO05) ----------------------------
    def mejorar(self, cl, ini, dr, R):
        t0 = time.perf_counter()
        est = Estado.desde_solucion(Solucion.desde_listas(self.inst, _rutas_a_listas(cl, ini, dr, R)))
        vnd(est, self.NN, np.random.default_rng(int(self.rng.integers(2 ** 62))))
        self.vnd_tiempo += time.perf_counter() - t0
        self.vnd_llamadas += 1
        listas = [(r.deposito, list(r.clientes)) for r in est.a_solucion().rutas_no_vacias()]
        cl, ini, dr, R = _listas_a_arreglos(listas)
        return costo_rutas(cl, ini, dr, R, self.I), cl, ini, dr, R

    # ---- ciclo principal -------------------------------------------------------
    def correr(self, sol_inicial: Solucion | None = None) -> ResultadoACO:
        par, inst = self.par, self.inst
        self.t0 = time.perf_counter()
        self.vnd_llamadas, self.vnd_tiempo = 0, 0.0
        if sol_inicial is None:
            sol_inicial, _ = constructiva(inst)
        C0 = sol_inicial.costo()
        # Inicialización en tau_max, estimado con la constructiva [HB 2003 p. 263].
        tmin, tmax, tmin_d, tmax_d = self._limites(C0)
        tau_e = np.full(self.NN.shape, tmax)
        tau_a = np.full((inst.m, inst.n), tmax)
        tau_fuera = tmax
        tau1 = np.full(inst.m, tmax_d)
        tau0 = np.full(inst.m, tmax_d)
        mejor_costo, mejor_sol, mejor_t, mejor_it = np.inf, None, 0.0, 0
        respaldos = np.zeros(4, dtype=np.int64)
        con_respaldo = construidas = fallidas = 0
        traza = [{"iteracion": 0, "tiempo": round(time.perf_counter() - self.t0, 4),
                  "mejor_costo": None, "mejor_iteracion": None, "costo_medio": None,
                  "entropia_depositos": round(entropia_depositos(tau1, tau0), 4),
                  "depositos_mejor_iteracion": None, "hormigas_con_respaldo": 0, "vnd": 0}]
        it = 0
        while it < par.max_iteraciones and time.perf_counter() - self.t0 < par.tiempo_max:
            it += 1
            # Pesos de la iteración: tau^alpha * eta^beta [HB 2003 p. 274].
            w_e = tau_e ** par.alpha * self.eta_e
            w_a = tau_a ** par.alpha * self.eta_a
            w_fuera = tau_fuera ** par.alpha
            costos, mejor_it_sol, resp_it = [], None, 0
            for _ in range(par.hormigas):
                h = self.hormiga(w_e, w_fuera, w_a, tau1, tau0)
                construidas += 1
                if h is None:
                    fallidas += 1
                    continue
                c, cl, ini, dr, R, resp = h
                costos.append(c)
                respaldos += resp
                resp_it += int(resp.sum() > 0)
                if mejor_it_sol is None or c < mejor_it_sol[0]:
                    mejor_it_sol = (c, cl, ini, dr, R)
            con_respaldo += resp_it
            if mejor_it_sol is None:
                raise RuntimeError("ninguna hormiga de la iteración produjo una solución")
            c, cl, ini, dr, R = mejor_it_sol
            # Acción del demonio: VND a la mejor de la iteración (modelo lamarckiano:
            # deposita la solución mejorada [HB 2003 p. 274]).
            usar_vnd = (par.busqueda_local == "mejor_iteracion" or
                        (par.busqueda_local == "si_mejora" and c < mejor_costo - EPS_MEJORA) or
                        (par.busqueda_local == "cada_k" and it % par.k_busqueda == 0))
            hizo_vnd = 0
            if usar_vnd and self.vnd_llamadas < par.max_llamadas_vnd and \
                    time.perf_counter() - self.t0 < par.tiempo_max:
                c, cl, ini, dr, R = self.mejorar(cl, ini, dr, R)
                hizo_vnd = 1
            # Archivo de la mejor solución.
            if c < mejor_costo - EPS_MEJORA:
                mejor_costo, mejor_it = c, it
                mejor_sol = Solucion.desde_listas(inst, _rutas_a_listas(cl, ini, dr, R))
                mejor_t = time.perf_counter() - self.t0
                tmin, tmax, tmin_d, tmax_d = self._limites(mejor_costo)
            # MMAS: evaporar, depositar con la mejor de la iteración y acotar.
            actualizar_feromona(tau_e, tau_a, tau1, tau0, self.NN, cl, ini, dr, R,
                                par.rho, self.rho_d, 1.0 / c, tmin, tmax, tmin_d, tmax_d,
                                self.simetrica)
            tau_fuera = min(max(tau_fuera * (1.0 - par.rho), tmin), tmax)
            traza.append({
                "iteracion": it,
                "tiempo": round(time.perf_counter() - self.t0, 4),
                "mejor_costo": round(mejor_costo, 2),
                "mejor_iteracion": round(c, 2),
                "costo_medio": round(float(np.mean(costos)), 2),
                "entropia_depositos": round(entropia_depositos(tau1, tau0), 4),
                "depositos_mejor_iteracion": int(np.unique(dr[:R]).size),
                "hormigas_con_respaldo": resp_it,
                "vnd": hizo_vnd,
            })
        if mejor_sol is None:
            raise RuntimeError("la colonia no completó ninguna iteración")
        self.feromona = (tau_e, tau_a, tau1, tau0)               # estado final (para las pruebas)
        return ResultadoACO(
            solucion=mejor_sol, costo=mejor_sol.costo(), semilla=self.semilla, iteraciones=it,
            hormigas_construidas=construidas, tiempo=time.perf_counter() - self.t0,
            tiempo_mejor=mejor_t, iteracion_mejor=mejor_it, costo_constructiva=C0,
            vnd_llamadas=self.vnd_llamadas, vnd_tiempo=self.vnd_tiempo,
            respaldos={k: int(v) for k, v in zip(RESPALDOS, respaldos)},
            hormigas_con_respaldo=con_respaldo, hormigas_fallidas=fallidas, traza=traza, parametros=asdict(par))


def colonia_hormigas(inst: Instancia, semilla: int, parametros: ParametrosACO | None = None,
                     vecinos: np.ndarray | None = None,
                     sol_inicial: Solucion | None = None) -> ResultadoACO:
    """Envoltorio: una corrida del MMAS."""
    return ColoniaCLRP(inst, semilla, parametros, vecinos).correr(sol_inicial)


__all__ = ["ColoniaCLRP", "ParametrosACO", "ResultadoACO", "RESPALDOS", "colonia_hormigas",
           "construir_hormiga", "elegir_depositos", "entropia_depositos", "reempacar_ffd", "ruleta",
           "actualizar_feromona", "costo_rutas"]
