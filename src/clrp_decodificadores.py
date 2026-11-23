# =============================================================================
#  clrp_decodificadores.py — ETAPA 2, paso 1: decodificadores de secuencias
#
#  Un decodificador recibe la SECUENCIA de clientes de un depósito (el orden en
#  que se visitarán) y la corta en rutas consecutivas. No reordena clientes:
#  solo decide dónde termina cada ruta. Lo usan la heurística constructiva
#  (etapa 2) y el algoritmo genético (etapa 3, estrategia de decodificación).
#
#  Contenido
#    1. Corte simple (P04a): corta cada vez que el siguiente cliente no cabe
#       en el vehículo. Ignora V_i y reporta el exceso.
#    2. Corte óptimo (P04b): programación dinámica que minimiza
#       distancia + g * (número de rutas) respetando Q y a lo sumo R rutas.
#         Fase 1  sin límite de rutas, O(L * l)                       (P16)
#         Fase 2  por capas de número de rutas, O(R * L * l)          (P15)
#       con L = clientes de la secuencia y l = máximo de clientes por ruta.
#    3. Envoltorios en Python: validan la entrada, convierten los cortes en
#       rutas y arman una Solucion completa a partir de varias secuencias.
#
#  Notación (la misma del informe)
#    Secuencia s_1, ..., s_L del depósito i. Una partición son los cortes
#    0 = b_0 < b_1 < ... < b_r = L; la ruta t visita s_{b_{t-1}+1} ... s_{b_t}.
#    En el código la secuencia es un arreglo base 0, así que la ruta t es
#    sec[cortes[t-1] : cortes[t]].
#    Costo de la ruta que visita s_{a+1} ... s_b:
#      c(a, b) = D[i, s_{a+1}] + sum_{t=a+1}^{b-1} D[s_t, s_{t+1}] + D[s_b, i] + g
#    si su carga es <= Q; si no, c(a, b) = infinito.
#
#  Qué NO considera el decodificador (P10): ni f_i, que es constante si el
#  depósito atiende la secuencia, ni W_i, porque la carga del depósito no
#  depende de cómo se corte. Esas decisiones son de la asignación.
#
#  Lema que usan ambos decodificadores (P14): para una secuencia fija, el
#  corte simple produce el MÍNIMO número de rutas posible, r_min. Por eso
#  existe una partición con a lo sumo R rutas si y solo si r_min <= R.
#
#  Numba es opcional (D07): si no está instalada, @njit no hace nada y el
#  código corre igual en Python, con los mismos resultados.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_estado import NUMBA_DISPONIBLE, datos_instancia, njit

# Dos costos que difieren en menos de esta cantidad se consideran iguales
# (mismo criterio que D12). Los costos reales son múltiplos de 0.01 en las
# instancias COORDS, así que nunca se confunden dos costos distintos.
EPS_EMPATE = 1e-6

# Valores de la columna "fase" del resultado: qué camino produjo los cortes.
FASE_SIMPLE = 0        # corte simple
FASE_SIN_LIMITE = 1    # corte óptimo, fase 1 (el límite de rutas no fue activo)
FASE_CAPAS = 2         # corte óptimo, fase 2 (el límite de rutas fue activo)


# =============================================================================
# 0. AUXILIARES COMPILADOS
# =============================================================================

@njit(cache=True)
def rutas_minimas(sec, q, Q):
    """r_min: número de rutas del corte simple (mínimo posible, lema P14).

    Recorre la secuencia una vez: abre una ruta nueva cada vez que el
    siguiente cliente no cabe en la actual. Supone q[c] <= Q para todo c.
    """
    L = sec.shape[0]
    if L == 0:
        return 0
    r = 1
    carga = 0
    for t in range(L):
        qc = q[sec[t]]
        if carga + qc > Q:          # no cabe: se cierra la ruta y se abre otra
            r += 1
            carga = 0
        carga += qc
    return r


@njit(cache=True)
def distancia_cortes(dep, sec, cortes, r, D):
    """Distancia total de las r rutas definidas por los cortes.

    Suma las aristas de cada ruta en orden: depósito -> clientes -> depósito.
    Ambos decodificadores calculan su distancia final con esta función, así
    que la suman en el mismo orden y los costos son comparables bit a bit.
    """
    total = 0.0
    for t in range(r):
        ini = cortes[t]
        fin = cortes[t + 1]
        anterior = dep
        for p in range(ini, fin):
            total += D[anterior, sec[p]]
            anterior = sec[p]
        total += D[anterior, dep]
    return total


# =============================================================================
# 1. CORTE SIMPLE (P04a)
# =============================================================================

@njit(cache=True)
def corte_simple(dep, sec, max_rutas, I, cortes):
    """Corta la secuencia cada vez que el siguiente cliente excede Q.

    Paso 1: se recorre la secuencia acumulando la carga de la ruta actual.
    Paso 2: si el siguiente cliente no cabe, la ruta se cierra justo antes de
            él (se guarda el corte) y se empieza una ruta nueva con él.
    Paso 3: no se mira V_i; se devuelve el exceso para que el llamador decida
            (por ejemplo, penalizarlo en el genético, D15).

    Escribe los cortes en cortes[0..r] y devuelve
    (r, distancia, costo = distancia + g*r, exceso_V, fase).
    """
    D, q, Q, g = I[0], I[1], I[5], I[6]
    L = sec.shape[0]
    cortes[0] = 0
    if L == 0:
        return 0, 0.0, 0.0, 0, FASE_SIMPLE
    r = 0
    carga = 0
    for t in range(L):
        qc = q[sec[t]]
        if carga + qc > Q:          # paso 2: cortar antes de sec[t]
            r += 1
            cortes[r] = t
            carga = 0
        carga += qc
    r += 1
    cortes[r] = L                   # la última ruta termina con la secuencia
    dist = distancia_cortes(dep, sec, cortes, r, D)
    exceso = r - max_rutas if r > max_rutas else 0
    return r, dist, dist + g * r, exceso, FASE_SIMPLE


# =============================================================================
# 2. CORTE ÓPTIMO (P04b) — programación dinámica
# =============================================================================
#  Fase 1 (sin límite de rutas). V(b) = costo mínimo de atender los primeros b
#  clientes con rutas completas:
#      V(0) = 0,   V(b) = min_{a < b} [ V(a) + c(a, b) ]
#  Para cada a se extiende b hacia adelante mientras la carga quepa en Q; la
#  distancia interna se acumula arista por arista, así que cada c(a, b) cuesta
#  O(1). Empates (P18): a igual costo gana la etiqueta con menos rutas.
#
#  Fase 2 (con a lo sumo R rutas). F_r(b) = costo mínimo de atender los
#  primeros b clientes con exactamente r rutas:
#      F_0(0) = 0,   F_r(b) = min_{a < b} [ F_{r-1}(a) + c(a, b) ]
#  y la respuesta es min_{r <= R} F_r(L). Empates (P18): se recorre r de menor
#  a mayor y solo se cambia de r si el costo baja más que EPS_EMPATE, así que
#  a igual costo gana el de menos rutas; dentro de una capa gana el primer
#  corte encontrado.
#
#  Por qué dos fases (P16): si el óptimo sin límite usa r <= R rutas, también
#  es óptimo con el límite y la fase 2 sobra. Así solo se paga el factor R
#  cuando V_i es realmente activo.
#
#  Si r_min > R (P17), ninguna partición respeta el límite: se toma R = r_min,
#  lo que devuelve la partición más barata con el menor número de rutas
#  posible, y se reporta exceso_V = r_min - (límite pedido).
# =============================================================================

@njit(cache=True)
def _fase_sin_limite(dep, sec, I, cortes):
    """Fase 1: Split sin límite de rutas. Escribe los cortes y devuelve r."""
    D, q, Q, g = I[0], I[1], I[5], I[6]
    L = sec.shape[0]
    V = np.full(L + 1, np.inf)                  # V[b]: mejor costo hasta el cliente b
    NR = np.zeros(L + 1, dtype=np.int64)        # rutas de esa mejor etiqueta
    P = np.zeros(L + 1, dtype=np.int64)         # corte anterior (predecesor)
    V[0] = 0.0
    for a in range(L):                          # la ruta empieza en s_{a+1} = sec[a]
        if V[a] == np.inf:
            continue
        primero = sec[a]
        salida = D[dep, primero]                # arista depósito -> primer cliente
        carga = 0
        interna = 0.0                           # aristas entre clientes de la ruta
        anterior = primero
        for b in range(a + 1, L + 1):           # la ruta termina en s_b = sec[b-1]
            c = sec[b - 1]
            carga += q[c]
            if carga > Q:                       # ya no cabe: rutas más largas tampoco
                break
            if b > a + 1:
                interna += D[anterior, c]
            anterior = c
            candidato = V[a] + salida + interna + D[c, dep] + g
            rutas = NR[a] + 1
            # Mejora estricta, o empate (dentro de EPS) con menos rutas (P18).
            if candidato < V[b] - EPS_EMPATE or \
                    (candidato <= V[b] + EPS_EMPATE and rutas < NR[b]):
                V[b] = candidato
                NR[b] = rutas
                P[b] = a
    # Reconstrucción de los cortes desde el final.
    r = NR[L]
    b = L
    k = r
    while k > 0:
        cortes[k] = b
        b = P[b]
        k -= 1
    cortes[0] = 0
    return r


@njit(cache=True)
def _fase_capas(dep, sec, R, I, cortes):
    """Fase 2: Split con a lo sumo R rutas (una capa por número de rutas).

    Escribe los cortes y devuelve r, o -1 si ninguna partición usa <= R rutas.
    """
    D, q, Q, g = I[0], I[1], I[5], I[6]
    L = sec.shape[0]
    F = np.full((R + 1, L + 1), np.inf)         # F[r, b]: exactamente r rutas hasta b
    P = np.full((R + 1, L + 1), -1, dtype=np.int64)
    F[0, 0] = 0.0
    for r in range(1, R + 1):
        for a in range(r - 1, L):               # con r-1 rutas hay al menos r-1 clientes
            base = F[r - 1, a]
            if base == np.inf:
                continue
            primero = sec[a]
            salida = D[dep, primero]
            carga = 0
            interna = 0.0
            anterior = primero
            for b in range(a + 1, L + 1):
                c = sec[b - 1]
                carga += q[c]
                if carga > Q:
                    break
                if b > a + 1:
                    interna += D[anterior, c]
                anterior = c
                candidato = base + salida + interna + D[c, dep] + g
                if candidato < F[r, b] - EPS_EMPATE:   # dentro de la capa: gana el primero
                    F[r, b] = candidato
                    P[r, b] = a
    # Mejor número de rutas: de menor a mayor, solo cambia si baja más que EPS.
    mejor_r = -1
    mejor = np.inf
    for r in range(1, R + 1):
        if F[r, L] < mejor - EPS_EMPATE:
            mejor = F[r, L]
            mejor_r = r
    if mejor_r < 0:
        return -1
    # Reconstrucción: en la capa r, el predecesor está en la capa r-1.
    b = L
    for r in range(mejor_r, 0, -1):
        cortes[r] = b
        b = P[r, b]
    cortes[0] = 0
    return mejor_r


@njit(cache=True)
def corte_optimo(dep, sec, max_rutas, I, cortes):
    """Cortes que minimizan distancia + g*r con carga <= Q y r <= max_rutas.

    Paso 1: r_min con el corte simple (lema P14) decide si el límite se puede
            cumplir. Si no (r_min > max_rutas), el límite efectivo pasa a ser
            r_min y se reporta el exceso (P17).
    Paso 2: fase 1 sin límite; si usa a lo sumo R rutas, es la respuesta (P16).
    Paso 3: si no, fase 2 por capas con a lo sumo R rutas.

    Escribe los cortes en cortes[0..r] y devuelve
    (r, distancia, costo = distancia + g*r, exceso_V, fase).
    """
    D, q, Q, g = I[0], I[1], I[5], I[6]
    L = sec.shape[0]
    cortes[0] = 0
    if L == 0:
        return 0, 0.0, 0.0, 0, FASE_SIN_LIMITE
    # Paso 1: límite efectivo de rutas.
    r_min = rutas_minimas(sec, q, Q)
    if max_rutas >= r_min:
        R = max_rutas if max_rutas < L else L   # nunca hay más rutas que clientes
        exceso = 0
    else:
        R = r_min
        exceso = r_min - max_rutas
    # Paso 2: fase 1.
    r = _fase_sin_limite(dep, sec, I, cortes)
    fase = FASE_SIN_LIMITE
    # Paso 3: fase 2 solo si el límite fue activo.
    if r > R:
        r = _fase_capas(dep, sec, R, I, cortes)  # siempre >= 1 porque R >= r_min
        fase = FASE_CAPAS
    dist = distancia_cortes(dep, sec, cortes, r, D)
    return r, dist, dist + g * r, exceso, fase


# =============================================================================
# 3. ENVOLTORIOS EN PYTHON
# =============================================================================

METODOS = {"simple": corte_simple, "optimo": corte_optimo}


class ResultadoDecodificacion(NamedTuple):
    """Resultado de decodificar la secuencia de un depósito."""
    deposito: int            # nodo del depósito (base 0)
    rutas: list[list[int]]   # clientes de cada ruta (nodos base 0), en orden
    num_rutas: int
    distancia: float         # suma de las distancias de las rutas
    costo: float             # distancia + g * num_rutas (sin f_i)
    exceso_V: int            # rutas por encima del límite pedido (0 = lo respeta)
    fase: int                # FASE_SIMPLE, FASE_SIN_LIMITE o FASE_CAPAS


def validar_secuencia(inst: Instancia, deposito: int, secuencia: Sequence[int]) -> np.ndarray:
    """Comprueba las precondiciones de los núcleos (P12) y devuelve un arreglo int64.

    - el depósito existe (0..m-1);
    - todos los nodos son clientes (m..m+n-1) y ninguno se repite;
    - cada cliente cabe solo en un vehículo (q_j <= Q); si no, no existe
      ninguna partición factible.
    """
    if not 0 <= deposito < inst.m:
        raise ValueError(f"depósito {deposito} inválido (válidos 0..{inst.m - 1})")
    sec = np.asarray(secuencia, dtype=np.int64).reshape(-1)
    if sec.size == 0:
        return sec
    if sec.min() < inst.m or sec.max() >= inst.N:
        raise ValueError("la secuencia contiene nodos que no son clientes")
    if np.unique(sec).size != sec.size:
        raise ValueError("la secuencia repite clientes")
    grandes = sec[inst.q[sec] > inst.Q]
    if grandes.size:
        raise ValueError(f"clientes con demanda mayor que Q={inst.Q}: {grandes.tolist()}")
    return sec


def rutas_desde_cortes(sec: np.ndarray, cortes: np.ndarray, r: int) -> list[list[int]]:
    """Convierte los cortes en listas de clientes: ruta t = sec[cortes[t]:cortes[t+1]]."""
    return [sec[cortes[t]:cortes[t + 1]].tolist() for t in range(r)]


def decodificar_deposito(inst: Instancia, deposito: int, secuencia: Sequence[int],
                         metodo: str = "optimo", max_rutas: int | None = None,
                         I: tuple | None = None) -> ResultadoDecodificacion:
    """Decodifica la secuencia de un depósito con el método pedido.

    max_rutas: límite de rutas; por defecto V_i del depósito. Se recibe como
    parámetro (P09) para poder usar el decodificador cuando el depósito ya
    tiene otras rutas fuera de la secuencia.
    I: tupla de datos_instancia(inst); se puede pasar para no rearmarla.
    """
    if metodo not in METODOS:
        raise ValueError(f"método desconocido {metodo!r}; usa {sorted(METODOS)}")
    sec = validar_secuencia(inst, deposito, secuencia)
    if max_rutas is None:
        max_rutas = int(inst.V[deposito])
    if max_rutas < 0:
        raise ValueError("max_rutas no puede ser negativo")
    if I is None:
        I = datos_instancia(inst)
    cortes = np.zeros(sec.size + 1, dtype=np.int64)
    r, dist, costo, exceso, fase = METODOS[metodo](deposito, sec, max_rutas, I, cortes)
    return ResultadoDecodificacion(deposito, rutas_desde_cortes(sec, cortes, int(r)), int(r),
                                   float(dist), float(costo), int(exceso), int(fase))


def decodificar(inst: Instancia, secuencias: Mapping[int, Sequence[int]],
                metodo: str = "optimo") -> tuple[Solucion, list[ResultadoDecodificacion]]:
    """Arma una Solucion completa decodificando la secuencia de cada depósito.

    secuencias: {depósito: secuencia de clientes}. Cada depósito usa su V_i
    como límite. La Solucion se puede pasar al verificador propio y escribir
    para el oficial; los resultados por depósito informan el exceso de V.
    No exige que estén todos los clientes (eso lo revisa el verificador),
    pero sí que ninguno aparezca en dos depósitos.
    """
    I = datos_instancia(inst)
    vistos: set[int] = set()
    sol = Solucion(inst)
    resultados = []
    for dep in sorted(secuencias):
        res = decodificar_deposito(inst, dep, secuencias[dep], metodo, I=I)
        clientes = {c for ruta in res.rutas for c in ruta}
        if vistos & clientes:
            raise ValueError(f"clientes asignados a más de un depósito: {sorted(vistos & clientes)[:10]}")
        vistos |= clientes
        for ruta in res.rutas:
            sol.agregar_ruta(dep, ruta)
        resultados.append(res)
    return sol, resultados


def secuencias_desde_solucion(sol: Solucion) -> dict[int, list[int]]:
    """Gran ruta de cada depósito: sus rutas concatenadas en el orden guardado.

    Es la operación inversa del decodificador. La usan las pruebas (rutas de
    Hexaly como secuencia) y la usará el genético para sembrar la población
    con la solución constructiva.
    """
    secuencias: dict[int, list[int]] = {}
    for ruta in sol.rutas_no_vacias():
        secuencias.setdefault(ruta.deposito, []).extend(ruta.clientes)
    return secuencias


__all__ = [
    "EPS_EMPATE", "FASE_SIMPLE", "FASE_SIN_LIMITE", "FASE_CAPAS", "METODOS", "NUMBA_DISPONIBLE",
    "ResultadoDecodificacion", "corte_optimo", "corte_simple", "decodificar",
    "decodificar_deposito", "distancia_cortes", "rutas_desde_cortes", "rutas_minimas",
    "secuencias_desde_solucion", "validar_secuencia",
]
