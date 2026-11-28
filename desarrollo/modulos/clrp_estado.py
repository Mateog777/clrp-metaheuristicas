# =============================================================================
#  clrp_estado.py — ETAPA 1: representación por arreglos y listas de vecinos
#
#  Contenido
#    1. Representación de la solución en arreglos de NumPy (clase Estado),
#       pensada para que los movimientos y sus deltas (pasos 5 y 8 de la
#       etapa 1) recorran vecindarios completos dentro de funciones Numba.
#    2. Conversiones Solucion <-> Estado.
#    3. Costo y excesos de capacidad calculados sobre el Estado.
#    4. Listas de vecinos (vecindario granular, paso 7 de la etapa 1).
#
#  Por qué arreglos: se midió que llamar a Numba una vez por movimiento es más
#  lento que Python puro (602 ns frente a 374 ns por movimiento), mientras que
#  recorrer todo el vecindario dentro de una función Numba cuesta 10 ns por
#  movimiento. Numba no trabaja con listas de objetos Ruta, así que el núcleo
#  de búsqueda usa esta representación; Solucion se mantiene para leer,
#  escribir y verificar.
#
#  Numba es opcional: si no está instalada, @njit no hace nada y el código
#  corre en Python normal (más lento, mismos resultados). Para depurar con
#  Numba instalada se puede usar la variable de entorno NUMBA_DISABLE_JIT=1.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import numpy as np

from clrp_base import Instancia, Solucion

# --- Numba opcional ----------------------------------------------------------
try:
    from numba import njit
    NUMBA_DISPONIBLE = True
except ImportError:
    NUMBA_DISPONIBLE = False

    def njit(*args, **kwargs):
        """Sustituto de numba.njit: devuelve la función sin compilar."""
        if args and callable(args[0]):
            return args[0]
        return lambda funcion: funcion

SIN_RUTA = -1   # marca de "no asignado" en los arreglos de enteros


# =============================================================================
# 1. DATOS DE LA INSTANCIA PARA LOS NÚCLEOS COMPILADOS
# =============================================================================

def datos_instancia(inst: Instancia) -> tuple:
    """Tupla de solo lectura que reciben las funciones Numba.

    Orden fijo: (D, q, f, W, V, Q, g). Numba acepta tuplas con arreglos y
    escalares de distinto tipo, lo que evita pasar siete argumentos sueltos.
    """
    return (inst.D, inst.q, inst.f, inst.W, inst.V, int(inst.Q), float(inst.g))


def ancho_rutas(inst: Instancia, factor: float = 2.0) -> int:
    """Número de columnas de la matriz de rutas.

    Es el máximo de clientes que cabe en una ruta de carga <= factor * Q (se
    obtiene sumando las demandas más pequeñas), más 2 columnas para el
    depósito al inicio y al final. Con factor = 2 caben también las rutas
    sobrecargadas hasta el doble de Q, que necesita la búsqueda tabú cuando
    explora soluciones infactibles con penalización.
    """
    demandas = np.sort(inst.q[inst.m:])
    L = int(np.searchsorted(np.cumsum(demandas), factor * inst.Q, side="right"))
    return max(L, 1) + 2


# =============================================================================
# 2. NÚCLEOS COMPILADOS SOBRE EL ESTADO
# =============================================================================
#  El estado viaja como una tupla E de 10 arreglos, siempre en este orden:
#    0 rutas       (K, ancho) nodos de cada ruta: [dep, c1, ..., cL, dep, -1, ...]
#    1 largo       (K,)  número de clientes de la ruta; 0 = ranura libre
#    2 dep_ruta    (K,)  depósito de la ruta; -1 = ranura libre
#    3 carga_ruta  (K,)  demanda total de la ruta
#    4 dist_ruta   (K,)  distancia de la ruta (aristas ya redondeadas)
#    5 carga_pref  (K, ancho) carga acumulada hasta cada posición (0 en el depósito)
#    6 ruta_de     (N,)  ranura de la ruta que visita a cada cliente
#    7 pos_de      (N,)  posición del cliente dentro de su ruta (1..L)
#    8 carga_dep   (m,)  demanda asignada a cada depósito
#    9 nrutas_dep  (m,)  rutas no vacías de cada depósito
#  Guardar el depósito en ambos extremos de la fila evita casos especiales:
#  el anterior y el siguiente de un cliente son siempre rutas[k, p-1] y
#  rutas[k, p+1].
# =============================================================================

@njit(cache=True)
def recalcular_ruta(k, E, I):
    """Recalcula carga, carga acumulada, distancia y posiciones de la ruta k."""
    rutas, largo = E[0], E[1]
    carga_ruta, dist_ruta, carga_pref, ruta_de, pos_de = E[3], E[4], E[5], E[6], E[7]
    D, q = I[0], I[1]
    L = largo[k]
    carga = 0
    dist = 0.0
    carga_pref[k, 0] = 0
    for p in range(1, L + 2):
        a = rutas[k, p - 1]
        b = rutas[k, p]
        dist += D[a, b]                 # suma de aristas ya redondeadas
        if p <= L:                      # b es un cliente
            carga += q[b]
            carga_pref[k, p] = carga
            ruta_de[b] = k
            pos_de[b] = p
    carga_pref[k, L + 1] = carga        # en el depósito final queda la carga total
    carga_ruta[k] = carga
    dist_ruta[k] = dist


@njit(cache=True)
def recalcular_depositos(E, m):
    """Recalcula la carga y el número de rutas de cada depósito."""
    largo, dep_ruta, carga_ruta, carga_dep, nrutas_dep = E[1], E[2], E[3], E[8], E[9]
    for i in range(m):
        carga_dep[i] = 0
        nrutas_dep[i] = 0
    for k in range(largo.shape[0]):
        if largo[k] > 0:
            carga_dep[dep_ruta[k]] += carga_ruta[k]
            nrutas_dep[dep_ruta[k]] += 1


@njit(cache=True)
def recalcular_todo(E, I):
    """Recalcula todos los valores derivados a partir de rutas, largo y dep_ruta."""
    largo = E[1]
    for k in range(largo.shape[0]):
        if largo[k] > 0:
            recalcular_ruta(k, E, I)
    recalcular_depositos(E, I[2].shape[0])


@njit(cache=True)
def costo_estado(E, I):
    """Objetivo del reto: sum f_i y_i + g |K| + sum dist(R_k)."""
    largo, dist_ruta, nrutas_dep = E[1], E[4], E[9]
    f, g = I[2], I[6]
    total = 0.0
    for i in range(f.shape[0]):
        if nrutas_dep[i] > 0:           # y_i = 1 si el depósito tiene rutas
            total += f[i]
    num_rutas = 0
    for k in range(largo.shape[0]):
        if largo[k] > 0:
            num_rutas += 1
            total += dist_ruta[k]
    return total + g * num_rutas


@njit(cache=True)
def excesos_estado(E, I):
    """Excesos totales sobre Q, W_i y V_i. Los tres en cero = solución factible.

    Se devuelven montos, no solo verdadero/falso, porque la búsqueda tabú los
    usará en su penalización adaptativa y el genético en su penalización.
    """
    largo, carga_ruta, carga_dep, nrutas_dep = E[1], E[3], E[8], E[9]
    W, V, Q = I[3], I[4], I[5]
    exceso_Q = 0
    for k in range(largo.shape[0]):
        if largo[k] > 0 and carga_ruta[k] > Q:
            exceso_Q += carga_ruta[k] - Q
    exceso_W = 0
    exceso_V = 0
    for i in range(W.shape[0]):
        if carga_dep[i] > W[i]:
            exceso_W += carga_dep[i] - W[i]
        if nrutas_dep[i] > V[i]:
            exceso_V += nrutas_dep[i] - V[i]
    return exceso_Q, exceso_W, exceso_V


# =============================================================================
# 3. CLASE ESTADO Y CONVERSIONES
# =============================================================================

class Estado:
    """Solución del CLRP en arreglos de NumPy, lista para los núcleos Numba.

    Hay K = n ranuras de ruta, porque nunca hay más rutas no vacías que
    clientes. Las ranuras libres tienen largo 0 y dep_ruta -1.
    """

    def __init__(self, inst: Instancia, ancho: int | None = None, factor_ancho: float = 2.0):
        self.inst = inst
        self.I = datos_instancia(inst)
        self.ancho = ancho if ancho is not None else ancho_rutas(inst, factor_ancho)
        K, N, m = inst.n, inst.N, inst.m
        self.rutas = np.full((K, self.ancho), SIN_RUTA, dtype=np.int64)
        self.largo = np.zeros(K, dtype=np.int64)
        self.dep_ruta = np.full(K, SIN_RUTA, dtype=np.int64)
        self.carga_ruta = np.zeros(K, dtype=np.int64)
        self.dist_ruta = np.zeros(K, dtype=np.float64)
        self.carga_pref = np.zeros((K, self.ancho), dtype=np.int64)
        self.ruta_de = np.full(N, SIN_RUTA, dtype=np.int64)
        self.pos_de = np.full(N, SIN_RUTA, dtype=np.int64)
        self.carga_dep = np.zeros(m, dtype=np.int64)
        self.nrutas_dep = np.zeros(m, dtype=np.int64)
        self._armar_tupla()

    def _armar_tupla(self) -> None:
        # La tupla guarda referencias: modificar un arreglo en Numba modifica el Estado.
        self.E = (self.rutas, self.largo, self.dep_ruta, self.carga_ruta, self.dist_ruta,
                  self.carga_pref, self.ruta_de, self.pos_de, self.carga_dep, self.nrutas_dep)

    # ---- conversiones ------------------------------------------------------
    @classmethod
    def desde_solucion(cls, sol: Solucion, **kwargs) -> Estado:
        """Copia las rutas no vacías de una Solucion en las primeras ranuras."""
        est = cls(sol.inst, **kwargs)
        for k, ruta in enumerate(sol.rutas_no_vacias()):
            L = len(ruta.clientes)
            if L > est.ancho - 2:
                raise ValueError(f"una ruta tiene {L} clientes y el ancho admite {est.ancho - 2}; "
                                 "aumenta factor_ancho")
            est.rutas[k, 0] = est.rutas[k, L + 1] = ruta.deposito
            est.rutas[k, 1:L + 1] = ruta.clientes
            est.largo[k] = L
            est.dep_ruta[k] = ruta.deposito
        recalcular_todo(est.E, est.I)
        return est

    def a_solucion(self) -> Solucion:
        """Convierte a Solucion para escribir el archivo o verificar."""
        sol = Solucion(self.inst)
        for k in self.rutas_activas():
            L = int(self.largo[k])
            sol.agregar_ruta(int(self.dep_ruta[k]), self.rutas[k, 1:L + 1].tolist())
        return sol

    # ---- consultas ---------------------------------------------------------
    def rutas_activas(self) -> np.ndarray:
        return np.flatnonzero(self.largo > 0)

    def num_rutas(self) -> int:
        return int((self.largo > 0).sum())

    def depositos_abiertos(self) -> list[int]:
        return np.flatnonzero(self.nrutas_dep > 0).tolist()

    def costo(self) -> float:
        return float(costo_estado(self.E, self.I))

    def excesos(self) -> tuple[int, int, int]:
        """(exceso sobre Q, exceso sobre W, exceso sobre V); todo 0 = factible."""
        eq, ew, ev = excesos_estado(self.E, self.I)
        return int(eq), int(ew), int(ev)

    def es_factible(self) -> bool:
        return self.excesos() == (0, 0, 0)

    # ---- copias (para guardar la mejor solución sin crear objetos nuevos) ---
    def copia(self) -> Estado:
        nuevo = object.__new__(Estado)
        nuevo.inst, nuevo.I, nuevo.ancho = self.inst, self.I, self.ancho
        for nombre in ("rutas", "largo", "dep_ruta", "carga_ruta", "dist_ruta",
                       "carga_pref", "ruta_de", "pos_de", "carga_dep", "nrutas_dep"):
            setattr(nuevo, nombre, getattr(self, nombre).copy())
        nuevo._armar_tupla()
        return nuevo

    def copiar_desde(self, otro: Estado) -> None:
        """Sobrescribe este estado con otro, reutilizando la memoria."""
        for destino, origen in zip(self.E, otro.E):
            destino[...] = origen

    # ---- auditoría (para pruebas; no se usa dentro de la búsqueda) ----------
    def revisar(self) -> list[str]:
        """Comprueba que todos los valores derivados sean coherentes con las rutas."""
        inst, m, N = self.inst, self.inst.m, self.inst.N
        problemas: list[str] = []
        visitas = np.zeros(N, dtype=np.int64)
        for k in range(self.largo.shape[0]):
            L, d = int(self.largo[k]), int(self.dep_ruta[k])
            if L == 0:
                if d != SIN_RUTA:
                    problemas.append(f"ranura {k}: vacía pero con depósito {d}")
                continue
            fila = self.rutas[k]
            if not 0 <= d < m or fila[0] != d or fila[L + 1] != d:
                problemas.append(f"ranura {k}: depósito o centinelas incorrectos")
                continue
            clientes = fila[1:L + 1]
            if ((clientes < m) | (clientes >= N)).any():
                problemas.append(f"ranura {k}: contiene nodos que no son clientes")
                continue
            for p, c in enumerate(clientes.tolist(), start=1):
                visitas[c] += 1
                if self.ruta_de[c] != k or self.pos_de[c] != p:
                    problemas.append(f"cliente {c}: ruta_de/pos_de desactualizados")
            acum = np.concatenate(([0], np.cumsum(inst.q[clientes])))
            acum = np.append(acum, acum[-1])
            if (self.carga_pref[k, :L + 2] != acum).any() or self.carga_ruta[k] != acum[-1]:
                problemas.append(f"ranura {k}: carga desactualizada")
            dist = float(inst.D[fila[:L + 1], fila[1:L + 2]].sum())
            if abs(dist - self.dist_ruta[k]) > 1e-9:
                problemas.append(f"ranura {k}: distancia guardada {self.dist_ruta[k]} vs real {dist}")
        mal = np.flatnonzero(visitas[m:] != 1) + m
        if mal.size:
            problemas.append(f"clientes que no aparecen exactamente una vez: {mal.tolist()[:10]}")
        carga = np.zeros(m, dtype=np.int64)
        cuenta = np.zeros(m, dtype=np.int64)
        for k in self.rutas_activas():
            carga[self.dep_ruta[k]] += self.carga_ruta[k]
            cuenta[self.dep_ruta[k]] += 1
        if (carga != self.carga_dep).any() or (cuenta != self.nrutas_dep).any():
            problemas.append("agregados por depósito desactualizados")
        return problemas


# =============================================================================
# 4. LISTAS DE VECINOS (VECINDARIO GRANULAR)
# =============================================================================

def listas_vecinos(inst: Instancia, k: int = 25) -> np.ndarray:
    """Para cada nodo, sus k clientes más cercanos, de menor a mayor distancia.

    Devuelve una matriz (m+n, k) indexada por nodo: la fila de un cliente sirve
    para restringir relocate, swap y 2-opt* a pares cercanos; la fila de un
    depósito servirá a la heurística constructiva y a ACO.
    - Un cliente nunca es su propio vecino (se excluye explícitamente, no
      "quitando la primera columna", porque dos clientes pueden coincidir en
      coordenadas y empatar en distancia 0).
    - Los empates se resuelven por índice de nodo (orden estable), así que las
      listas son reproducibles.
    - Se usa la distancia de salida D[nodo, ·]; en las instancias COORDS la
      matriz es simétrica y el sentido no importa.
    """
    m, N, n = inst.m, inst.N, inst.n
    k = min(k, n - 1)
    hacia_clientes = inst.D[:, m:].copy()                  # distancia de cada nodo a cada cliente
    hacia_clientes[np.arange(m, N), np.arange(n)] = np.inf # excluir al propio cliente
    orden = np.argsort(hacia_clientes, axis=1, kind="stable")[:, :k]
    return (orden + m).astype(np.int64)                     # columnas -> índices de nodo
