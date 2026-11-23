# =============================================================================
#  clrp_genetico.py — ETAPA 3, pasos 2 y 3: algoritmo genético y versión memética
#
#  Estructura (plantilla de un algoritmo evolutivo, Talbi Alg. 3.2, p. 200):
#      generar P(0); t <- 0
#      mientras no se cumpla el criterio de parada:
#          P'(t) <- Selección(P(t))            torneo binario [B-H p. 59]
#          P'(t) <- Reproducción(P'(t))        OX + uniforme, luego mutación
#          [memético] búsqueda local a los hijos cada k generaciones
#          evaluar P'(t)                       decodificador C (AG01)
#          P(t+1) <- Reemplazo(P(t), P'(t))    (mu+lambda) sin duplicados (AG05)
#          t <- t + 1
#      devolver la mejor solución factible encontrada
#
#  Cromosoma: vector binario de depósitos (m) + gran ruta (permutación de los
#  n clientes). La aptitud es el valor penalizado del decodificador C:
#  costo + lambda_W * exceso_W + lambda_V * exceso_V (penalización estática,
#  AG04). Solo se reportan soluciones factibles (archivo de la mejor).
#
#  Operadores
#    Selección   torneo binario sobre el valor penalizado [B-H p. 59; Reeves p. 76].
#    Cruce       con probabilidad p_c [Talbi pp. 214, 221]: OX en la gran ruta
#                [Talbi p. 218] y uniforme en los depósitos [Talbi pp. 214-215];
#                dos hijos por pareja. Sin cruce, los hijos son copias de los
#                padres. Después siempre se intenta la mutación ("cruce Y
#                mutación", Reeves pp. 64-65).
#    Mutación    por gen con p_m = c / k (AG07) [Talbi pp. 208, 221]:
#                gran ruta (k = n): el cliente de la posición se intercambia con
#                uno de sus 25 vecinos más cercanos (intercambio [Talbi p. 209];
#                vecino cercano por localidad [Talbi p. 209] y listas de
#                candidatos [Handbook cap. 9, pp. 275-276]);
#                depósitos (k = m): inversión de bit [Talbi p. 209], que abre o
#                cierra el depósito; dos inversiones equivalen a cambiarlo.
#    Reemplazo   (mu+lambda): los lambda = mu hijos se juntan con los padres y
#                quedan los mu de menor valor sin repetir valor; a igual valor
#                se conserva el padre, así un hijo clon no entra [Reeves pp.
#                71-72; M–C pp. 116-117] (AG05).
#  Versión memética (AG02): cada k generaciones (hibridación condicional
#  estática [Talbi p. 390]), cada hijo factible de esa generación recibe el
#  VND de la etapa 2 (después del cruce y la mutación, M–C p. 116) y se
#  reemplaza por la codificación del óptimo local (modelo lamarckiano
#  [Talbi p. 390]). k = 0 es el genético puro.
#  Parada (AG03): tiempo máximo o número máximo de generaciones, el que llegue
#  primero [Talbi pp. 198-199]. El tiempo se revisa entre generaciones y, en
#  la versión memética, también entre llamadas al VND (una generación con VND
#  puede durar más de un minuto en las instancias medianas). Cada corrida
#  registra las generaciones completadas y las llamadas al VND: con la misma
#  semilla, max_generaciones y max_llamadas_vnd iguales a esos números y sin
#  límite de tiempo, el resultado se reproduce idéntico en cualquier equipo.
#
#  Reproducibilidad: un solo generador de NumPy por corrida; todos los números
#  aleatorios salen de él en un orden fijo y se pasan a los núcleos, así que
#  los resultados son idénticos con y sin Numba (D07).
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5); ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from clrp_base import Instancia, Solucion
from clrp_constructiva import constructiva
from clrp_decodificador_ag import (DecodificadorAG, codificar, depositos_aleatorios,
                                   gran_ruta_vmc_aleatoria, nucleo_c)
from clrp_estado import Estado, listas_vecinos, njit
from clrp_vnd import vnd

EPS_CLON = 1e-6     # dos valores a menos de esto son el mismo (criterio de D12)
K_MEMETICO = 10     # k de la versión memética: fijo (AG18), sin ajuste en la etapa 7


@dataclass
class ParametrosAG:
    """Parámetros del genético. Los de la malla de la etapa 7 son
    tam_poblacion y c_mutacion (AG07); el resto queda fijo."""
    tam_poblacion: int = 50          # mu = lambda [Talbi p. 221: entre 20 y 100]
    p_cruce: float = 0.9             # dentro del rango común [0,45; 0,95] de Talbi
    c_mutacion: float = 1.0          # mutaciones esperadas por hijo en cada parte (AG07)
    k_memetico: int = 0              # 0: genético puro; k > 0: VND cada k generaciones (10 en la versión memética)
    tiempo_max: float = 60.0         # segundos (AG03)
    max_generaciones: int = 10 ** 9  # (AG03)
    max_llamadas_vnd: int = 10 ** 9  # tope de llamadas al VND, para reproducir (AG03)
    r_vmc: int = 3                   # vecinos entre los que elige la gran ruta inicial (AG06)
    k_vecinos: int = 25              # listas de vecinos (D11)
    regla: str = "arrepentimiento"   # asignación de rutas del decodificador B (AG11)


@dataclass
class ResultadoAG:
    """Lo que devuelve una corrida, para tablas, figuras y verificación."""
    solucion: Solucion               # mejor solución factible encontrada
    costo: float
    semilla: int
    generaciones: int                # completadas (para reproducir, AG03)
    evaluaciones: int                # decodificaciones
    tiempo: float                    # segundos de reloj, incluida la población inicial
    tiempo_mejor: float              # segundos hasta encontrar la mejor
    generacion_mejor: int
    costo_inicial: float             # mejor factible de la población inicial
    vnd_llamadas: int = 0
    vnd_tiempo: float = 0.0
    frac_ganador_B: float = 0.0      # fracción de decodificaciones ganadas por B
    traza: list[dict] = field(default_factory=list)
    parametros: dict = field(default_factory=dict)


# =============================================================================
# 1. OPERADORES (núcleos compilados)
# =============================================================================

@njit(cache=True)
def cruce_ox(p1, p2, a, b, N):
    """Cruce de orden OX [Talbi p. 218, Fig. 3.19].

    Paso 1: el hijo copia p1[a:b] en las mismas posiciones.
    Paso 2: las posiciones restantes se llenan, empezando tras el segundo
            punto (b) y dando la vuelta, con los clientes que faltan en el
            orden en que aparecen en p2, también desde b.
    Con padres iguales el hijo es igual a ellos (heredabilidad, Talbi p. 213).
    """
    n = p1.shape[0]
    hijo = np.empty(n, dtype=np.int64)
    en_segmento = np.zeros(N, dtype=np.bool_)
    for t in range(a, b):                          # paso 1
        hijo[t] = p1[t]
        en_segmento[p1[t]] = True
    pos = b % n
    for s in range(n):                             # paso 2
        c = p2[(b + s) % n]
        if not en_segmento[c]:
            hijo[pos] = c
            pos = (pos + 1) % n
    return hijo


@njit(cache=True)
def mutar_gran_ruta(gr, vecinos, N, azar, eleccion, p):
    """Mutación por intercambio, gen por gen (modifica gr y devuelve cuántos).

    Para cada posición t, con probabilidad p (azar[t] < p), su cliente c se
    intercambia con su vecino vecinos[c, eleccion[t]]: el cambio acerca a
    clientes cercanos (localidad, Talbi p. 209).
    """
    n = gr.shape[0]
    pos = np.empty(N, dtype=np.int64)
    for t in range(n):
        pos[gr[t]] = t
    cambios = 0
    for t in range(n):
        if azar[t] < p:
            c = gr[t]
            v = vecinos[c, eleccion[t]]
            s = pos[v]
            gr[t] = v
            gr[s] = c
            pos[v] = t
            pos[c] = s
            cambios += 1
    return cambios


@njit(cache=True)
def diversidad_rutas(rutas, N):
    """Distancia media entre las grandes rutas de la población: fracción de
    aristas (pares de clientes consecutivos, sin importar el sentido) de una
    que no aparecen en la otra, promediada sobre todos los pares. 0 = todas
    iguales. Estadística del genotipo en el sentido de Reeves (p. 64)."""
    mu, n = rutas.shape
    if mu < 2 or n < 2:
        return 0.0
    ant = np.full((mu, N), -1, dtype=np.int64)
    sig = np.full((mu, N), -1, dtype=np.int64)
    for i in range(mu):
        for t in range(n):
            c = rutas[i, t]
            if t > 0:
                ant[i, c] = rutas[i, t - 1]
            if t < n - 1:
                sig[i, c] = rutas[i, t + 1]
    total = 0.0
    for i in range(mu):
        for j in range(i + 1, mu):
            comunes = 0
            for t in range(n - 1):
                x = rutas[i, t]
                y = rutas[i, t + 1]
                if ant[j, x] == y or sig[j, x] == y:
                    comunes += 1
            total += 1.0 - comunes / (n - 1)
    return total / (mu * (mu - 1) / 2)


def diversidad_depositos(usados: np.ndarray) -> float:
    """Distancia de Hamming media entre los vectores de depósitos usados
    (fenotipo), dividida entre m. Se calcula con la frecuencia p_i de cada
    depósito: promedio sobre pares = sum_i 2 p_i (1 - p_i) * mu / (mu - 1) / m,
    una estadística del genotipo por locus (Reeves p. 64). 0 = todos iguales."""
    mu, m = usados.shape
    if mu < 2:
        return 0.0
    p = usados.mean(axis=0)
    return float((2.0 * p * (1.0 - p)).sum() * mu / (mu - 1) / m)


def reemplazo_mas(valores_padres: np.ndarray, valores_hijos: np.ndarray, mu: int) -> np.ndarray:
    """(mu+lambda) sin duplicados (AG05). Devuelve los índices elegidos en el
    arreglo concatenado [padres, hijos].

    Paso 1: se ordenan todos por valor; a igual valor, el padre va primero
            (orden estable sobre la concatenación).
    Paso 2: se recorren en ese orden y se conserva cada uno cuyo valor supere
            en más de EPS_CLON al último conservado: un clon no entra.
    Paso 3: si no se juntan mu distintos (caso raro), se completa con los
            mejores repetidos.
    """
    valores = np.concatenate([valores_padres, valores_hijos])
    orden = np.argsort(valores, kind="stable")                    # paso 1
    elegidos, repetidos = [], []
    ultimo = -np.inf
    for idx in orden:                                              # paso 2
        if valores[idx] > ultimo + EPS_CLON:
            elegidos.append(int(idx))
            ultimo = valores[idx]
            if len(elegidos) == mu:
                break
        else:
            repetidos.append(int(idx))
    elegidos += repetidos[:mu - len(elegidos)]                     # paso 3
    return np.array(elegidos, dtype=np.int64)


# =============================================================================
# 2. POBLACIÓN Y EVALUACIÓN
# =============================================================================

class _Poblacion:
    """Población en arreglos: bits (mu, m), rutas (mu, n) y sus evaluaciones."""

    def __init__(self, mu: int, m: int, n: int):
        self.bits = np.zeros((mu, m), dtype=np.bool_)
        self.rutas = np.zeros((mu, n), dtype=np.int64)
        self.valor = np.full(mu, np.inf)
        self.costo = np.full(mu, np.inf)
        self.factible = np.zeros(mu, dtype=np.bool_)
        self.usados = np.zeros((mu, m), dtype=np.bool_)

    def tomar(self, idx: np.ndarray) -> None:
        for nombre in ("bits", "rutas", "valor", "costo", "factible", "usados"):
            setattr(self, nombre, getattr(self, nombre)[idx].copy())


class GeneticoCLRP:
    """Una corrida del genético sobre una instancia (ver encabezado)."""

    def __init__(self, inst: Instancia, semilla: int, parametros: ParametrosAG | None = None,
                 vecinos: np.ndarray | None = None):
        self.inst = inst
        self.semilla = int(semilla)
        self.par = parametros or ParametrosAG()
        if self.par.tam_poblacion < 2:
            raise ValueError("la población necesita al menos 2 individuos")
        self.rng = np.random.default_rng(self.semilla)
        self.dec = DecodificadorAG(inst, regla=self.par.regla)
        self.vecinos = vecinos if vecinos is not None else listas_vecinos(inst, self.par.k_vecinos)
        self.p_mut_ruta = min(1.0, self.par.c_mutacion / inst.n)
        self.p_mut_dep = min(1.0, self.par.c_mutacion / inst.m)
        self.evaluaciones = 0
        self.ganador_B = 0
        # Archivo: mejor solución factible vista (lo único que se reporta).
        self.mejor_costo = np.inf
        self.mejor_solucion: Solucion | None = None
        self.mejor_tiempo = 0.0
        self.mejor_generacion = 0
        self.vnd_llamadas = 0
        self.vnd_tiempo = 0.0

    # ---- evaluación ---------------------------------------------------------
    def _solucion(self, rutas) -> Solucion:
        """Solucion a partir de los arreglos que devuelve el decodificador."""
        clientes, inicios, dep_ruta, R = rutas
        return Solucion.desde_listas(self.inst, [
            (int(dep_ruta[k]), clientes[inicios[k]:inicios[k + 1]].tolist()) for k in range(R)])

    def evaluar(self, bits: np.ndarray, gr: np.ndarray):
        """Decodifica con C. Devuelve (valor, costo, factible, usados, rutas)."""
        res, gan = nucleo_c(bits, gr, self.dec.dep_orden, self.dec.I, self.dec.lambdas,
                            self.dec.regla)
        clientes, inicios, dep_ruta, R, costo, ew, ev, _, _ = res
        R = int(R)
        lam = self.dec.lambdas
        valor = float(costo + lam[0] * ew + lam[1] * ev)
        usados = np.zeros(self.inst.m, dtype=np.bool_)
        usados[dep_ruta[:R]] = True
        self.evaluaciones += 1
        self.ganador_B += int(gan == 1)
        return valor, float(costo), bool(ew == 0 and ev == 0), usados, (clientes, inicios, dep_ruta, R)

    def _archivar(self, costo: float, rutas, generacion: int, sol: Solucion | None = None) -> None:
        """Guarda la solución si es factible y mejora el archivo."""
        if costo < self.mejor_costo - EPS_CLON:
            self.mejor_costo = costo
            self.mejor_solucion = sol if sol is not None else self._solucion(rutas)
            self.mejor_tiempo = time.perf_counter() - self.t0
            self.mejor_generacion = generacion

    def _guardar(self, pob: _Poblacion, i: int, bits, gr, generacion: int):
        """Evalúa el cromosoma, lo guarda en la posición i y actualiza el archivo.
        Devuelve los arreglos de la solución decodificada."""
        valor, costo, fact, usados, rutas = self.evaluar(bits, gr)
        pob.bits[i], pob.rutas[i] = bits, gr
        pob.valor[i], pob.costo[i], pob.factible[i], pob.usados[i] = valor, costo, fact, usados
        if fact:
            self._archivar(costo, rutas, generacion)
        return rutas

    # ---- población inicial (AG06) --------------------------------------------
    def poblacion_inicial(self, sol_inicial: Solucion) -> _Poblacion:
        """La constructiva codificada y mu - 1 cromosomas con depósitos por P01
        aleatorizado y gran ruta por vecino más cercano aleatorizado. No se
        admiten valores repetidos (se generan otros, hasta 20 * mu intentos)."""
        inst, mu = self.inst, self.par.tam_poblacion
        pob = _Poblacion(mu, inst.m, inst.n)
        bits, gr = codificar(sol_inicial)
        self._guardar(pob, 0, bits, gr, 0)
        k, intentos = 1, 0
        while k < mu:
            bits = depositos_aleatorios(inst, self.rng)
            gr = gran_ruta_vmc_aleatoria(inst, self.vecinos, self.rng, self.par.r_vmc)
            self._guardar(pob, k, bits, gr, 0)
            intentos += 1
            repetido = np.any(np.abs(pob.valor[:k] - pob.valor[k]) <= EPS_CLON)
            if not repetido or intentos >= 20 * mu:
                k += 1
        return pob

    # ---- reproducción ---------------------------------------------------------
    def torneo(self, valor: np.ndarray) -> int:
        """Torneo binario: gana el de menor valor (a igual valor, el primero)."""
        i, j = self.rng.integers(len(valor), size=2)
        return int(i) if valor[i] <= valor[j] else int(j)

    def hijos(self, pob: _Poblacion) -> tuple[np.ndarray, np.ndarray]:
        """lambda = mu hijos por cruce y mutación (en este orden, con un orden
        fijo de números aleatorios)."""
        inst, mu, rng = self.inst, self.par.tam_poblacion, self.rng
        n, m = inst.n, inst.m
        bits_h = np.empty((mu, m), dtype=np.bool_)
        rutas_h = np.empty((mu, n), dtype=np.int64)
        k = 0
        while k < mu:
            a, b = self.torneo(pob.valor), self.torneo(pob.valor)
            if rng.random() < self.par.p_cruce:                      # cruce
                c1, c2 = sorted(rng.choice(n + 1, size=2, replace=False))
                g1 = cruce_ox(pob.rutas[a], pob.rutas[b], c1, c2, inst.N)
                g2 = cruce_ox(pob.rutas[b], pob.rutas[a], c1, c2, inst.N)
                mascara = rng.random(m) < 0.5
                b1 = np.where(mascara, pob.bits[a], pob.bits[b])
                b2 = np.where(mascara, pob.bits[b], pob.bits[a])
            else:                                                    # copias
                g1, g2 = pob.rutas[a].copy(), pob.rutas[b].copy()
                b1, b2 = pob.bits[a].copy(), pob.bits[b].copy()
            for g, bb in ((g1, b1), (g2, b2)):                       # mutación
                if k == mu:
                    break
                mutar_gran_ruta(g, self.vecinos, inst.N, rng.random(n),
                                rng.integers(self.vecinos.shape[1], size=n), self.p_mut_ruta)
                bb ^= rng.random(m) < self.p_mut_dep
                bits_h[k], rutas_h[k] = bb, g
                k += 1
        return bits_h, rutas_h

    # ---- búsqueda local (memético, AG02) --------------------------------------
    def mejorar(self, hijos: _Poblacion, soluciones: list, generacion: int) -> int:
        """VND a cada hijo factible y reemplazo lamarckiano por su codificación."""
        aplicados = 0
        for i in np.flatnonzero(hijos.factible):
            # Parada dentro de la generación: tiempo agotado o tope de llamadas
            # (los hijos restantes conservan su valor decodificado).
            if self.vnd_llamadas >= self.par.max_llamadas_vnd or \
                    time.perf_counter() - self.t0 >= self.par.tiempo_max:
                break
            sol = self._solucion(soluciones[i])
            t0 = time.perf_counter()
            est = Estado.desde_solucion(sol)
            vnd(est, self.vecinos, np.random.default_rng(int(self.rng.integers(2 ** 62))))
            self.vnd_tiempo += time.perf_counter() - t0
            self.vnd_llamadas += 1
            aplicados += 1
            mejorada = est.a_solucion()
            self._archivar(mejorada.costo(), None, generacion, mejorada)
            bits, gr = codificar(mejorada)                # modelo lamarckiano
            self._guardar(hijos, i, bits, gr, generacion)
        return aplicados

    # ---- registro por generación ----------------------------------------------
    def _registrar(self, pob: _Poblacion, generacion: int, gan_B: int, evaluados: int,
                   vnd_aplicados: int) -> dict:
        fact = pob.factible
        mejor_dep = 0 if self.mejor_solucion is None else len(self.mejor_solucion.depositos_abiertos())
        return {
            "generacion": generacion,
            "tiempo": round(time.perf_counter() - self.t0, 4),
            "evaluaciones": self.evaluaciones,
            "mejor_costo": round(self.mejor_costo, 2) if np.isfinite(self.mejor_costo) else None,
            "mejor_valor_poblacion": round(float(pob.valor.min()), 2),
            "valor_medio": round(float(pob.valor.mean()), 2),
            "costo_medio_factibles": round(float(pob.costo[fact].mean()), 2) if fact.any() else None,
            "frac_factibles": round(float(fact.mean()), 4),
            "div_depositos": round(diversidad_depositos(pob.usados), 4),
            "div_rutas": round(float(diversidad_rutas(pob.rutas, self.inst.N)), 4),
            "conjuntos_distintos": int(np.unique(pob.usados, axis=0).shape[0]),
            "depositos_mejor": mejor_dep,
            "frac_ganador_B": round(gan_B / evaluados, 4) if evaluados else None,
            "vnd_aplicados": vnd_aplicados,
        }

    # ---- ciclo principal -----------------------------------------------------
    def correr(self, sol_inicial: Solucion | None = None) -> ResultadoAG:
        par, mu = self.par, self.par.tam_poblacion
        self.t0 = time.perf_counter()
        if sol_inicial is None:
            sol_inicial, _ = constructiva(self.inst)
        pob = self.poblacion_inicial(sol_inicial)
        costo_inicial = self.mejor_costo
        traza = [self._registrar(pob, 0, self.ganador_B, self.evaluaciones, 0)]
        generacion = 0
        while generacion < par.max_generaciones and time.perf_counter() - self.t0 < par.tiempo_max:
            generacion += 1
            gan0, ev0 = self.ganador_B, self.evaluaciones
            # Selección, cruce y mutación.
            bits_h, rutas_h = self.hijos(pob)
            # Evaluación de los hijos.
            hijos = _Poblacion(mu, self.inst.m, self.inst.n)
            soluciones = [self._guardar(hijos, i, bits_h[i], rutas_h[i], generacion) for i in range(mu)]
            gan_gen, ev_gen = self.ganador_B - gan0, self.evaluaciones - ev0
            # Versión memética: cada k generaciones (hibridación condicional estática).
            aplicados = 0
            if par.k_memetico > 0 and generacion % par.k_memetico == 0:
                aplicados = self.mejorar(hijos, soluciones, generacion)
            # Reemplazo (mu+lambda) sin duplicados.
            idx = reemplazo_mas(pob.valor, hijos.valor, mu)
            junta = _Poblacion(2 * mu, self.inst.m, self.inst.n)
            for nombre in ("bits", "rutas", "valor", "costo", "factible", "usados"):
                setattr(junta, nombre, np.concatenate([getattr(pob, nombre), getattr(hijos, nombre)]))
            junta.tomar(idx)
            pob = junta
            traza.append(self._registrar(pob, generacion, gan_gen, ev_gen, aplicados))
        self.poblacion = pob                       # población final (para las pruebas)
        if self.mejor_solucion is None:
            raise RuntimeError("el genético no encontró ninguna solución factible")
        return ResultadoAG(
            solucion=self.mejor_solucion, costo=self.mejor_costo, semilla=self.semilla,
            generaciones=generacion, evaluaciones=self.evaluaciones,
            tiempo=time.perf_counter() - self.t0, tiempo_mejor=self.mejor_tiempo,
            generacion_mejor=self.mejor_generacion, costo_inicial=costo_inicial,
            vnd_llamadas=self.vnd_llamadas, vnd_tiempo=self.vnd_tiempo,
            frac_ganador_B=self.ganador_B / max(self.evaluaciones, 1), traza=traza,
            parametros=asdict(par))


def algoritmo_genetico(inst: Instancia, semilla: int, parametros: ParametrosAG | None = None,
                       vecinos: np.ndarray | None = None,
                       sol_inicial: Solucion | None = None) -> ResultadoAG:
    """Envoltorio: una corrida del genético (puro si k_memetico = 0)."""
    return GeneticoCLRP(inst, semilla, parametros, vecinos).correr(sol_inicial)


__all__ = ["EPS_CLON", "K_MEMETICO", "GeneticoCLRP", "ParametrosAG", "ResultadoAG", "algoritmo_genetico",
           "cruce_ox", "diversidad_depositos", "diversidad_rutas", "mutar_gran_ruta",
           "reemplazo_mas"]
