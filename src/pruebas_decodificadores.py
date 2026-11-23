# =============================================================================
#  pruebas_decodificadores.py — Validación de los decodificadores (etapa 2, paso 1)
#
#  Partes que NO necesitan archivos (corren en cualquier equipo):
#   A. Ejemplo a mano: 5 clientes sobre una recta, distancias enteras. Se
#      comparan los cortes y costos de ambos decodificadores con los valores
#      calculados a mano en 5 escenarios de (g, R), y se revisan casos borde
#      y validaciones. Escribe las dos tablas del ejemplo en LaTeX.
#   B. Enumeración: en 7 instancias sintéticas (uniforme, agrupada, asimétrica,
#      g alto, recta con empates, clientes en el mismo punto y demandas grandes
#      con g bajo) se sortean
#      secuencias de hasta --lmax clientes y límites R entre 1 y r_min + 1.
#      Para cada caso se enumeran las 2^(L-1) particiones y se exige:
#        óptimo: costo = mínimo enumerado, mismas rutas que la regla de
#                desempate, exceso_V y fase correctos (P16, P17, P18);
#        simple: r = r_min mínimo enumerado (lema P14), cada corte ocurre
#                justo cuando el siguiente cliente no cabe, exceso correcto;
#        ambos:  rutas que cubren la secuencia en orden, carga <= Q, y
#                distancia recalculada con distancia_ruta de clrp_base;
#        costo del óptimo <= costo del simple.
#   C. Compilado = Python: los mismos núcleos ejecutados con Numba y como
#      Python puro dan exactamente los mismos cortes y costos (también en
#      secuencias largas). Se omite si Numba no está instalada.
#
#  Parte que necesita las instancias y las soluciones de Hexaly (tu equipo):
#   D1. Enumeración con datos reales: subsecuencias (ventanas de las rutas de
#       Hexaly y muestras al azar) con el Q y el g de cada instancia.
#   D2. Rutas de Hexaly concatenadas por depósito como secuencia. El corte de
#       Hexaly es una partición factible con <= V_i rutas, así que el óptimo
#       debe costar <= Hexaly en cada depósito, y el simple debe usar <= rutas
#       que Hexaly (lema P14). Las soluciones decodificadas se escriben y deben
#       pasar el verificador propio y el oficial.
#   D3. Secuencias reordenadas por depósito de Hexaly (vecino más cercano y
#       --barajadas permutaciones al azar): cuántas veces r_min > V_i (el
#       límite de vehículos no se puede cumplir con ese orden) y tiempo de
#       cada decodificador (núcleo compilado) en la secuencia más larga,
#       incluida la fase 2 forzada con todas sus capas (peor caso).
#   Resumen en --salida/decodificadores_resumen.csv.
#
#  Uso:
#    python pruebas_decodificadores.py --instancias data/instances --hexaly data/hexaly \
#                                      --salida results/etapa2
#  Si la carpeta de instancias no existe, solo corren A, B y C.
#  Código de salida 1 si alguna prueba falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np

import clrp_decodificadores as dec
from clrp_base import (Instancia, distancia_ruta, escribir_solucion, leer_instancia, leer_solucion,
                       matriz_distancias_coords, verificar_oficial, verificar_solucion)
from clrp_decodificadores import (FASE_CAPAS, FASE_SIMPLE, FASE_SIN_LIMITE, NUMBA_DISPONIBLE,
                                  decodificar, decodificar_deposito, secuencias_desde_solucion)
from clrp_estado import datos_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

SEMILLA = 2026
TOL = 1e-6
EPS = dec.EPS_EMPATE
NOMBRE_FASE = {FASE_SIMPLE: "simple", FASE_SIN_LIMITE: "fase 1", FASE_CAPAS: "fase 2"}


# =============================================================================
# Utilidades comunes
# =============================================================================

def crear_instancia(nombre: str, coords, q_clientes, Q: int, g: float, m: int,
                    D: np.ndarray | None = None) -> Instancia:
    """Instancia sintética en memoria. W_i y V_i holgados: aquí el límite de
    rutas se pasa explícitamente a cada decodificación."""
    coords = np.asarray(coords, dtype=np.float64)
    n = len(q_clientes)
    q = np.concatenate([np.zeros(m, dtype=np.int64), np.asarray(q_clientes, dtype=np.int64)])
    formato = "COORDS" if D is None else "FULL_MATRIX"
    if D is None:
        D = matriz_distancias_coords(coords)
    return Instancia(nombre=nombre, m=m, n=n, Q=int(Q), g=float(g), formato=formato, coords=coords,
                     f=np.zeros(m), W=np.full(m, int(q.sum()), dtype=np.int64),
                     V=np.full(m, n, dtype=np.int64), q=q, D=D)


def rutas_minimas_py(inst: Instancia, sec) -> int:
    """r_min recalculado en Python (para sortear el límite R)."""
    r, carga = 0, 0
    for c in sec:
        if r == 0 or carga + inst.q[c] > inst.Q:
            r, carga = r + 1, 0
        carga += int(inst.q[c])
    return r


class Referencia(NamedTuple):
    """Lo que dice la enumeración completa para un caso."""
    costo: float        # costo óptimo con la regla del límite (P17)
    r: int              # rutas de la respuesta según la regla de desempate (P18)
    r_min: int          # mínimo de rutas entre todas las particiones factibles
    r_libre: int        # rutas del óptimo sin límite (con la misma regla de desempate)
    R_efectivo: int     # límite que debe aplicar el decodificador óptimo
    factibles: int      # particiones que respetan Q
    tabla: list         # (cortes, cargas, distancias por ruta, factible) de cada partición


def enumerar(inst: Instancia, dep: int, sec, R: int, guardar_tabla: bool = False) -> Referencia:
    """Fuerza bruta: recorre las 2^(L-1) formas de cortar la secuencia.

    Es independiente de los núcleos: la distancia de cada tramo se calcula
    con distancia_ruta (clrp_base) y no hay programación dinámica.
    """
    sec = [int(c) for c in sec]
    L, Q, g = len(sec), inst.Q, inst.g
    if L == 0:
        return Referencia(0.0, 0, 0, 0, 0, 1, [])
    acum = np.concatenate(([0], np.cumsum(inst.q[sec])))
    tramo = {}                                  # (a, b) -> distancia de la ruta s_{a+1}..s_b
    for a in range(L):
        for b in range(a + 1, L + 1):
            tramo[a, b] = distancia_ruta(inst, dep, sec[a:b])
    factibles = []                              # (r, distancia, cortes)
    tabla = []
    for mascara in range(1 << (L - 1)):
        cortes = [0] + [t + 1 for t in range(L - 1) if mascara >> t & 1] + [L]
        pares = list(zip(cortes, cortes[1:]))
        cargas = [int(acum[b] - acum[a]) for a, b in pares]
        ok = max(cargas) <= Q
        if ok:
            factibles.append((len(pares), sum(tramo[p] for p in pares), cortes))
        if guardar_tabla:
            tabla.append((cortes, cargas, [tramo[p] for p in pares], ok))
    r_min = min(r for r, _, _ in factibles)

    def mejor(candidatas):
        costo = min(d + g * r for r, d, _ in candidatas)
        r_mejor = min(r for r, d, _ in candidatas if d + g * r <= costo + EPS)
        return costo, r_mejor

    if R >= r_min:
        R_ef = min(R, L)
        costo, r = mejor([p for p in factibles if p[0] <= R_ef])
    else:
        R_ef = r_min
        costo, r = mejor([p for p in factibles if p[0] == r_min])
    _, r_libre = mejor(factibles)
    return Referencia(costo, r, r_min, r_libre, R_ef, len(factibles), tabla)


def revisar_particion(inst: Instancia, dep: int, sec, res, nombre: str) -> list[str]:
    """Comprobaciones comunes a ambos decodificadores sobre el resultado."""
    fallos = []
    unidas = [c for ruta in res.rutas for c in ruta]
    if unidas != [int(c) for c in sec]:
        fallos.append(f"{nombre}: las rutas no reproducen la secuencia en orden")
    if res.num_rutas != len(res.rutas) or any(not ruta for ruta in res.rutas):
        fallos.append(f"{nombre}: número de rutas incoherente o ruta vacía")
    cargas = [int(inst.q[ruta].sum()) for ruta in res.rutas]
    if cargas and max(cargas) > inst.Q:
        fallos.append(f"{nombre}: ruta con carga {max(cargas)} > Q={inst.Q}")
    dist = sum(distancia_ruta(inst, dep, ruta) for ruta in res.rutas)
    if abs(dist - res.distancia) > TOL:
        fallos.append(f"{nombre}: distancia {res.distancia} vs recalculada {dist}")
    if abs(res.costo - (dist + inst.g * res.num_rutas)) > TOL:
        fallos.append(f"{nombre}: costo {res.costo} != distancia + g*r")
    return fallos


def comprobar_caso(inst: Instancia, dep: int, sec, R: int, I: tuple) -> tuple[list[str], Counter]:
    """Compara ambos decodificadores contra la enumeración completa."""
    ref = enumerar(inst, dep, sec, R)
    opt = decodificar_deposito(inst, dep, sec, "optimo", R, I)
    sim = decodificar_deposito(inst, dep, sec, "simple", R, I)
    fallos = revisar_particion(inst, dep, sec, opt, "óptimo") + \
        revisar_particion(inst, dep, sec, sim, "simple")

    # Corte óptimo.
    if abs(opt.costo - ref.costo) > TOL:
        fallos.append(f"óptimo: costo {opt.costo:.4f} vs enumeración {ref.costo:.4f}")
    if opt.num_rutas != ref.r:
        fallos.append(f"óptimo: {opt.num_rutas} rutas, la regla de desempate pide {ref.r}")
    if opt.exceso_V != max(0, ref.r_min - R):
        fallos.append(f"óptimo: exceso_V {opt.exceso_V}, esperado {max(0, ref.r_min - R)}")
    fase = FASE_CAPAS if ref.r_libre > ref.R_efectivo else FASE_SIN_LIMITE
    if opt.fase != fase:
        fallos.append(f"óptimo: {NOMBRE_FASE[opt.fase]}, se esperaba {NOMBRE_FASE[fase]}")

    # Corte simple.
    if sim.num_rutas != ref.r_min:
        fallos.append(f"simple: {sim.num_rutas} rutas pero el mínimo enumerado es {ref.r_min} (lema)")
    if sim.exceso_V != max(0, sim.num_rutas - R):
        fallos.append("simple: exceso_V incorrecto")
    for ruta, siguiente in zip(sim.rutas, sim.rutas[1:]):
        if int(inst.q[ruta].sum()) + int(inst.q[siguiente[0]]) <= inst.Q:
            fallos.append("simple: cortó aunque el siguiente cliente cabía")
            break
    if opt.costo > sim.costo + TOL:
        fallos.append(f"óptimo ({opt.costo:.4f}) peor que simple ({sim.costo:.4f})")

    st = Counter(casos=1)
    st[NOMBRE_FASE[opt.fase]] += 1
    st["respaldo P17"] += opt.exceso_V > 0
    st["óptimo < simple"] += opt.costo < sim.costo - TOL
    st["óptimo con más rutas que simple"] += opt.num_rutas > sim.num_rutas
    return fallos, st


def sortear_limite(rng, r_min: int, L: int) -> int:
    """R entre 1 y r_min + 1 (casos con límite activo, justo y holgado), o sin límite."""
    if rng.random() < 0.8:
        return int(rng.integers(1, r_min + 2))
    return L


@contextmanager
def python_puro():
    """Reemplaza temporalmente cada núcleo compilado del módulo por su versión
    en Python (py_func). Dentro de py_func, las llamadas a otros núcleos se
    resuelven en el módulo, así que también corren en Python."""
    originales = {k: v for k, v in vars(dec).items() if hasattr(v, "py_func")}
    try:
        for k, v in originales.items():
            setattr(dec, k, v.py_func)
        yield
    finally:
        for k, v in originales.items():
            setattr(dec, k, v)


def texto(st: Counter) -> str:
    claves = [k for k in ("fase 1", "fase 2", "respaldo P17", "óptimo < simple",
                          "óptimo con más rutas que simple") if k in st]
    return ", ".join(f"{k} {st[k]}" for k in claves)


def particion_texto(cortes, sec, prefijo="c") -> str:
    return " ".join("[" + ", ".join(f"{prefijo}{sec[p]}" for p in range(a, b)) + "]"
                    for a, b in zip(cortes, cortes[1:]))


# =============================================================================
# A. Ejemplo a mano
# =============================================================================
#  Depósito en el origen y clientes sobre el eje x (y = 0), así que todas las
#  distancias son enteras. Con m = 1, el cliente c_k es el nodo k.
#    cliente   c1   c2   c3   c4   c5
#    x         -2    2    6    5   -1
#    q          5    1    1    6    1        Q = 8, demanda total 14
#  Corte simple: [c1,c2,c3][c4,c5], distancia 16 + 12 = 28.
#  Mejor con 2 rutas: [c1,c2][c3,c4,c5], distancia 8 + 14 = 22.
#  Mejor con 3 rutas: [c1][c2,c3,c4][c5], distancia 4 + 12 + 2 = 18.
# =============================================================================

EJEMPLO_X = [-2, 2, 6, 5, -1]
EJEMPLO_Q = [5, 1, 1, 6, 1]
EJEMPLO_CAP = 8
EJEMPLO_SIMPLE = [[1, 2, 3], [4, 5]]
# (g, R, rutas del óptimo, costo, exceso_V, fase, costo del simple, exceso del simple)
ESCENARIOS = [
    (10, 3, [[1, 2], [3, 4, 5]], 42.0, 0, FASE_SIN_LIMITE, 48.0, 0),
    (2, 3, [[1], [2, 3, 4], [5]], 24.0, 0, FASE_SIN_LIMITE, 32.0, 0),
    (2, 2, [[1, 2], [3, 4, 5]], 26.0, 0, FASE_CAPAS, 32.0, 0),
    (2, 1, [[1, 2], [3, 4, 5]], 26.0, 1, FASE_CAPAS, 32.0, 1),
    (4, 3, [[1, 2], [3, 4, 5]], 30.0, 0, FASE_SIN_LIMITE, 36.0, 0),   # empate: gana 2 rutas
]


def instancia_ejemplo(g: float) -> Instancia:
    coords = [[0, 0]] + [[x, 0] for x in EJEMPLO_X]
    return crear_instancia(f"ejemplo_g{g}", coords, EJEMPLO_Q, EJEMPLO_CAP, g, m=1)


def particion_latex(cortes, sec) -> str:
    """[c_1,c_2] [c_3,c_4,c_5] en notación LaTeX."""
    return "\\,".join("$[" + ",".join(f"c_{{{sec[p]}}}" for p in range(a, b)) + "]$"
                       for a, b in zip(cortes, cortes[1:]))


def tablas_ejemplo_latex(ref: Referencia) -> tuple[str, str]:
    """Las dos tablas del ejemplo para el informe LNCS (sin paquetes extra):
    las 16 particiones (opcional, por espacio) y los escenarios (g, R)."""
    sec = [1, 2, 3, 4, 5]
    cabecera = "% Generado por pruebas_decodificadores.py (parte A). No editar a mano."
    filas = []
    for cortes, cargas, dists, ok in ref.tabla:
        filas.append(f"{particion_latex(cortes, sec)} & {len(cargas)} & {', '.join(map(str, cargas))} & "
                     f"{' + '.join(f'{d:g}' for d in dists)}"
                     f"{f' = {sum(dists):g}' if len(dists) > 1 else ''} & "
                     f"{'sí' if ok else 'no'} \\\\")
    particiones = "\n".join([
        cabecera,
        "\\begin{table}",
        "\\caption{Las 16 particiones de la secuencia $(c_1,\\dots,c_5)$ del ejemplo, con $Q=8$: "
        "carga y distancia de cada ruta.}",
        "\\label{tab:split-particiones}",
        "\\centering\\small",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "Partición & $r$ & Cargas & Distancia & Factible \\\\",
        "\\hline",
        *filas,
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    esc = []
    for g, R, rutas, costo, exceso, _fase, costo_s, _exceso_s in ESCENARIOS:
        part = particion_latex(np.cumsum([0] + [len(r) for r in rutas]).tolist(), sec)
        nota = f" (exceso {exceso})" if exceso else ""
        esc.append(f"{g} & {R} & {part}{nota} & {costo:g} & {costo_s:g} \\\\")
    escenarios = "\n".join([
        cabecera,
        "\\begin{table}",
        "\\caption{Corte óptimo del ejemplo según el costo fijo $g$ y el límite $R$ de rutas. "
        "El corte simple es siempre $[c_1,c_2,c_3]\\,[c_4,c_5]$.}",
        "\\label{tab:split-escenarios}",
        "\\centering\\small",
        "\\begin{tabular}{cclcc}",
        "\\hline",
        "$g$ & $R$ & Corte óptimo & Costo óptimo & Costo simple \\\\",
        "\\hline",
        *esc,
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])
    return particiones, escenarios


def parte_a(salida: Path) -> list[str]:
    fallos: list[str] = []
    sec = [1, 2, 3, 4, 5]
    print("\nA. Ejemplo a mano (Q = 8; x = -2, 2, 6, 5, -1; q = 5, 1, 1, 6, 1)")

    # A1. Tabla de las 16 particiones (con g = 0 la columna de costo es la distancia).
    ref = enumerar(instancia_ejemplo(0.0), 0, sec, 5, guardar_tabla=True)
    print(f"   {'partición':28s} {'cargas':12s} {'distancias':16s} total factible")
    for cortes, cargas, dists, ok in ref.tabla:
        print(f"   {particion_texto(cortes, sec):28s} {str(cargas):12s} "
              f"{str([int(d) for d in dists]):16s} {sum(dists):5.0f} {'sí' if ok else 'no'}")
    if ref.factibles != 13 or ref.r_min != 2:
        fallos.append(f"enumeración: {ref.factibles} factibles y r_min {ref.r_min} (esperado 13 y 2)")

    # A2. Escenarios calculados a mano.
    print(f"\n   {'g':>3s} {'R':>2s}  {'corte óptimo':26s} {'costo':>6s} {'exc':>3s} {'fase':7s}"
          f" | {'simple':>6s} {'exc':>3s}")
    for g, R, rutas, costo, exceso, fase, costo_s, exceso_s in ESCENARIOS:
        inst = instancia_ejemplo(g)
        opt = decodificar_deposito(inst, 0, sec, "optimo", R)
        sim = decodificar_deposito(inst, 0, sec, "simple", R)
        ok = (opt.rutas == rutas and abs(opt.costo - costo) < TOL and opt.exceso_V == exceso
              and opt.fase == fase and sim.rutas == EJEMPLO_SIMPLE
              and abs(sim.costo - costo_s) < TOL and sim.exceso_V == exceso_s)
        cortes = np.cumsum([0] + [len(r) for r in opt.rutas]).tolist()
        print(f"   {g:3g} {R:2d}  {particion_texto(cortes, sec):26s} {opt.costo:6.1f} "
              f"{opt.exceso_V:3d} {NOMBRE_FASE[opt.fase]:7s} | {sim.costo:6.1f} {sim.exceso_V:3d}"
              f"  {'OK' if ok else 'FALLA'}")
        if not ok:
            fallos.append(f"escenario g={g}, R={R}: óptimo {opt}, simple {sim}")
        # La enumeración también debe coincidir con el valor a mano.
        ref_g = enumerar(inst, 0, sec, R)
        if abs(ref_g.costo - costo) > TOL or ref_g.r != len(rutas):
            fallos.append(f"escenario g={g}, R={R}: la enumeración da {ref_g.costo}")

    # A3. Casos borde y validaciones.
    antes = len(fallos)
    inst = instancia_ejemplo(2.0)
    for metodo in ("optimo", "simple"):
        vacia = decodificar_deposito(inst, 0, [], metodo)
        if (vacia.num_rutas, vacia.costo, vacia.rutas) != (0, 0.0, []):
            fallos.append(f"{metodo}: la secuencia vacía no da 0 rutas")
        uno = decodificar_deposito(inst, 0, [4], metodo)      # c4: q = 6, ruta 0 -> 5 -> 0
        if uno.rutas != [[4]] or abs(uno.costo - (10 + 2)) > TOL:
            fallos.append(f"{metodo}: un solo cliente mal decodificado ({uno})")
    lleno = crear_instancia("lleno", [[0, 0], [3, 4], [6, 8]], [8, 8], 8, 1.0, m=1)
    res = decodificar_deposito(lleno, 0, [1, 2], "optimo", 2)  # q = Q: una ruta por cliente
    if res.rutas != [[1], [2]] or abs(res.costo - (10 + 20 + 2)) > TOL:
        fallos.append(f"clientes con q = Q mal decodificados ({res})")
    invalidas = {"cliente repetido": (0, [1, 2, 1]), "nodo que no es cliente": (0, [0, 1]),
                 "depósito inválido": (3, [1, 2])}
    grande = crear_instancia("grande", [[0, 0], [1, 0]], [9], 8, 0.0, m=1)
    for nombre, (dep, s) in invalidas.items():
        try:
            decodificar_deposito(inst, dep, s)
            fallos.append(f"validación: no detectó {nombre}")
        except ValueError:
            pass
    try:
        decodificar_deposito(grande, 0, [1])
        fallos.append("validación: no detectó q > Q")
    except ValueError:
        pass
    print("   casos borde y validaciones:", "OK" if len(fallos) == antes else "FALLA")

    particiones, escenarios = tablas_ejemplo_latex(ref)
    (salida / "tabla_ejemplo_particiones.tex").write_text(particiones, encoding="utf-8")
    (salida / "tabla_ejemplo_escenarios.tex").write_text(escenarios, encoding="utf-8")
    print(f"   tablas LaTeX escritas en {salida}: tabla_ejemplo_particiones.tex, "
          "tabla_ejemplo_escenarios.tex")
    return fallos


# =============================================================================
# B. Enumeración en instancias sintéticas
# =============================================================================

def instancias_sinteticas(rng) -> list[Instancia]:
    """Siete familias que cubren los casos difíciles para la programación dinámica."""
    m, n = 3, 40
    N = m + n
    insts = []
    coords = rng.uniform(0, 100, (N, 2))
    insts.append(crear_instancia("uniforme", coords, rng.integers(1, 21, n), 60, 25.0, m))
    centros = rng.uniform(0, 100, (4, 2))
    agrup = np.vstack([rng.uniform(0, 100, (m, 2)),
                       centros[rng.integers(0, 4, n)] + rng.normal(0, 4, (n, 2))])
    bimodal = np.where(rng.random(n) < 0.7, rng.integers(1, 6, n), rng.integers(20, 51, n))
    insts.append(crear_instancia("agrupada_g0", agrup, bimodal, 100, 0.0, m))
    asim = np.round(matriz_distancias_coords(coords) + rng.uniform(0, 15, (N, N)), 1)
    np.fill_diagonal(asim, 0.0)
    insts.append(crear_instancia("asimetrica", coords, rng.integers(1, 21, n), 50, 10.5, m, D=asim))
    insts.append(crear_instancia("g_alto", coords, rng.integers(1, 21, n), 80, 500.0, m))
    recta = np.column_stack([rng.integers(-10, 11, N), np.zeros(N)])
    insts.append(crear_instancia("recta_empates", recta, rng.integers(1, 7, n), 10, 2.0, m))
    puntos = rng.uniform(0, 50, (6, 2))
    mismo = np.vstack([rng.uniform(0, 50, (m, 2)), puntos[rng.integers(0, 6, n)]])
    insts.append(crear_instancia("mismo_punto", mismo, rng.integers(1, 11, n), 30, 5.25, m))
    # Demandas grandes frente a Q y g bajo: el límite de rutas se activa más seguido (fase 2).
    insts.append(crear_instancia("q_grande_g_bajo", rng.uniform(0, 100, (N, 2)),
                                 rng.integers(4, 16, n), 25, 0.5, m))
    return insts


def parte_b(casos: int, lmax: int, rng) -> tuple[list[str], list[tuple]]:
    print(f"\nB. Enumeración: {casos} casos con L entre 1 y {lmax}")
    insts = instancias_sinteticas(rng)
    datos = {inst.nombre: datos_instancia(inst) for inst in insts}
    fallos: list[str] = []
    por_familia: dict[str, Counter] = {inst.nombre: Counter() for inst in insts}
    guardados = []                              # casos que reutiliza la parte C
    t0 = time.perf_counter()
    for t in range(casos):
        inst = insts[t % len(insts)]
        dep = int(rng.integers(inst.m))
        L = int(rng.integers(1, lmax + 1))
        sec = rng.choice(np.arange(inst.m, inst.N), size=L, replace=False)
        R = sortear_limite(rng, rutas_minimas_py(inst, sec), L)
        f, st = comprobar_caso(inst, dep, sec, R, datos[inst.nombre])
        por_familia[inst.nombre] += st
        if f:
            fallos += [f"{inst.nombre} caso {t} (dep {dep}, R {R}, sec {sec.tolist()}): {x}" for x in f]
        if t < 420:
            guardados.append((inst, dep, sec, R))
    for nombre, st in por_familia.items():
        print(f"   {nombre:16s} {st['casos']:5d} casos | {texto(st)}")
    total = sum(por_familia.values(), Counter())
    print(f"   total: {'OK' if not fallos else f'{len(fallos)} FALLOS'} | {texto(total)} "
          f"[{time.perf_counter() - t0:.1f} s]")
    return fallos, guardados


# =============================================================================
# C. Núcleos compilados = Python puro
# =============================================================================

def ejecutar_nucleos(inst, dep, sec, R, I) -> list[tuple]:
    """Corre ambos núcleos (a través del módulo, para que python_puro surta efecto)."""
    salida = []
    for nucleo in (dec.corte_optimo, dec.corte_simple):
        cortes = np.zeros(len(sec) + 1, dtype=np.int64)
        r, dist, costo, exceso, fase = nucleo(dep, np.asarray(sec, dtype=np.int64), R, I, cortes)
        salida.append((int(r), float(dist), float(costo), int(exceso), int(fase),
                       cortes[:int(r) + 1].tolist()))
    return salida


def parte_c(guardados, rng) -> list[str]:
    print("\nC. Núcleos compilados = Python puro")
    if not NUMBA_DISPONIBLE:
        print("   omitida: Numba no está instalada (los núcleos ya son Python)")
        return []
    # Además de los casos cortos de B, secuencias largas en una instancia de 300 clientes.
    m, n = 4, 300
    larga = crear_instancia("larga", rng.uniform(0, 1000, (m + n, 2)), rng.integers(1, 21, n),
                            100, 40.0, m)
    casos = list(guardados)
    for _ in range(40):
        L = int(rng.integers(50, n + 1))
        sec = rng.choice(np.arange(m, m + n), size=L, replace=False)
        r_min = rutas_minimas_py(larga, sec)
        casos.append((larga, int(rng.integers(m)), sec, int(rng.choice([r_min - 1, r_min, r_min + 2, L]))))
    compilados = [ejecutar_nucleos(i, d, s, R, datos_instancia(i)) for i, d, s, R in casos]
    with python_puro():
        puros = [ejecutar_nucleos(i, d, s, R, datos_instancia(i)) for i, d, s, R in casos]
    fallos = []
    fases = Counter()
    for k, (a, b) in enumerate(zip(compilados, puros)):
        fases[NOMBRE_FASE[a[0][4]]] += 1
        if a != b:
            fallos.append(f"caso {k}: compilado {a} vs Python {b}")
    print(f"   {len(casos)} casos ({len(casos) - 40} cortos y 40 largos, "
          f"{', '.join(f'{k} {v}' for k, v in sorted(fases.items()))}): "
          f"{'idénticos' if not fallos else f'{len(fallos)} DIFERENCIAS'}")
    return fallos


# =============================================================================
# D. Instancias del reto y soluciones de Hexaly (solo en el equipo del autor)
# =============================================================================

def vecino_mas_cercano(inst: Instancia, dep: int, clientes) -> list[int]:
    """Orden de vecino más cercano desde el depósito (solo para medir D3)."""
    pendientes = np.array(sorted(clientes), dtype=np.int64)
    orden, actual = [], dep
    while pendientes.size:
        k = int(np.argmin(inst.D[actual, pendientes]))
        actual = int(pendientes[k])
        orden.append(actual)
        pendientes = np.delete(pendientes, k)
    return orden


def medir_us(funcion, repeticiones: int) -> float:
    funcion()                                   # calentamiento (incluye compilar)
    t = time.perf_counter()
    for _ in range(repeticiones):
        funcion()
    return (time.perf_counter() - t) / repeticiones * 1e6


def parte_d(args, rng) -> list[str]:
    archivos = sorted(args.instancias.glob("*.txt")) if args.instancias.is_dir() else []
    if not archivos:
        print(f"\nD. Omitida: no hay instancias en {args.instancias}")
        return []
    fallos_total: list[str] = []
    filas_csv = []
    for ruta_inst in archivos:
        inst = leer_instancia(ruta_inst)
        I = datos_instancia(inst)
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m}, Q={inst.Q}, g={inst.g:g})")
        fila = {"instancia": inst.nombre, "n": inst.n, "m": inst.m}
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        gran = secuencias_desde_solucion(hexaly) if hexaly else {}

        # D1. Enumeración con subsecuencias reales.
        fallos, st = [], Counter()
        for t in range(args.casos_reales):
            if gran and t % 2 == 0:             # ventana de una gran ruta de Hexaly
                dep = int(rng.choice(sorted(gran)))
                G = gran[dep]
                L = int(rng.integers(1, min(args.lmax, len(G)) + 1))
                ini = int(rng.integers(0, len(G) - L + 1))
                sec = np.array(G[ini:ini + L], dtype=np.int64)
            else:                               # muestra al azar desde un depósito al azar
                dep = int(rng.integers(inst.m))
                L = int(rng.integers(1, args.lmax + 1))
                sec = rng.choice(np.arange(inst.m, inst.N), size=L, replace=False)
            R = sortear_limite(rng, rutas_minimas_py(inst, sec), L)
            f, s = comprobar_caso(inst, dep, sec, R, I)
            st += s
            fallos += [f"D1 caso {t}: {x}" for x in f]
        print(f"   D1 enumeración ({args.casos_reales} subsecuencias): "
              f"{'OK' if not fallos else fallos[:3]} | {texto(st)}")
        fallos_total += fallos

        if hexaly is None:
            print("   D2/D3 omitidas: sin solución de Hexaly")
            continue

        # D2. Rutas de Hexaly como secuencia.
        fallos = []
        mejorados, iguales = 0, 0
        for dep, G in sorted(gran.items()):
            rutas_hex = [r for r in hexaly.rutas_no_vacias() if r.deposito == dep]
            costo_hex = sum(r.dist for r in rutas_hex) + inst.g * len(rutas_hex)
            opt = decodificar_deposito(inst, dep, G, "optimo", I=I)
            sim = decodificar_deposito(inst, dep, G, "simple", I=I)
            if opt.costo > costo_hex + TOL:
                fallos.append(f"depósito {dep + 1}: óptimo {opt.costo:.2f} > Hexaly {costo_hex:.2f}")
            mejorados += opt.costo < costo_hex - TOL
            iguales += abs(opt.costo - costo_hex) <= TOL
            if sim.num_rutas > len(rutas_hex):
                fallos.append(f"depósito {dep + 1}: simple usa {sim.num_rutas} rutas > Hexaly "
                              f"{len(rutas_hex)} (contradice el lema)")
            if opt.exceso_V or sim.exceso_V:
                fallos.append(f"depósito {dep + 1}: exceso de V con la secuencia de Hexaly")
        costos = {"hexaly": hexaly.costo()}
        for metodo in ("optimo", "simple"):
            sol, _ = decodificar(inst, gran, metodo)
            propio = verificar_solucion(sol)
            archivo = args.salida / f"{inst.nombre}_hexaly_recortada_{metodo}.sol.txt"
            costo = escribir_solucion(sol, archivo, etiqueta=f"UNAL decodificador {metodo}")
            oficial = verificar_oficial(ruta_inst, archivo)
            costos[metodo] = costo
            if not propio.factible:
                fallos.append(f"{metodo}: verificador propio {propio.errores[:2]}")
            if oficial is not None and not oficial.feasible:
                fallos.append(f"{metodo}: verificador oficial {oficial.errors[:2]}")
            costos[f"oficial_{metodo}"] = None if oficial is None else oficial.feasible
        if costos["optimo"] > costos["hexaly"] + TOL:
            fallos.append("el costo total del óptimo supera al de Hexaly")
        print(f"   D2 rutas de Hexaly recortadas: {'OK' if not fallos else fallos[:3]} | "
              f"Hexaly {costos['hexaly']:.2f}, óptimo {costos['optimo']:.2f}, "
              f"simple {costos['simple']:.2f} | depósitos iguales {iguales}, mejorados {mejorados} "
              f"| oficial: óptimo {costos['oficial_optimo']}, simple {costos['oficial_simple']}")
        fallos_total += fallos
        fila.update(costo_hexaly=round(costos["hexaly"], 2), recorte_optimo=round(costos["optimo"], 2),
                    recorte_simple=round(costos["simple"], 2), depositos_hexaly=len(gran),
                    depositos_mejorados=mejorados)

        # D3. Reordenamientos: ¿se puede cumplir V_i con ese orden?
        st = Counter()
        holguras = []
        for dep, G in sorted(gran.items()):
            V = int(inst.V[dep])
            ordenes = [("vmc", vecino_mas_cercano(inst, dep, G))]
            ordenes += [("barajada", rng.permutation(G).tolist()) for _ in range(args.barajadas)]
            for tipo, sec in ordenes:
                opt = decodificar_deposito(inst, dep, sec, "optimo", I=I)
                st[f"{tipo}_total"] += 1
                st[f"{tipo}_respaldo"] += opt.exceso_V > 0
                st[f"{tipo}_fase2"] += opt.fase == FASE_CAPAS
                st[f"{tipo}_exceso_max"] = max(st[f"{tipo}_exceso_max"], opt.exceso_V)
            holguras.append(V - sum(1 for r in hexaly.rutas_no_vacias() if r.deposito == dep))
        st["holgura_min_hexaly"] = min(holguras)       # V_i - rutas que usa Hexaly en i
        dep_largo = max(gran, key=lambda d: len(gran[d]))
        sec = np.array(vecino_mas_cercano(inst, dep_largo, gran[dep_largo]), dtype=np.int64)
        cortes = np.zeros(sec.size + 1, dtype=np.int64)
        V = int(inst.V[dep_largo])
        r_min = int(dec.rutas_minimas(sec, inst.q, inst.Q))
        reps = args.repeticiones
        t_sim = medir_us(lambda: dec.corte_simple(dep_largo, sec, V, I, cortes), reps)
        t_opt = medir_us(lambda: dec.corte_optimo(dep_largo, sec, V, I, cortes), reps)
        R_cap = min(max(V, r_min), int(sec.size))   # peor caso: fase 2 con todas las capas
        t_cap = medir_us(lambda: dec._fase_capas(dep_largo, sec, R_cap, I, cortes), reps)
        print(f"   D3 vecino más cercano: respaldo {st['vmc_respaldo']}/{st['vmc_total']} depósitos "
              f"(exceso máx {st['vmc_exceso_max']}), fase 2 en {st['vmc_fase2']} | barajadas: "
              f"respaldo {st['barajada_respaldo']}/{st['barajada_total']} (exceso máx "
              f"{st['barajada_exceso_max']}) | holgura mínima V_i - rutas de Hexaly: "
              f"{st['holgura_min_hexaly']}")
        print(f"      tiempo en la secuencia más larga (L={sec.size}, V={V}, r_min={r_min}): "
              f"simple {t_sim:.1f} µs, óptimo {t_opt:.1f} µs, fase 2 forzada con R={R_cap} "
              f"{t_cap:.1f} µs (peor caso)")
        fila.update(vmc_respaldo=st["vmc_respaldo"], vmc_depositos=st["vmc_total"],
                    barajadas_respaldo=st["barajada_respaldo"], barajadas_total=st["barajada_total"],
                    holgura_min_hexaly=st["holgura_min_hexaly"], L_max=int(sec.size),
                    us_simple=round(t_sim, 2), us_optimo=round(t_opt, 2),
                    us_fase2_forzada=round(t_cap, 2))
        filas_csv.append(fila)

    if filas_csv:
        archivo = args.salida / "decodificadores_resumen.csv"
        campos = list(dict.fromkeys(k for fila in filas_csv for k in fila))
        with open(archivo, "w", newline="", encoding="utf-8") as fh:
            escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(filas_csv)
        print(f"\n   resumen escrito en {archivo}")
    return fallos_total


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de los decodificadores (etapa 2, paso 1)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa2"))
    ap.add_argument("--casos", type=int, default=3500, help="casos sintéticos de la parte B")
    ap.add_argument("--casos-reales", type=int, default=200, help="subsecuencias por instancia (D1)")
    ap.add_argument("--lmax", type=int, default=14, help="largo máximo para enumerar")
    ap.add_argument("--barajadas", type=int, default=20, help="permutaciones por depósito (D3)")
    ap.add_argument("--repeticiones", type=int, default=200, help="repeticiones para medir tiempos")
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")

    resultado = {}
    resultado["A"] = parte_a(args.salida)
    fallos_b, guardados = parte_b(args.casos, args.lmax, rng)
    resultado["B"] = fallos_b
    resultado["C"] = parte_c(guardados, rng)
    resultado["D"] = parte_d(args, rng)

    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
