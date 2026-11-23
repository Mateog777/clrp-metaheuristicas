# =============================================================================
#  pruebas_constructiva.py — Validación de la heurística constructiva
#  (etapa 2, paso 2; punto 1 de la checklist oficial de la etapa 2)
#
#  Parte A (no necesita archivos):
#   A1. Casos diseñados a mano, uno por mecanismo: cada escalón de la
#       escalera de P24 (vmc, vmc_capacidad, ffd), la reasignación de P25
#       hacia un depósito abierto y abriendo uno nuevo, la apertura de P23
#       durante la asignación y el error de P23 cuando nada cabe.
#   A2. Instancias aleatorias con distintas holguras de W y V: con ambos
#       decodificadores la solución es factible (verificador propio), la
#       escalera y los depósitos son los mismos, el corte óptimo nunca cuesta
#       más que el simple, y dos corridas dan exactamente la misma solución.
#
#  Parte B (instancias y soluciones de Hexaly, en tu equipo):
#   Para cada instancia y cada decodificador: factibilidad con el verificador
#   propio y el oficial, determinismo, tiempo, depósitos (P01, extra, usados
#   y los de Hexaly), escalones usados, clientes movidos, costo y brecha
#   frente a Hexaly. Escribe las soluciones y --salida/constructiva.csv.
#
#  Uso (desde la raíz del proyecto):
#    python src/pruebas_constructiva.py --instancias data/instances --hexaly data/hexaly --salida results/etapa2
#  Código de salida 1 si alguna prueba falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from clrp_base import (Instancia, escribir_solucion, leer_instancia, leer_solucion,
                       matriz_distancias_coords, verificar_oficial, verificar_solucion)
from clrp_constructiva import ESCALONES, ConstructivaError, constructiva
from clrp_estado import NUMBA_DISPONIBLE
from pruebas_etapa1 import buscar_solucion_hexaly

SEMILLA = 2026
TOL = 1e-6


def crear_instancia(nombre, coords_dep, coords_cli, q, Q, g=0.0, f=None, W=None, V=None) -> Instancia:
    """Instancia en memoria con depósitos y clientes dados por coordenadas."""
    coords = np.vstack([np.asarray(coords_dep, float), np.asarray(coords_cli, float)])
    m, n = len(coords_dep), len(coords_cli)
    return Instancia(
        nombre=nombre, m=m, n=n, Q=int(Q), g=float(g), formato="COORDS", coords=coords,
        f=np.asarray(f if f is not None else [1.0] * m, dtype=float),
        W=np.asarray(W if W is not None else [10_000] * m, dtype=np.int64),
        V=np.asarray(V if V is not None else [n] * m, dtype=np.int64),
        q=np.concatenate([np.zeros(m, np.int64), np.asarray(q, np.int64)]),
        D=matriz_distancias_coords(coords))


def firma(sol) -> list:
    """Rutas como lista ordenable, para comparar soluciones exactamente."""
    return sorted((d, tuple(c)) for d, c in sol.como_ids())


# =============================================================================
# A1. Casos diseñados a mano
# =============================================================================
#  Un depósito en el origen, Q = 10 y V = 2, salvo que se indique otra cosa.
#  Clientes sobre el eje x en x = 1, 2, 3, 4 (nodos 1..4).
#   - vmc:            q = 3, 3, 3        una ruta, sin problema.
#   - vmc_capacidad:  q = 6, 6, 4, 4     el orden 1,2,3,4 necesita 3 rutas
#                     ([6] [6,4] [4]); el voraz con capacidad arma
#                     [6,4] [6,4] (x = 1,3 y x = 2,4).
#   - ffd:            q = 6, 3, 7, 4     el orden y el voraz dan [6,3] [7] [4];
#                     FFD empaca [7,3] [6,4].
# =============================================================================

def casos_a_mano() -> list[str]:
    fallos = []
    print("\nA1. Casos diseñados a mano")
    linea = [[1, 0], [2, 0], [3, 0], [4, 0]]
    for esperado, q in (("vmc", [3, 3, 3]), ("vmc_capacidad", [6, 6, 4, 4]), ("ffd", [6, 3, 7, 4])):
        inst = crear_instancia(esperado, [[0, 0]], linea[:len(q)], q, 10, V=[2])
        sol, res = constructiva(inst)
        ok = verificar_solucion(sol).factible and res.escalon == {0: esperado}
        print(f"   escalón {esperado:14s}: {'OK' if ok else 'FALLA'} | rutas {sol.como_ids()}")
        if not ok:
            fallos.append(f"escalón {esperado}: {res.escalon}, rutas {sol.como_ids()}")

    # P25 hacia un depósito abierto. A en (0,0) y B en (100,0), ambos con V = 2.
    # Tres clientes de q = 6 junto a A (x = 1, 2, 3) y uno de q = 4 junto a B.
    # Demanda 22: P01 abre A (cap 20 < 24,2) y B. A recibe los tres de 6, que
    # no caben en 2 vehículos ni con FFD; el más barato de mover es el de x = 3
    # (D[B,c] - D[A,c] = 97 - 3 = 94) y pasa a B.
    inst = crear_instancia("p25_abierto", [[0, 0], [100, 0]], [[1, 0], [2, 0], [3, 0], [99, 0]],
                           [6, 6, 6, 4], 10, f=[1.0, 2.0], W=[1000, 1000], V=[2, 2])
    sol, res = constructiva(inst)
    rutas_b = sorted(c for d, cl in sol.como_ids() if d == 2 for c in cl)
    ok = verificar_solucion(sol).factible and res.movidos == 1 and not res.aperturas_extra \
        and rutas_b == [5, 6]          # ids de archivo: x = 3 es el 5, x = 99 es el 6
    print(f"   P25 hacia depósito abierto: {'OK' if ok else 'FALLA'} | movidos {res.movidos}, "
          f"rutas {sol.como_ids()}")
    if not ok:
        fallos.append(f"P25 abierto: movidos {res.movidos}, extra {res.aperturas_extra}, {sol.como_ids()}")

    # P25 abriendo un depósito: sin el cliente de B, la demanda es 18 y P01 solo abre A.
    inst = crear_instancia("p25_abre", [[0, 0], [100, 0]], [[1, 0], [2, 0], [3, 0]],
                           [6, 6, 6], 10, f=[1.0, 2.0], W=[1000, 1000], V=[2, 2])
    sol, res = constructiva(inst)
    ok = verificar_solucion(sol).factible and res.movidos == 1 and res.aperturas_extra == [1] \
        and res.abiertos_p01 == [0]
    print(f"   P25 abriendo un depósito:   {'OK' if ok else 'FALLA'} | P01 {res.abiertos_p01}, "
          f"extra {res.aperturas_extra}, movidos {res.movidos}")
    if not ok:
        fallos.append(f"P25 abre: P01 {res.abiertos_p01}, extra {res.aperturas_extra}")

    # P23: tres depósitos con W = 10 y clientes de q = 6. P01 abre A y B
    # (20 >= 19,8); el tercer cliente ya no cabe en ninguno y se abre C.
    deps = [[0, 0], [10, 0], [5, 10]]
    clientes = [[1, 1], [9, 1], [5, 2]]
    inst = crear_instancia("p23", deps, clientes, [6, 6, 6], 10, f=[1.0, 2.0, 3.0],
                           W=[10, 10, 10], V=[2, 2, 2])
    sol, res = constructiva(inst)
    ok = verificar_solucion(sol).factible and res.abiertos_p01 == [0, 1] and res.aperturas_extra == [2]
    print(f"   P23 abre durante la asignación: {'OK' if ok else 'FALLA'} | P01 {res.abiertos_p01}, "
          f"extra {res.aperturas_extra}")
    if not ok:
        fallos.append(f"P23: P01 {res.abiertos_p01}, extra {res.aperturas_extra}")

    # P23 sin salida: solo A y B; el tercer cliente no cabe en ninguna parte.
    inst = crear_instancia("p23_error", deps[:2], clientes, [6, 6, 6], 10, f=[1.0, 2.0],
                           W=[10, 10], V=[2, 2])
    try:
        constructiva(inst)
        fallos.append("P23: no lanzó ConstructivaError cuando nada cabe")
        print("   P23 sin salida: FALLA (no hubo error)")
    except ConstructivaError as exc:
        print(f"   P23 sin salida: OK (error esperado: {exc})")
    return fallos


# =============================================================================
# A2. Instancias aleatorias
# =============================================================================

def instancia_aleatoria(rng, k: int) -> Instancia:
    """Instancia al azar con holguras de W y V entre 0,40 y 0,85 (como las del reto)."""
    m, n = int(rng.integers(4, 11)), int(rng.integers(30, 121))
    if rng.random() < 0.5:
        coords_cli = rng.uniform(0, 100, (n, 2))
    else:                                            # agrupados
        centros = rng.uniform(10, 90, (int(rng.integers(2, 6)), 2))
        coords_cli = centros[rng.integers(0, len(centros), n)] + rng.normal(0, 5, (n, 2))
    q = rng.integers(1, 21, n)
    Q = int(rng.choice([40, 60, 80]))
    rho_w, rho_v = (float(x) for x in rng.choice([0.40, 0.65, 0.85], size=2))
    reparto = rng.dirichlet(np.ones(m))
    W = np.maximum(np.ceil(reparto * q.sum() / rho_w).astype(np.int64), Q)
    V = np.maximum(np.round(reparto * q.sum() / (rho_v * Q)).astype(np.int64), 1)
    return crear_instancia(f"aleatoria_{k}", rng.uniform(0, 100, (m, 2)), coords_cli, q, Q,
                           g=round(float(rng.uniform(0, 40)), 2),
                           f=np.round(rng.uniform(300, 3000, m), 2), W=W, V=V)


def aleatorias(n_inst: int, rng) -> list[str]:
    fallos = []
    print(f"\nA2. {n_inst} instancias aleatorias")
    totales = {e: 0 for e in ESCALONES} | {"extra": 0, "movidos": 0}
    for k in range(n_inst):
        inst = instancia_aleatoria(rng, k)
        try:
            sol_o, res_o = constructiva(inst, "optimo")
            sol_o2, _ = constructiva(inst, "optimo")
            sol_s, res_s = constructiva(inst, "simple")
        except ConstructivaError as exc:
            fallos.append(f"{inst.nombre}: {exc}")
            continue
        problemas = []
        for nombre, sol in (("óptimo", sol_o), ("simple", sol_s)):
            v = verificar_solucion(sol)
            if not v.factible:
                problemas.append(f"{nombre} infactible: {v.errores[:2]}")
        if firma(sol_o) != firma(sol_o2):
            problemas.append("dos corridas dieron soluciones distintas")
        if res_o.escalon != res_s.escalon or sol_o.depositos_abiertos() != sol_s.depositos_abiertos():
            problemas.append("los dos decodificadores siguieron flujos distintos")
        if sol_o.costo() > sol_s.costo() + TOL:
            problemas.append(f"óptimo {sol_o.costo():.2f} > simple {sol_s.costo():.2f}")
        fallos += [f"{inst.nombre}: {p}" for p in problemas]
        for e, v in res_o.conteo_escalones().items():
            totales[e] += v
        totales["extra"] += len(res_o.aperturas_extra)
        totales["movidos"] += res_o.movidos
    print(f"   {'OK' if not fallos else f'{len(fallos)} FALLOS'} | depósitos por escalón: "
          f"vmc {totales['vmc']}, vmc_capacidad {totales['vmc_capacidad']}, ffd {totales['ffd']} | "
          f"aperturas extra {totales['extra']}, clientes movidos {totales['movidos']}")
    return fallos


# =============================================================================
# B. Instancias del reto
# =============================================================================

def parte_b(args) -> list[str]:
    archivos = sorted(args.instancias.glob("*.txt")) if args.instancias.is_dir() else []
    if not archivos:
        print(f"\nB. Omitida: no hay instancias en {args.instancias}")
        return []
    print("\nB. Instancias del reto")
    print(f"   {'instancia':32s} {'corte':6s} {'costo':>9s} {'brecha':>7s} {'dep P01+extra/usados/Hex':>25s} "
          f"{'escalones v/vc/ffd':>18s} {'mov':>3s} {'seg':>5s}  verificación")
    fallos, filas = [], []
    for ruta_inst in archivos:
        inst = leer_instancia(ruta_inst)
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        costo_hex = hexaly.costo() if hexaly else None
        dep_hex = len(hexaly.depositos_abiertos()) if hexaly else None
        for metodo in ("optimo", "simple"):
            try:
                sol, res = constructiva(inst, metodo)
                sol2, _ = constructiva(inst, metodo)
            except ConstructivaError as exc:
                fallos.append(f"{inst.nombre} ({metodo}): {exc}")
                print(f"   {inst.nombre:32s} {metodo:6s} ERROR: {exc}")
                continue
            propio = verificar_solucion(sol)
            archivo = args.salida / f"{inst.nombre}_constructiva_{metodo}.sol.txt"
            costo = escribir_solucion(sol, archivo, etiqueta=f"UNAL constructiva {metodo}")
            oficial = verificar_oficial(ruta_inst, archivo)
            problemas = []
            if not propio.factible:
                problemas.append(f"verificador propio: {propio.errores[:2]}")
            if oficial is not None and not oficial.feasible:
                problemas.append(f"verificador oficial: {oficial.errors[:2]}")
            if firma(sol) != firma(sol2):
                problemas.append("no es determinista")
            if res.tiempo > args.tiempo_max:
                problemas.append(f"tardó {res.tiempo:.1f} s (> {args.tiempo_max} s)")
            fallos += [f"{inst.nombre} ({metodo}): {p}" for p in problemas]
            brecha = None if costo_hex is None else 100 * (costo - costo_hex) / costo_hex
            esc = res.conteo_escalones()
            usados = len(sol.depositos_abiertos())
            texto_brecha = "   -   " if brecha is None else f"{brecha:6.1f}%"
            print(f"   {inst.nombre:32s} {metodo:6s} {costo:9.2f} {texto_brecha} "
                  f"{len(res.abiertos_p01):>12d}+{len(res.aperturas_extra)}/{usados}/"
                  f"{'-' if dep_hex is None else dep_hex} "
                  f"{esc['vmc']:>10d}/{esc['vmc_capacidad']}/{esc['ffd']} {res.movidos:3d} "
                  f"{res.tiempo:5.2f}  propio {propio.factible}, oficial "
                  f"{None if oficial is None else oficial.feasible}"
                  f"{'' if not problemas else '  FALLA'}")
            filas.append({
                "instancia": inst.nombre, "n": inst.n, "m": inst.m, "corte": metodo,
                "costo": round(costo, 2), "costo_hexaly": None if costo_hex is None else round(costo_hex, 2),
                "brecha_pct": None if brecha is None else round(brecha, 2),
                "depositos_p01": len(res.abiertos_p01), "aperturas_extra": len(res.aperturas_extra),
                "depositos_usados": usados, "depositos_hexaly": dep_hex,
                "rutas": sol.num_rutas(), "rutas_hexaly": None if hexaly is None else hexaly.num_rutas(),
                "escalon_vmc": esc["vmc"], "escalon_vmc_capacidad": esc["vmc_capacidad"],
                "escalon_ffd": esc["ffd"], "clientes_movidos": res.movidos,
                "segundos": round(res.tiempo, 3), "factible_propio": propio.factible,
                "factible_oficial": None if oficial is None else oficial.feasible,
            })
    if filas:
        archivo = args.salida / "constructiva.csv"
        with open(archivo, "w", newline="", encoding="utf-8") as fh:
            escritor = csv.DictWriter(fh, fieldnames=list(filas[0]), lineterminator="\n")
            escritor.writeheader()
            escritor.writerows(filas)
        print(f"\n   resumen escrito en {archivo}")
    return fallos


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de la heurística constructiva (etapa 2, paso 2)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa2"))
    ap.add_argument("--aleatorias", type=int, default=60, help="instancias aleatorias de A2")
    ap.add_argument("--tiempo-max", type=float, default=10.0,
                    help="segundos máximos por constructiva en B (la checklist pide 'en segundos')")
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")

    resultado = {"A1": casos_a_mano(),
                 "A2": aleatorias(args.aleatorias, np.random.default_rng(SEMILLA)),
                 "B": parte_b(args)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
