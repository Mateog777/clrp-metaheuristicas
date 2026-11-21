# =============================================================================
#  pruebas_estado.py — Validación de la representación por arreglos (Estado)
#  y de las listas de vecinos
#
#  A. Ida y vuelta con la solución de Hexaly: Solucion -> Estado -> Solucion.
#     El Estado debe ser coherente, tener el mismo costo, excesos en cero, y la
#     solución devuelta debe tener las mismas rutas y pasar el verificador
#     oficial.
#  B. Ida y vuelta con soluciones aleatorias (factibles e infactibles, con
#     rutas de hasta 2Q): el costo del Estado debe coincidir con el costo
#     recalculado desde cero por el verificador propio, y cada exceso del
#     Estado debe ser > 0 exactamente cuando el verificador reporta esa
#     restricción violada. También se prueban copia() y copiar_desde().
#  C. Listas de vecinos contra una búsqueda por fuerza bruta.
#
#  Uso:
#    python pruebas_estado.py --instancias data/instances --hexaly data/hexaly \
#                             --salida results/etapa1
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from clrp_base import (Solucion, costo_desde_cero, escribir_solucion, leer_instancia,
                       leer_solucion, verificar, verificar_oficial)
from clrp_estado import NUMBA_DISPONIBLE, Estado, listas_vecinos, recalcular_todo
from pruebas_etapa1 import buscar_solucion_hexaly

SEMILLA = 2026
SOLUCIONES_ALEATORIAS = 20
K_VECINOS = 25


def mismas_rutas(a: Solucion, b: Solucion) -> bool:
    """Compara dos soluciones como conjuntos de (depósito, secuencia)."""
    return sorted((d, tuple(c)) for d, c in a.como_ids()) == \
        sorted((d, tuple(c)) for d, c in b.como_ids())


def solucion_aleatoria(inst, rng: np.random.Generator) -> Solucion:
    """Permutación aleatoria de clientes cortada en rutas con depósitos al azar.

    El límite de carga por ruta se sortea entre Q, 1.5Q y 2Q, así que aparecen
    rutas sobrecargadas; los depósitos se eligen al azar, así que también
    aparecen excesos de W y V. Sirve para probar el caso infactible.
    """
    abiertos = rng.choice(inst.m, size=int(rng.integers(1, inst.m + 1)), replace=False)
    limite = inst.Q * float(rng.choice([1.0, 1.0, 1.5, 2.0]))
    sol, ruta, carga = Solucion(inst), [], 0
    for c in rng.permutation(np.arange(inst.m, inst.N)).tolist():
        if ruta and (carga + inst.q[c] > limite or rng.random() < 0.05):
            sol.agregar_ruta(int(rng.choice(abiertos)), ruta)
            ruta, carga = [], 0
        ruta.append(c)
        carga += int(inst.q[c])
    sol.agregar_ruta(int(rng.choice(abiertos)), ruta)
    return sol


# -----------------------------------------------------------------------------
def prueba_hexaly(inst, ruta_inst: Path, ruta_hex: Path, salida: Path) -> list[str]:
    fallos = []
    sol = leer_solucion(ruta_hex).a_solucion(inst)
    est = Estado.desde_solucion(sol)
    fallos += est.revisar()
    if abs(est.costo() - sol.costo()) > 1e-6:
        fallos.append(f"costo Estado {est.costo():.4f} vs Solucion {sol.costo():.4f}")
    if est.excesos() != (0, 0, 0):
        fallos.append(f"excesos {est.excesos()} en una solución factible")
    vuelta = est.a_solucion()
    if not mismas_rutas(sol, vuelta):
        fallos.append("la ida y vuelta cambió las rutas")
    archivo = salida / f"{inst.nombre}_desde_estado.sol.txt"
    escribir_solucion(vuelta, archivo, etiqueta="UNAL-OH-2026-2 estado")
    oficial = verificar_oficial(ruta_inst, archivo)
    if oficial is not None and not oficial.feasible:
        fallos.append(f"el verificador oficial rechazó la solución: {oficial.errors}")
    return fallos


def prueba_aleatorias(inst, rng) -> tuple[list[str], int]:
    fallos, factibles = [], 0
    pares = (("capacidad_vehiculo", 0), ("capacidad_deposito", 1), ("limite_vehiculos", 2))
    for s in range(SOLUCIONES_ALEATORIAS):
        sol = solucion_aleatoria(inst, rng)
        est = Estado.desde_solucion(sol)
        fallos += [f"aleatoria {s}: {p}" for p in est.revisar()]
        res = verificar(inst, sol.como_ids())                 # costo y restricciones desde cero
        if abs(est.costo() - res.costo_recalculado) > 1e-6:
            fallos.append(f"aleatoria {s}: costo {est.costo():.4f} vs {res.costo_recalculado:.4f}")
        exc = est.excesos()
        for codigo, i in pares:
            if (exc[i] > 0) != (codigo in res.codigos):
                fallos.append(f"aleatoria {s}: exceso {codigo}={exc[i]} no coincide con el verificador")
        factibles += res.factible
        if not mismas_rutas(sol, est.a_solucion()):
            fallos.append(f"aleatoria {s}: la ida y vuelta cambió las rutas")

    # copia() debe ser independiente y copiar_desde() debe restaurar el original.
    original = Estado.desde_solucion(solucion_aleatoria(inst, rng))
    costo0 = original.costo()
    otra = original.copia()
    otra.largo[otra.rutas_activas()[0]] = 0                   # dañar solo la copia
    if original.costo() != costo0 or original.revisar():
        fallos.append("copia() comparte memoria con el original")
    otra.copiar_desde(original)
    if otra.costo() != costo0 or otra.revisar():
        fallos.append("copiar_desde() no restauró el estado")
    return fallos, factibles


def prueba_vecinos(inst, vecinos: np.ndarray) -> list[str]:
    """Fuerza bruta: para cada nodo, ordenar clientes por (distancia, índice)."""
    fallos = []
    k = vecinos.shape[1]
    for a in range(inst.N):
        candidatos = sorted((inst.D[a, c], c) for c in range(inst.m, inst.N) if c != a)
        esperado = [c for _, c in candidatos[:k]]
        if vecinos[a].tolist() != esperado:
            fallos.append(f"nodo {a}: lista de vecinos distinta a la fuerza bruta")
            break
    return fallos


# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de Estado y listas de vecinos")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa1"))
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE}")

    archivos = sorted(args.instancias.glob("*.txt"))
    total = {"hexaly": 0, "hexaly_ok": 0, "aleatorias_ok": 0, "vecinos_ok": 0}
    primera = True
    for ruta_inst in archivos:
        inst = leer_instancia(ruta_inst)
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m})")

        if primera:   # la primera llamada compila los núcleos; se mide aparte
            est0 = Estado.desde_solucion(solucion_aleatoria(inst, np.random.default_rng(0)))
            t = time.perf_counter()
            recalcular_todo(est0.E, est0.I)
            print(f"  (núcleos listos; llamada de prueba {1e3 * (time.perf_counter() - t):.2f} ms)")
            primera = False

        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        if ruta_hex is not None:
            total["hexaly"] += 1
            fallos = prueba_hexaly(inst, ruta_inst, ruta_hex, args.salida)
            total["hexaly_ok"] += not fallos
            print("  A. ida y vuelta Hexaly:", "OK" if not fallos else fallos)
        else:
            print("  A. (sin solución de Hexaly)")

        t = time.perf_counter()
        fallos, factibles = prueba_aleatorias(inst, rng)
        total["aleatorias_ok"] += not fallos
        print(f"  B. {SOLUCIONES_ALEATORIAS} aleatorias ({factibles} factibles):",
              "OK" if not fallos else fallos[:5], f"[{time.perf_counter() - t:.1f} s]")

        t = time.perf_counter()
        vecinos = listas_vecinos(inst, K_VECINOS)
        t_vec = time.perf_counter() - t
        fallos = prueba_vecinos(inst, vecinos)
        total["vecinos_ok"] += not fallos
        print(f"  C. vecinos {vecinos.shape} en {1e3 * t_vec:.1f} ms:", "OK" if not fallos else fallos)

    n = len(archivos)
    print("\n" + "=" * 70)
    print(f"Ida y vuelta con Hexaly: {total['hexaly_ok']}/{total['hexaly']}")
    print(f"Soluciones aleatorias:   {total['aleatorias_ok']}/{n} instancias")
    print(f"Listas de vecinos:       {total['vecinos_ok']}/{n} instancias")


if __name__ == "__main__":
    main()
