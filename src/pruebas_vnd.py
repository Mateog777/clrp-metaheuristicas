# =============================================================================
#  pruebas_vnd.py — Validación del VND con operaciones de depósito
#  (etapa 2, paso 3). No necesita archivos.
#
#   A. Instancias aleatorias (las mismas familias de pruebas_constructiva):
#      desde la constructiva, el VND debe terminar en una solución
#        - factible según el verificador propio y coherente (Estado.revisar);
#        - cuyo costo, seguido con los deltas, coincide con el recálculo
#          completo desde las coordenadas;
#        - que no es peor que la inicial, con una traza estrictamente
#          decreciente;
#        - que es un óptimo local: ningún vecindario ni operación de depósito
#          mejora al recorrerlos completos;
#        - idéntica si se repite con la misma semilla.
#   B. Casos diseñados para las operaciones de depósito (P06):
#        - abrir: un grupo de clientes lejano solo se puede atender desde un
#          depósito cerrado; ningún movimiento de ruteo abre depósitos, así
#          que solo P06 puede mejorarlo;
#        - cerrar: dos depósitos abiertos con rutas de dos clientes que no
#          conviene mover uno por uno.
#   C. Matriz asimétrica: el VND omite 2-opt y termina sin errores.
#
#  Uso (desde la raíz del proyecto):
#    python src/pruebas_vnd.py
#  Código de salida 1 si alguna prueba falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import sys

import numpy as np

from clrp_base import Instancia, Solucion, costo_desde_cero, verificar_solucion
from clrp_constructiva import constructiva
from clrp_estado import NUMBA_DISPONIBLE, Estado, listas_vecinos
from clrp_movimientos import EPS_MEJORA
from clrp_vnd import K_VECINOS, busqueda_local, es_optimo_local, vnd
from pruebas_constructiva import crear_instancia, firma, instancia_aleatoria

SEMILLA = 2026
TOL = 1e-6


def ids(est: Estado) -> list[tuple[int, list[int]]]:
    return [(int(est.dep_ruta[k]) + 1, (est.rutas[k, 1:est.largo[k] + 1] + 1).tolist())
            for k in est.rutas_activas()]


def revisar_resultado(inst: Instancia, est: Estado, res, vecinos) -> list[str]:
    """Comprobaciones comunes sobre el estado final de un VND."""
    fallos = []
    v = verificar_solucion(est.a_solucion())
    if not v.factible:
        fallos.append(f"infactible: {v.errores[:2]}")
    fallos += [f"estado incoherente: {p}" for p in est.revisar()[:2]]
    recalculado = costo_desde_cero(inst, ids(est))
    if abs(res.costo_final - recalculado) > TOL or abs(est.costo() - recalculado) > TOL:
        fallos.append(f"costo seguido {res.costo_final:.4f} vs recalculado {recalculado:.4f}")
    if res.costo_final > res.costo_inicial + TOL:
        fallos.append("el VND empeoró la solución")
    costos = [c for _, c in res.traza]
    if any(b > a - EPS_MEJORA for a, b in zip(costos, costos[1:])):
        fallos.append("la traza de costos no es estrictamente decreciente")
    pendientes = es_optimo_local(est, vecinos)
    if pendientes:
        fallos.append(f"no es óptimo local: todavía mejoran {pendientes}")
    return fallos


# =============================================================================
# A. Instancias aleatorias
# =============================================================================

def parte_a(n_inst: int) -> list[str]:
    print(f"\nA. {n_inst} instancias aleatorias (constructiva -> VND)")
    rng = np.random.default_rng(SEMILLA)
    fallos = []
    mejoras_total: dict[str, int] = {}
    ops_total: dict[str, int] = {}
    reduccion = []
    for k in range(n_inst):
        inst = instancia_aleatoria(rng, k)
        vecinos = listas_vecinos(inst, K_VECINOS)
        sol, _ = constructiva(inst)
        est, res = busqueda_local(inst, sol, SEMILLA, vecinos)
        est2, _ = busqueda_local(inst, sol, SEMILLA, vecinos)
        f = revisar_resultado(inst, est, res, vecinos)
        if firma(est.a_solucion()) != firma(est2.a_solucion()):
            f.append("la misma semilla dio soluciones distintas")
        fallos += [f"{inst.nombre}: {x}" for x in f]
        for nombre, v in res.mejoras.items():
            mejoras_total[nombre] = mejoras_total.get(nombre, 0) + v
        for nombre, v in res.operaciones_deposito.items():
            ops_total[nombre] = ops_total.get(nombre, 0) + v
        reduccion.append(100 * (res.costo_inicial - res.costo_final) / res.costo_inicial)
    print(f"   {'OK' if not fallos else f'{len(fallos)} FALLOS'} | mejora media sobre la constructiva "
          f"{np.mean(reduccion):.1f} % (mín {min(reduccion):.1f} %, máx {max(reduccion):.1f} %)")
    print(f"   movimientos aplicados: {', '.join(f'{k} {v}' for k, v in mejoras_total.items())}")
    print(f"   operaciones de depósito: {', '.join(f'{k} {v}' for k, v in ops_total.items())}")
    return fallos


# =============================================================================
# B. Casos diseñados para P06
# =============================================================================
#  Abrir. A en (0, 0) y B en (100, 0), ambos con f = 10; Q = 4. Un cliente
#  junto a A (1, 0) y cuatro alrededor de B (99 a 101, -1 a 1), todos con
#  q = 1. P01 abre solo A (cubre la demanda), así que la constructiva atiende
#  a todos desde A: una ruta corta al cliente cercano y otra de ida y vuelta
#  de casi 200 hasta el grupo. Mover esa ruta a B ahorra ~196 y cuesta f = 10.
#  Ningún movimiento de ruteo abre un depósito cerrado, así que la mejora solo
#  puede venir de la operación ABRIR.
#
#  Cerrar. A en (0, 0) y B en (10, 0), ambos con f = 500; Q = 2. Dos clientes
#  junto a A y dos junto a B, cada par en una ruta de su depósito. Con Q = 2
#  ninguna ruta admite un tercer cliente, así que relocate y 2-opt* no pueden
#  vaciar la ruta de B; mover la ruta completa a A cuesta ~20 de distancia y
#  ahorra f = 500. Solo la operación CERRAR (o INTERCAMBIAR) lo logra.
# =============================================================================

def parte_b() -> list[str]:
    print("\nB. Casos diseñados para las operaciones de depósito")
    fallos = []

    grupo = [[99, 1], [101, 1], [99, -1], [101, -1]]
    inst = crear_instancia("abrir", [[0, 0], [100, 0]], [[1, 0]] + grupo, [1] * 5, 4,
                           g=5.0, f=[10.0, 10.0], W=[1000, 1000], V=[5, 5])
    vecinos = listas_vecinos(inst, 4)
    sol, res_c = constructiva(inst)
    est, res = busqueda_local(inst, sol, SEMILLA, vecinos)
    f = revisar_resultado(inst, est, res, vecinos)
    if res_c.abiertos_p01 != [0]:
        f.append(f"la constructiva debía abrir solo A y abrió {res_c.abiertos_p01}")
    if res.operaciones_deposito["abrir"] < 1 or est.depositos_abiertos() != [0, 1]:
        f.append(f"no abrió B: operaciones {res.operaciones_deposito}, abiertos {est.depositos_abiertos()}")
    print(f"   abrir:  {'OK' if not f else 'FALLA'} | costo {res.costo_inicial:.1f} -> {res.costo_final:.1f}"
          f" | abiertos {est.depositos_abiertos()} | operaciones {res.operaciones_deposito}")
    fallos += [f"abrir: {x}" for x in f]

    inst = crear_instancia("cerrar", [[0, 0], [10, 0]], [[1, 1], [1, -1], [9, 1], [9, -1]],
                           [1, 1, 1, 1], 2, g=5.0, f=[500.0, 500.0], W=[1000, 1000], V=[5, 5])
    vecinos = listas_vecinos(inst, 3)
    sol = Solucion.desde_listas(inst, [(0, [2, 3]), (1, [4, 5])])     # cada par en su depósito
    est = Estado.desde_solucion(sol)
    res = vnd(est, vecinos, np.random.default_rng(SEMILLA))
    f = revisar_resultado(inst, est, res, vecinos)
    cerro = res.operaciones_deposito["cerrar"] + res.operaciones_deposito["intercambiar"]
    if cerro < 1 or len(est.depositos_abiertos()) != 1:
        f.append(f"no cerró un depósito: operaciones {res.operaciones_deposito}")
    print(f"   cerrar: {'OK' if not f else 'FALLA'} | costo {res.costo_inicial:.1f} -> {res.costo_final:.1f}"
          f" | abiertos {est.depositos_abiertos()} | operaciones {res.operaciones_deposito}")
    fallos += [f"cerrar: {x}" for x in f]
    return fallos


# =============================================================================
# C. Matriz asimétrica
# =============================================================================

def parte_c() -> list[str]:
    print("\nC. Matriz asimétrica")
    rng = np.random.default_rng(SEMILLA + 1)
    base = instancia_aleatoria(rng, 99)
    ruido = np.round(rng.uniform(0, 10, base.D.shape), 1)
    np.fill_diagonal(ruido, 0.0)
    inst = Instancia(nombre="asimetrica", m=base.m, n=base.n, Q=base.Q, g=base.g, formato="FULL_MATRIX",
                     coords=base.coords, f=base.f, W=base.W, V=base.V, q=base.q, D=base.D + ruido)
    vecinos = listas_vecinos(inst, K_VECINOS)
    sol, _ = constructiva(inst)
    est, res = busqueda_local(inst, sol, SEMILLA, vecinos)
    f = revisar_resultado(inst, est, res, vecinos)
    if "2opt" in res.vecindarios_usados:
        f.append("usó 2-opt con una matriz asimétrica")
    print(f"   {'OK' if not f else 'FALLA'} | vecindarios {res.vecindarios_usados} | "
          f"costo {res.costo_inicial:.1f} -> {res.costo_final:.1f}")
    return [f"asimétrica: {x}" for x in f]


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas del VND (etapa 2, paso 3)")
    ap.add_argument("--aleatorias", type=int, default=30, help="instancias aleatorias de la parte A")
    args = ap.parse_args()
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")
    resultado = {"A": parte_a(args.aleatorias), "B": parte_b(), "C": parte_c()}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
