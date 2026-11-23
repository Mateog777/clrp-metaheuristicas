# =============================================================================
#  pruebas_vns.py — Pruebas de la VNS general (etapa 6)
#
#  A. Núcleos de la sacudida
#     A1. Candidatos de N1 y N2 = enumeración en Python con los delta_* de la
#         etapa 1 (mismos movimientos, mismos deltas, solo los factibles).
#     A2. Intercambio de segmentos (N3): el delta del costo y de los excesos
#         coincide con el recálculo completo, también cuando el resultado es
#         infactible, y el estado queda coherente.
#     A3. Cerrar reinsertando clientes (N4): si todos caben, el delta coincide
#         con el recálculo, la solución es factible, el depósito queda cerrado
#         y todos los clientes se visitan una vez.
#     A4. Caso diseñado: cerrar un depósito es imposible moviendo rutas
#         completas (D21, no quedan vehículos libres) y posible reinsertando
#         clientes en la capacidad libre de las otras rutas (VNS02).
#     A5. Sacudidas completas de N1-N4 en instancias holgadas y ajustadas: la
#         solución sacudida es siempre factible y coherente, su costo es el de
#         la actual más el delta devuelto, y una sacudida rechazada deja la
#         solución exactamente como estaba.
#  B. Corridas completas en instancias aleatorias y ajustadas, con N4 por
#     clientes y por rutas: la reportada es factible (verificador propio), no
#     peor que la inicial, la inicial es el VND con la misma semilla, la
#     corrida es determinista, el costo aceptado nunca sube y los conteos por
#     vecindario cuadran con la traza. B2: reproducción por iteraciones (AG03).
#  C. Núcleos compilados = Python puro (misma corrida con y sin Numba).
#
#  Uso: python src/pruebas_vns.py        (código de salida 1 si algo falla)
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager

import numpy as np

import clrp_estado
import clrp_movimientos as MOV
import clrp_vns as VN
from clrp_base import Solucion, verificar_solucion
from clrp_constructiva import capacidad_efectiva, constructiva
from clrp_estado import NUMBA_DISPONIBLE, Estado, costo_estado, excesos_estado, listas_vecinos
from clrp_movimientos import DEP_CERRAR, delta_deposito, delta_relocate, delta_swap
from clrp_vnd import vnd
from clrp_vns import (CAMPOS_TRAZA, NOMBRES_VEC, VNS, ParametrosVNS, aplicar_segmentos,
                      candidatos_relocate, candidatos_swap, cerrar_reinsertando, delta_segmentos,
                      sacudida_deposito, vns)
from pruebas_aco import instancia_ajustada
from pruebas_constructiva import crear_instancia, instancia_aleatoria

SEMILLA = 20266
TOL = 1e-6
COL = {c: k for k, c in enumerate(CAMPOS_TRAZA)}


@contextmanager
def python_puro():
    """Reemplaza los núcleos compilados por su versión en Python (py_func)."""
    modulos = (VN, MOV, clrp_estado)
    originales = [(mod, k, v) for mod in modulos for k, v in vars(mod).items() if hasattr(v, "py_func")]
    try:
        for mod, k, v in originales:
            setattr(mod, k, v.py_func)
        yield
    finally:
        for mod, k, v in originales:
            setattr(mod, k, v)


def estado_inicial(inst, semilla: int) -> tuple[Estado, np.ndarray]:
    """Constructiva + VND (la solución de partida de la VNS)."""
    vec = listas_vecinos(inst, 25)
    sol, _ = constructiva(inst)
    est = Estado.desde_solucion(sol)
    vnd(est, vec, np.random.default_rng(semilla))
    return est, vec


def instancias(rng, n: int, base: int) -> list:
    """Mitad holgadas (instancia_aleatoria) y mitad muy ajustadas (instancia_ajustada)."""
    return [(instancia_aleatoria if k % 2 else instancia_ajustada)(rng, base + k) for k in range(n)]


def mismo_estado(a: Estado, b: Estado) -> bool:
    return all(np.array_equal(x, y) for x, y in zip(a.E, b.E))


# =============================================================================
# A. Núcleos
# =============================================================================

def parte_a(rng, n_inst: int, muestras: int) -> list[str]:
    fallos: list[str] = []
    print(f"\nA. Núcleos de la sacudida ({n_inst} instancias, {muestras} muestras por prueba)")
    tot = dict(a1=0, a2=0, a2_inf=0, a3=0, a3_no=0, a5=0, a5_rech=0)
    for inst in instancias(rng, n_inst, 10):
        est, vec = estado_inicial(inst, int(rng.integers(1 << 30)))
        m, N = inst.m, inst.N
        buf = np.empty((2 * vec.shape[1] + 2, 2), dtype=np.int64)
        bufd = np.empty(2 * vec.shape[1] + 2, dtype=np.float64)
        # --- A1. candidatos de relocate y swap = enumeración en Python --------
        for _ in range(muestras):
            c = int(rng.integers(m, N))
            r1 = int(est.ruta_de[c])
            esperado = []
            for t in range(2 * vec.shape[1]):
                v = int(vec[c, t // 2])
                r2 = int(est.ruta_de[v])
                if r2 == r1 or est.largo[r2] + 1 > est.ancho - 2:
                    continue
                j = int(est.pos_de[v]) + t % 2
                d = delta_relocate(c, r2, j, -1, est.E, est.I)
                if d[1] <= 0 and d[2] <= 0 and d[3] <= 0:
                    esperado.append((r2, j, round(float(d[0]), 6)))
            n_f, _ = candidatos_relocate(c, est.E, est.I, vec, est.ancho, buf, bufd)
            obtenido = [(int(buf[k, 0]), int(buf[k, 1]), round(float(bufd[k]), 6)) for k in range(n_f)]
            esperado_s = []
            for t in range(vec.shape[1]):
                v = int(vec[c, t])
                if est.ruta_de[v] == r1:
                    continue
                d = delta_swap(c, v, est.E, est.I)
                if d[1] <= 0 and d[2] <= 0 and d[3] <= 0:
                    esperado_s.append((v, round(float(d[0]), 6)))
            n_s, _ = candidatos_swap(c, est.E, est.I, vec, buf, bufd)
            obtenido_s = [(int(buf[k, 0]), round(float(bufd[k]), 6)) for k in range(n_s)]
            tot["a1"] += 1
            if obtenido != esperado or obtenido_s != esperado_s:
                fallos.append(f"A1 {inst.nombre} c={c}: candidatos distintos de la enumeración")
        # --- A2. intercambio de segmentos: delta = recálculo ------------------
        c0 = costo_estado(est.E, est.I)
        e0 = excesos_estado(est.E, est.I)
        for _ in range(muestras):
            c = int(rng.integers(m, N))
            v = int(vec[c, rng.integers(vec.shape[1])])
            l1, l2 = int(rng.integers(1, 5)), int(rng.integers(1, 5))
            dc, dq, dw = delta_segmentos(c, l1, v, l2, est.E, est.I, est.ancho)
            if dc == np.inf:
                continue
            tmp = est.copia()
            aplicar_segmentos(c, l1, v, l2, tmp.E, tmp.I)
            e1 = excesos_estado(tmp.E, tmp.I)
            tot["a2"] += 1
            tot["a2_inf"] += dq > 0 or dw > 0
            if (abs(costo_estado(tmp.E, tmp.I) - c0 - dc) > 1e-6 or e1[0] - e0[0] != dq
                    or e1[1] - e0[1] != dw or e1[2] != e0[2] or tmp.revisar()):
                fallos.append(f"A2 {inst.nombre}: segmentos ({c},{l1},{v},{l2}) delta o estado incorrecto")
        # --- A3. cerrar reinsertando clientes ---------------------------------
        for i in np.repeat(np.flatnonzero(est.nrutas_dep > 0), 5):     # 5 órdenes al azar por depósito
            if (est.nrutas_dep > 0).sum() < 2:
                break
            tmp = est.copia()
            ok, dc = cerrar_reinsertando(int(i), tmp.E, tmp.I, rng.random(inst.n), tmp.ancho)
            if not ok:
                tot["a3_no"] += 1
                continue
            tot["a3"] += 1
            sol = tmp.a_solucion()
            if (abs(costo_estado(tmp.E, tmp.I) - c0 - dc) > 1e-6 or tmp.excesos() != (0, 0, 0)
                    or tmp.nrutas_dep[i] != 0 or tmp.revisar() or not verificar_solucion(sol).factible):
                fallos.append(f"A3 {inst.nombre}: cerrar {i} reinsertando: delta, factibilidad o estado incorrecto")
        # --- A5. sacudidas completas -------------------------------------------
        bus = VNS(inst, int(rng.integers(1 << 30)), ParametrosVNS(), vec)
        trab = est.copia()
        for _ in range(muestras // 4):
            for nombre in NOMBRES_VEC:
                trab.copiar_desde(est)
                hechos, rech, dc = bus._sacudir(nombre, trab, est, int(rng.integers(1, 4)), buf, bufd)
                tot["a5"] += 1
                if hechos == 0:
                    tot["a5_rech"] += 1
                    if nombre == "deposito" and not mismo_estado(trab, est):
                        fallos.append(f"A5 {inst.nombre}: la sacudida de depósito rechazada no restauró la solución")
                    continue
                if (trab.excesos() != (0, 0, 0) or trab.revisar()
                        or abs(trab.costo() - est.costo() - dc) > 1e-6):
                    fallos.append(f"A5 {inst.nombre} {nombre}: sacudida infactible, incoherente o con delta erróneo")
    print(f"   A1: {tot['a1']} clientes con candidatos de relocate y swap idénticos a la enumeración")
    print(f"   A2: {tot['a2']} intercambios de segmentos (de ellos {tot['a2_inf']} infactibles) con delta = recálculo")
    print(f"   A3: {tot['a3']} cierres reinsertando clientes correctos ({tot['a3_no']} sin espacio, rechazados)")
    print(f"   A5: {tot['a5']} sacudidas ({tot['a5_rech']} fallidas) factibles, coherentes y con delta = recálculo")

    # --- A4. caso diseñado -----------------------------------------------------
    # Tres depósitos con un vehículo cada uno (V = 1) y Q = 50. d0 y d1 tienen
    # una ruta con carga 30; d2 una con carga 10. Cerrar d2 moviendo su ruta
    # exige un vehículo libre en d0 o d1 (no hay); reinsertando su cliente en
    # la ruta de d0 (30 + 10 <= 50) sí es factible.
    inst = crear_instancia("diseno_n4", [[0, 0], [100, 0], [50, 0]],
                           [[5, 5], [5, -5], [95, 5], [95, -5], [45, 10]], [15, 15, 15, 15, 10], 50,
                           g=10.0, f=[100.0, 100.0, 100.0], W=[100, 100, 100], V=[1, 1, 1])
    sol = Solucion(inst)
    sol.agregar_ruta(0, [3, 4])
    sol.agregar_ruta(1, [5, 6])
    sol.agregar_ruta(2, [7])
    est = Estado.desde_solucion(sol)
    d21 = delta_deposito(DEP_CERRAR, 2, -1, est.E, est.I)
    tmp = est.copia()
    ok, dc = cerrar_reinsertando(2, tmp.E, tmp.I, np.zeros(inst.n), tmp.ancho)
    cap, dem = capacidad_efectiva(inst).astype(float), float(inst.q[inst.m:].sum())
    r_rutas = sacudida_deposito(est.copia(), est, np.random.default_rng(1), ParametrosVNS(n4="rutas"), cap, dem)
    r_cli = sacudida_deposito(est.copia(), est, np.random.default_rng(1), ParametrosVNS(n4="clientes"), cap, dem)
    print(f"\nA4. Caso diseñado: cerrar d2 con rutas completas (D21) -> exceso de V {d21[3]}; "
          f"reinsertando clientes -> {'factible' if ok and tmp.excesos() == (0, 0, 0) else 'INFACTIBLE'} "
          f"(delta {dc:+.2f}); sacudida N4 por rutas: {r_rutas[0]} aplicada; por clientes: {r_cli[0]} aplicada")
    if not (d21[3] > 0 and ok and tmp.excesos() == (0, 0, 0) and tmp.nrutas_dep[2] == 0
            and r_rutas[0] == 0 and r_cli[0] == 1):
        fallos.append("A4: el caso diseñado no se comporta como se espera")
    return fallos


# =============================================================================
# B. Corridas completas
# =============================================================================

def parte_b(rng, n_inst: int, iteraciones: int) -> list[str]:
    fallos: list[str] = []
    print(f"\nB. Corridas completas en {n_inst} instancias ({iteraciones} iteraciones)")
    for inst in instancias(rng, n_inst, 100):
        sem = int(rng.integers(1 << 30))
        vec = listas_vecinos(inst, 25)
        inicial, _ = estado_inicial(inst, sem)
        linea = []
        for n4 in ("clientes", "rutas"):
            par = ParametrosVNS(n4=n4, tiempo_max=float("inf"), max_iteraciones=iteraciones)
            r1 = vns(inst, sem, par, vec)
            r2 = vns(inst, sem, par, vec)
            v = verificar_solucion(r1.solucion)
            tr = r1.traza
            if not v.factible or abs(v.costo_recalculado - r1.costo) > 1e-4:
                fallos.append(f"B {inst.nombre} {n4}: la reportada no es factible")
            if abs(r1.costo_inicial - inicial.costo()) > 1e-6:
                fallos.append(f"B {inst.nombre} {n4}: la inicial no es la del VND con la misma semilla")
            if r1.costo > r1.costo_inicial + TOL:
                fallos.append(f"B {inst.nombre} {n4}: peor que la inicial")
            if r1.costo != r2.costo or not np.array_equal(tr[:, :-1], r2.traza[:, :-1]):
                fallos.append(f"B {inst.nombre} {n4}: no es determinista")
            if np.any(np.diff(tr[:, COL["costo_actual"]]) > TOL):
                fallos.append(f"B {inst.nombre} {n4}: el costo aceptado subió")
            pv = r1.por_vecindario
            if (sum(x["intentos"] for x in pv.values()) != r1.iteraciones
                    or sum(x["mejoras"] for x in pv.values()) != int(tr[:, COL["mejora"]].sum())
                    or sum(x["fallidas"] for x in pv.values()) != int((tr[:, COL["movimientos"]] == 0).sum())):
                fallos.append(f"B {inst.nombre} {n4}: los conteos por vecindario no cuadran con la traza")
            linea.append(f"{n4} {r1.costo:9.2f} (mejoras {[x['mejoras'] for x in pv.values()]}, "
                         f"fallidas N4 {pv['deposito']['fallidas']})")
        print(f"   {inst.nombre:14s} n={inst.n:3d} m={inst.m}: inicial {inicial.costo():9.2f} | " + " | ".join(linea))

    print("\nB2. Reproducción por iteraciones (AG03)")
    for inst in instancias(rng, 2, 200):
        vec = listas_vecinos(inst, 25)
        sem = int(rng.integers(1 << 30))
        r = vns(inst, sem, ParametrosVNS(tiempo_max=0.5), vec)
        r2 = vns(inst, sem, ParametrosVNS(tiempo_max=float("inf"), max_iteraciones=r.iteraciones), vec)
        ok = r.costo == r2.costo and np.array_equal(r.traza[:, :-1], r2.traza[:, :-1])
        print(f"   {inst.nombre}: {r.iteraciones} iteraciones -> {'OK, idéntica' if ok else 'DISTINTA'}")
        if not ok:
            fallos.append(f"B2 {inst.nombre}: no se reproduce por iteraciones")
    return fallos


# =============================================================================
# C. Compilado = Python puro
# =============================================================================

def parte_c(rng) -> list[str]:
    if not NUMBA_DISPONIBLE:
        print("\nC. Omitida: Numba no está instalada")
        return []
    print("\nC. Núcleos compilados = Python puro")
    casos = [(g(rng, 300 + k), int(rng.integers(1 << 30)))
             for k, g in enumerate((instancia_aleatoria, instancia_ajustada))]

    def ejecutar():
        salida = []
        for inst, sem in casos:
            r = vns(inst, sem, ParametrosVNS(tiempo_max=float("inf"), max_iteraciones=60),
                    listas_vecinos(inst, 25))
            salida.append((r.costo, r.traza[:, :-1].tolist()))
        return salida

    compilado = ejecutar()
    with python_puro():
        puro = ejecutar()
    iguales = compilado == puro
    print(f"   2 corridas de 60 iteraciones: {'OK, idénticas' if iguales else 'DISTINTAS'}")
    return [] if iguales else ["C: resultados distintos entre Numba y Python puro"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de la VNS (etapa 6)")
    ap.add_argument("--instancias-a", type=int, default=10, help="instancias para A")
    ap.add_argument("--muestras", type=int, default=200, help="muestras por prueba y por instancia en A")
    ap.add_argument("--instancias-b", type=int, default=6, help="instancias para B")
    ap.add_argument("--iteraciones", type=int, default=300, help="iteraciones por corrida en B")
    args = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")
    resultado = {"A": parte_a(rng, args.instancias_a, args.muestras),
                 "B": parte_b(rng, args.instancias_b, args.iteraciones), "C": parte_c(rng)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
