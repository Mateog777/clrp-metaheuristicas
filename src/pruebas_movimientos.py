# =============================================================================
#  pruebas_movimientos.py — Validación de los movimientos y sus deltas
#  (cierra los puntos 4 y 5 de la checklist de la etapa 1)
#
#  Cada movimiento se registra en el diccionario MOVIMIENTOS con sus funciones
#  (sortear uno al azar, delta, aplicar, recorrido compilado y enumeración en
#  Python) y pasa por las mismas pruebas:
#
#   1. Aleatorios: 1000 movimientos al azar por instancia, que cubren todos
#      sus casos. Tras cada uno se exige:
#        - costo anterior + delta = costo recalculado desde cero por el
#          verificador independiente (tolerancia 1e-6);
#        - el costo guardado en el Estado coincide con ese recálculo;
#        - Estado.revisar() no encuentra incoherencias;
#        - excesos nuevos = excesos anteriores + delta de excesos, y cada
#          exceso > 0 exactamente cuando el verificador reporta la violación.
#   2. Factibles: 1000 movimientos al azar desde Hexaly que nunca aumentan un
#      exceso (las transiciones que hará el VNS); el estado nunca se vuelve
#      infactible y la solución final pasa el verificador oficial.
#   3. Recorrido: el recorrido compilado devuelve el mismo mejor valor que una
#      enumeración en Python del mismo vecindario (modo estricto y penalizado,
#      en un estado factible y en uno infactible), y el movimiento devuelto
#      cumple el delta que anuncia.
#  Al final, por instancia con Hexaly:
#   4. Descensos (primera mejora, factibilidad estricta) con cada movimiento
#      solo y con todos en orden VND, desde una solución degradada y desde la
#      de Hexaly. Las soluciones finales deben pasar el verificador oficial.
#
#  Uso:
#    python pruebas_movimientos.py --instancias data/instances --hexaly data/hexaly \
#                                  --salida results/etapa1 --movimientos 1000
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

import numpy as np

from clrp_base import (costo_desde_cero, escribir_solucion, leer_instancia, leer_solucion,
                       verificar, verificar_oficial)
from clrp_estado import NUMBA_DISPONIBLE, Estado, listas_vecinos
from clrp_movimientos import (DEP_ABRIR, DEP_CERRAR, DEP_INTERCAMBIAR, EPS_MEJORA, NOMBRES_DEP,
                              delta_2opt, delta_2opt_estrella, delta_deposito, delta_relocate,
                              delta_swap, deposito_aplicar, deposito_delta, deposito_mejor,
                              dos_opt_aplicar, dos_opt_delta, dos_opt_estrella_aplicar,
                              dos_opt_estrella_delta, dos_opt_estrella_mejor, dos_opt_mejor,
                              relocate_aplicar, relocate_delta, relocate_mejor, swap_aplicar,
                              swap_delta, swap_mejor)
from pruebas_estado import solucion_aleatoria
from pruebas_etapa1 import buscar_solucion_hexaly

SEMILLA = 2026
K_VECINOS = 25
TOL = 1e-6
CODIGOS_EXCESO = ("capacidad_vehiculo", "capacidad_deposito", "limite_vehiculos")
LAMBDAS_PRUEBA = (50.0, 20.0, 500.0)      # pesos arbitrarios para probar el modo penalizado


def ids_estado(est: Estado) -> list[tuple[int, list[int]]]:
    """Rutas del Estado en ids de archivo, para el verificador independiente."""
    return [(int(est.dep_ruta[k]) + 1, (est.rutas[k, 1:est.largo[k] + 1] + 1).tolist())
            for k in est.rutas_activas()]


def valor_movimiento(dc, dq, dw, dv, lambdas, estricto) -> float:
    """Réplica en Python de _valor() para las enumeraciones."""
    if estricto:
        return np.inf if (dq > 0 or dw > 0 or dv > 0) else dc
    return dc + lambdas[0] * dq + lambdas[1] * dw + lambdas[2] * dv


# =============================================================================
# Registro de movimientos
# =============================================================================

# ---- relocate ---------------------------------------------------------------
def relocate_aleatorio(est: Estado, rng):
    """Sortea un relocate válido: (caso, (c, r2, j, d2))."""
    inst = est.inst
    activas = est.rutas_activas()
    caso = str(rng.choice(["misma", "otra", "nueva", "vaciar"], p=[0.25, 0.45, 0.15, 0.15]))
    if caso == "vaciar":              # sacar clientes de la ruta más corta hasta vaciarla
        r = activas[np.argmin(est.largo[activas])]
        c = int(est.rutas[r, rng.integers(1, est.largo[r] + 1)])
    else:
        c = int(rng.integers(inst.m, inst.N))
    r1 = int(est.ruta_de[c])
    if caso == "nueva":               # cualquier depósito, abierto o cerrado
        return caso, (c, -1, 0, int(rng.integers(inst.m)))
    r2 = r1
    if caso != "misma":
        otras = activas[(activas != r1) & (est.largo[activas] + 1 <= est.ancho - 2)]
        if otras.size:
            r2 = int(rng.choice(otras))
    return caso, (c, r2, int(rng.integers(1, est.largo[r2] + 2)), -1)


def relocate_enumerar(est: Estado, vecinos, lambdas, estricto) -> float:
    mejor = -EPS_MEJORA
    for c in range(est.inst.m, est.inst.N):
        r1 = int(est.ruta_de[c])
        candidatos = [] if est.largo[r1] == 1 else [(-1, 0, int(est.dep_ruta[r1]))]
        for v in vecinos[c].tolist():
            r2 = int(est.ruta_de[v])
            if r2 != r1 and est.largo[r2] + 1 > est.ancho - 2:
                continue
            candidatos += [(r2, int(est.pos_de[v]), -1), (r2, int(est.pos_de[v]) + 1, -1)]
        for r2, j, d2 in candidatos:
            mejor = min(mejor, valor_movimiento(*delta_relocate(c, r2, j, d2, est.E, est.I),
                                                lambdas, estricto))
    return mejor


# ---- swap -------------------------------------------------------------------
def swap_aleatorio(est: Estado, rng):
    """Sortea un swap: (caso, (c, d)); el caso se clasifica después de sortear."""
    inst = est.inst
    activas = est.rutas_activas()
    pedido = str(rng.choice(["contiguos", "misma_ruta", "entre_rutas"], p=[0.25, 0.25, 0.5]))
    largas = activas[est.largo[activas] >= 2]
    if pedido != "entre_rutas" and largas.size:
        r = int(rng.choice(largas))
        L = int(est.largo[r])
        if pedido == "contiguos":
            i = int(rng.integers(1, L))
            c, d = int(est.rutas[r, i]), int(est.rutas[r, i + 1])
        else:
            i, k = rng.choice(np.arange(1, L + 1), size=2, replace=False)
            c, d = int(est.rutas[r, i]), int(est.rutas[r, k])
        if rng.random() < 0.5:            # también el orden inverso (d antes que c)
            c, d = d, c
    else:
        c, d = (int(x) for x in rng.choice(np.arange(inst.m, inst.N), size=2, replace=False))
    r1, r2 = est.ruta_de[c], est.ruta_de[d]
    if r1 == r2:
        caso = "contiguos" if abs(int(est.pos_de[c]) - int(est.pos_de[d])) == 1 else "misma_ruta"
    else:
        caso = "mismo_deposito" if est.dep_ruta[r1] == est.dep_ruta[r2] else "otro_deposito"
    return caso, (c, d)


def swap_enumerar(est: Estado, vecinos, lambdas, estricto) -> float:
    mejor = -EPS_MEJORA
    m = est.inst.m
    for c in range(m, est.inst.N):
        for v in vecinos[c].tolist():
            rv, kv = int(est.ruta_de[v]), int(est.pos_de[v])
            for d in (v, int(est.rutas[rv, kv - 1]), int(est.rutas[rv, kv + 1])):
                if d < m or d == c:
                    continue
                mejor = min(mejor, valor_movimiento(*delta_swap(c, d, est.E, est.I),
                                                    lambdas, estricto))
    return mejor


# ---- 2-opt ------------------------------------------------------------------
def dos_opt_aleatorio(est: Estado, rng):
    """Sortea un 2-opt: (caso, (r, i, k)) en una ruta de al menos 2 clientes."""
    activas = est.rutas_activas()
    r = int(rng.choice(activas[est.largo[activas] >= 2]))
    L = int(est.largo[r])
    i, k = sorted(int(x) for x in rng.choice(np.arange(1, L + 1), size=2, replace=False))
    caso = "contiguos" if k == i + 1 else ("ruta_completa" if (i, k) == (1, L) else "tramo")
    return caso, (r, i, k)


def dos_opt_enumerar(est: Estado, vecinos, lambdas, estricto) -> float:
    mejor = -EPS_MEJORA
    for c in range(est.inst.m, est.inst.N):
        r, pc = int(est.ruta_de[c]), int(est.pos_de[c])
        for v in vecinos[c].tolist():
            if est.ruta_de[v] != r:
                continue
            a, b = sorted((pc, int(est.pos_de[v])))
            for i, k in ((a + 1, b), (a, b - 1)):
                if i < k:
                    mejor = min(mejor, valor_movimiento(*delta_2opt(r, i, k, est.E, est.I),
                                                        lambdas, estricto))
    return mejor


# ---- 2-opt* -----------------------------------------------------------------
def dos_opt_estrella_aleatorio(est: Estado, rng):
    """Sortea un 2-opt*: (caso, (r1, i, r2, k)). Con probabilidad 0.2 fuerza una
    fusión de rutas; el caso se clasifica después de sortear."""
    activas = est.rutas_activas()
    for _ in range(100):
        r1, r2 = (int(x) for x in rng.choice(activas, size=2, replace=False))
        L1, L2 = int(est.largo[r1]), int(est.largo[r2])
        if rng.random() < 0.2:
            i, k = (0, L2) if rng.random() < 0.5 else (L1, 0)
        else:
            i, k = int(rng.integers(0, L1 + 1)), int(rng.integers(0, L2 + 1))
        if i + L2 - k <= est.ancho - 2 and k + L1 - i <= est.ancho - 2:
            break
    else:
        i, k = L1, L2                            # sin cambio, siempre cabe
    d1, d2 = est.dep_ruta[r1], est.dep_ruta[r2]
    if i + L2 - k == 0 or k + L1 - i == 0:
        caso = "fusion"
    elif (i, k) == (L1, L2) or ((i, k) == (0, 0) and d1 == d2):
        caso = "sin_cambio"
    elif (i, k) == (0, 0):
        caso = "intercambio_depositos"
    else:
        caso = "mismo_deposito" if d1 == d2 else "otro_deposito"
    return caso, (r1, i, r2, k)


def dos_opt_estrella_enumerar(est: Estado, vecinos, lambdas, estricto) -> float:
    mejor = -EPS_MEJORA
    for c in range(est.inst.m, est.inst.N):
        r1, pc = int(est.ruta_de[c]), int(est.pos_de[c])
        L1 = int(est.largo[r1])
        for v in vecinos[c].tolist():
            r2 = int(est.ruta_de[v])
            if r2 == r1:
                continue
            pv, L2 = int(est.pos_de[v]), int(est.largo[r2])
            for i, k in ((pc, pv - 1), (pc - 1, pv)):
                if i + L2 - k > est.ancho - 2 or k + L1 - i > est.ancho - 2:
                    continue
                mejor = min(mejor, valor_movimiento(
                    *delta_2opt_estrella(r1, i, r2, k, est.E, est.I), lambdas, estricto))
    return mejor


# ---- operaciones de depósito ------------------------------------------------
def deposito_aleatorio(est: Estado, rng):
    """Sortea una operación de depósito válida: (caso, (tipo, i, j))."""
    abiertos = np.flatnonzero(est.nrutas_dep > 0)
    cerrados = np.flatnonzero(est.nrutas_dep == 0)
    opciones = (["cerrar"] if abiertos.size >= 2 else []) + \
               (["abrir", "intercambiar"] if cerrados.size else [])
    caso = str(rng.choice(opciones))
    if caso == "cerrar":
        return caso, (DEP_CERRAR, int(rng.choice(abiertos)), -1)
    if caso == "abrir":
        return caso, (DEP_ABRIR, -1, int(rng.choice(cerrados)))
    return caso, (DEP_INTERCAMBIAR, int(rng.choice(abiertos)), int(rng.choice(cerrados)))


def deposito_enumerar(est: Estado, vecinos, lambdas, estricto) -> float:
    mejor = -EPS_MEJORA
    m = est.inst.m
    ops = []
    for a in range(m):
        if est.nrutas_dep[a] > 0:
            ops.append((DEP_CERRAR, a, -1))
            ops += [(DEP_INTERCAMBIAR, a, b) for b in range(m) if est.nrutas_dep[b] == 0]
        else:
            ops.append((DEP_ABRIR, -1, a))
    for tipo, i, j in ops:
        dc, dq, dw, dv = delta_deposito(tipo, i, j, est.E, est.I)
        if dc != np.inf:
            mejor = min(mejor, valor_movimiento(dc, dq, dw, dv, lambdas, estricto))
    return mejor


MOVIMIENTOS = {
    "relocate": dict(sortear=relocate_aleatorio, delta=relocate_delta, aplicar=relocate_aplicar,
                     mejor=relocate_mejor, enumerar=relocate_enumerar,
                     args=lambda mov: (mov.c, mov.r2, mov.j, mov.d2)),
    "swap": dict(sortear=swap_aleatorio, delta=swap_delta, aplicar=swap_aplicar,
                 mejor=swap_mejor, enumerar=swap_enumerar,
                 args=lambda mov: (mov.c, mov.d)),
    "2opt": dict(sortear=dos_opt_aleatorio, delta=dos_opt_delta, aplicar=dos_opt_aplicar,
                 mejor=dos_opt_mejor, enumerar=dos_opt_enumerar,
                 args=lambda mov: (mov.r, mov.i, mov.k)),
    "2opt_estrella": dict(sortear=dos_opt_estrella_aleatorio, delta=dos_opt_estrella_delta,
                          aplicar=dos_opt_estrella_aplicar, mejor=dos_opt_estrella_mejor,
                          enumerar=dos_opt_estrella_enumerar,
                          args=lambda mov: (mov.r1, mov.i, mov.r2, mov.k)),
    "deposito": dict(sortear=deposito_aleatorio, delta=deposito_delta, aplicar=deposito_aplicar,
                     mejor=deposito_mejor, enumerar=deposito_enumerar,
                     args=lambda mov: (mov.tipo, mov.i, mov.j)),
}


# =============================================================================
# Pruebas genéricas
# =============================================================================

def prueba_aleatoria(est: Estado, mov: dict, n_mov: int, rng,
                     conservar_factibilidad: bool = False, intentos: int = 500):
    """Aplica n_mov movimientos al azar comprobando cada uno contra el recálculo."""
    inst = est.inst
    fallos: list[str] = []
    stats: Counter = Counter()
    costo_cero = costo_desde_cero(inst, ids_estado(est))
    excesos = est.excesos()
    for t in range(n_mov):
        for _ in range(intentos):
            caso, args = mov["sortear"](est, rng)
            dl = mov["delta"](est, *args)
            if not conservar_factibilidad or max(dl[1:]) <= 0:
                break
        else:
            stats["sin_candidato"] += 1
            continue
        stats[caso] += 1
        stats["sin_cambio"] += dl == (0.0, 0, 0, 0)
        abiertos_antes = set(est.depositos_abiertos())
        rutas_antes = est.num_rutas()
        mov["aplicar"](est, *args)

        stats["rutas_vaciadas"] += est.num_rutas() < rutas_antes
        abiertos = set(est.depositos_abiertos())
        stats["dep_abiertos"] += len(abiertos - abiertos_antes)
        stats["dep_cerrados"] += len(abiertos_antes - abiertos)

        res = verificar(inst, ids_estado(est))
        nuevo = res.costo_recalculado
        if abs(costo_cero + dl.costo - nuevo) > TOL:
            fallos.append(f"mov {t} ({caso}): antes {costo_cero:.4f} + delta {dl.costo:.4f} "
                          f"!= después {nuevo:.4f}")
        if abs(est.costo() - nuevo) > TOL:
            fallos.append(f"mov {t} ({caso}): costo del Estado desactualizado")
        fallos += [f"mov {t} ({caso}): {p}" for p in est.revisar()]
        esperado = tuple(a + b for a, b in zip(excesos, dl[1:]))
        excesos = est.excesos()
        if excesos != esperado:
            fallos.append(f"mov {t} ({caso}): excesos {excesos} != esperados {esperado}")
        for k, codigo in enumerate(CODIGOS_EXCESO):
            if (excesos[k] > 0) != (codigo in res.codigos):
                fallos.append(f"mov {t} ({caso}): exceso {codigo} no coincide con el verificador")
        stats["infactibles"] += not res.factible
        costo_cero = nuevo
        if len(fallos) > 10:
            break
    return fallos, stats


def prueba_recorrido(est: Estado, mov: dict, vecinos) -> list[str]:
    fallos = []
    for lambdas, estricto in (((0.0, 0.0, 0.0), True), (LAMBDAS_PRUEBA, False)):
        hallado = mov["mejor"](est, vecinos, lambdas=lambdas, estricto=estricto)
        esperado = mov["enumerar"](est, vecinos, lambdas, estricto)
        obtenido = hallado.valor if hallado is not None else -EPS_MEJORA
        if abs(obtenido - esperado) > 1e-9:
            fallos.append(f"estricto={estricto}: recorrido {obtenido} vs enumeración {esperado}")
        if hallado is not None:
            copia = est.copia()
            antes = copia.costo()
            mov["aplicar"](copia, *mov["args"](hallado))
            if abs(copia.costo() - antes - hallado.delta.costo) > TOL:
                fallos.append(f"estricto={estricto}: el movimiento devuelto no cumple su delta")
    return fallos


def descenso(est: Estado, vecinos, nombres: list[str], rng) -> Counter:
    """Descenso en orden VND: prueba los vecindarios en orden y, cuando uno
    mejora, aplica el movimiento y vuelve al primero. Termina cuando ninguno
    mejora (óptimo local respecto de todos)."""
    clientes = np.arange(est.inst.m, est.inst.N, dtype=np.int64)
    mejoras: Counter = Counter()
    while True:
        for nombre in nombres:
            mov = MOVIMIENTOS[nombre]
            hallado = mov["mejor"](est, vecinos, rng.permutation(clientes),
                                   estricto=True, primera_mejora=True)
            if hallado is not None:
                mov["aplicar"](est, *mov["args"](hallado))
                mejoras[nombre] += 1
                break
        else:
            return mejoras


def degradar(est: Estado, n: int, rng) -> None:
    """Aplica n movimientos al azar que conservan la factibilidad (sin comprobar)."""
    nombres = list(MOVIMIENTOS)
    for _ in range(n):
        mov = MOVIMIENTOS[nombres[int(rng.integers(len(nombres)))]]
        for _ in range(500):
            _, args = mov["sortear"](est, rng)
            if max(mov["delta"](est, *args)[1:]) <= 0:
                mov["aplicar"](est, *args)
                break


def texto_casos(st: Counter) -> str:
    ignorar = {"sin_cambio", "rutas_vaciadas", "dep_abiertos", "dep_cerrados", "infactibles",
               "sin_candidato"}
    casos = ", ".join(f"{k} {v}" for k, v in sorted(st.items()) if k not in ignorar)
    return (f"casos: {casos} | sin cambio {st['sin_cambio']}, rutas vaciadas "
            f"{st['rutas_vaciadas']}, depósitos +{st['dep_abiertos']}/-{st['dep_cerrados']}, "
            f"estados infactibles {st['infactibles']}")


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de movimientos (etapa 1)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa1"))
    ap.add_argument("--movimientos", type=int, default=1000)
    ap.add_argument("--mov", default=",".join(MOVIMIENTOS),
                    help="movimientos a probar, separados por coma")
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    nombres = [x.strip() for x in args.mov.split(",") if x.strip()]
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | movimientos: {', '.join(nombres)}")

    resumen: Counter = Counter()
    archivos = sorted(args.instancias.glob("*.txt"))
    for ruta_inst in archivos:
        inst = leer_instancia(ruta_inst)
        vecinos = listas_vecinos(inst, K_VECINOS)
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        resumen["con_hexaly"] += ruta_hex is not None
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m})")

        def inicial(semilla_rng):
            if ruta_hex is not None:
                return Estado.desde_solucion(leer_solucion(ruta_hex).a_solucion(inst)), "Hexaly"
            return Estado.desde_solucion(solucion_aleatoria(inst, semilla_rng)), "aleatoria"

        for nombre in nombres:
            mov = MOVIMIENTOS[nombre]
            print(f"  [{nombre}]")

            # 1. Aleatorios
            est, origen = inicial(rng)
            t = time.perf_counter()
            fallos, st = prueba_aleatoria(est, mov, args.movimientos, rng)
            resumen[f"{nombre}_aleatorios"] += not fallos
            print(f"    1. {args.movimientos} aleatorios desde solución {origen}: "
                  f"{'OK' if not fallos else fallos[:5]}  [{time.perf_counter() - t:.1f} s]")
            print(f"       {texto_casos(st)}")

            # 2. Factibles desde Hexaly
            est_f = None
            if ruta_hex is not None:
                est_f, _ = inicial(rng)
                costo_hex = est_f.costo()
                fallos, st = prueba_aleatoria(est_f, mov, args.movimientos, rng,
                                              conservar_factibilidad=True)
                if st["infactibles"]:
                    fallos.append(f"{st['infactibles']} estados infactibles")
                archivo = args.salida / f"{inst.nombre}_{nombre}_factibles.sol.txt"
                costo = escribir_solucion(est_f.a_solucion(), archivo, etiqueta=f"UNAL {nombre}")
                oficial = verificar_oficial(ruta_inst, archivo)
                if oficial is not None and not oficial.feasible:
                    fallos.append(f"verificador oficial: {oficial.errors}")
                resumen[f"{nombre}_factibles"] += not fallos
                aplicados = args.movimientos - st["sin_candidato"]
                print(f"    2. {aplicados} factibles desde Hexaly: {'OK' if not fallos else fallos[:5]}"
                      f" | costo {costo_hex:.2f} -> {costo:.2f} | oficial: "
                      f"{None if oficial is None else oficial.feasible}")

            # 3. Recorrido compilado = enumeración (estado inicial y estado infactible)
            est0, _ = inicial(np.random.default_rng(SEMILLA))
            fallos = prueba_recorrido(est0, mov, vecinos) + prueba_recorrido(est, mov, vecinos)
            resumen[f"{nombre}_recorrido"] += not fallos
            print("    3. recorrido compilado = enumeración:", "OK" if not fallos else fallos)

        # 4. Descensos
        if ruta_hex is None:
            print("  [descensos] (sin solución de Hexaly)")
            continue
        print("  [descensos]")
        base, _ = inicial(rng)
        degradada = base.copia()
        degradar(degradada, args.movimientos, np.random.default_rng(SEMILLA))
        ok_desc = True
        for origen, est_ini in (("degradada", degradada), ("Hexaly", base)):
            variantes = [[n] for n in nombres] + ([nombres] if len(nombres) > 1 else [])
            for combinacion in variantes:
                est = est_ini.copia()
                costo_ini = est.costo()
                t = time.perf_counter()
                mejoras = descenso(est, vecinos, combinacion, np.random.default_rng(SEMILLA))
                seg = time.perf_counter() - t
                etiqueta = "todos" if len(combinacion) > 1 and len(combinacion) == len(nombres) \
                    else "+".join(combinacion)
                archivo = args.salida / f"{inst.nombre}_descenso_{origen}_{etiqueta}.sol.txt"
                costo = escribir_solucion(est.a_solucion(), archivo, etiqueta=f"UNAL {etiqueta}")
                oficial = verificar_oficial(ruta_inst, archivo)
                ok = (est.es_factible() and (oficial is None or oficial.feasible)
                      and costo <= costo_ini + TOL)
                ok_desc &= ok
                detalle = ", ".join(f"{k} {v}" for k, v in mejoras.items()) or "ninguna"
                print(f"    desde {origen:9s} con {etiqueta:14s}: {costo_ini:10.2f} -> {costo:10.2f} "
                      f"({100 * (costo - costo_ini) / costo_ini:+7.3f} %) en {seg:.2f} s | "
                      f"mejoras: {detalle} | oficial: {None if oficial is None else oficial.feasible}"
                      f"{'' if ok else '  FALLA'}")
        resumen["descensos"] += ok_desc

    n = len(archivos)
    print("\n" + "=" * 70)
    for nombre in nombres:
        print(f"{nombre:9s} aleatorios {resumen[f'{nombre}_aleatorios']}/{n} | factibles+oficial "
              f"{resumen[f'{nombre}_factibles']}/{resumen['con_hexaly']} | recorrido "
              f"{resumen[f'{nombre}_recorrido']}/{n}")
    print(f"descensos aceptados por el oficial: {resumen['descensos']}/{resumen['con_hexaly']}")


if __name__ == "__main__":
    main()
