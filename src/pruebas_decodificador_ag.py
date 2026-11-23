# =============================================================================
#  pruebas_decodificador_ag.py — Validación del decodificador del genético
#                                 (etapa 3, paso 1)
#
#  Partes que NO necesitan archivos (corren en cualquier equipo):
#   A. Casos diseñados a mano: cada mecanismo de A (regla r_min <= V_i,
#      capacidad W_i, primer ajuste, apertura, forzado, vector vacío), de B
#      (un depósito por tramo, arrepentimiento frente a mayor carga, dos rutas
#      en un vehículo, apertura) y de C se activa en su caso. Más la
#      propiedad de representación: con W_i y V_i holgados, decodificar con B
#      las rutas concatenadas de una solución nunca cuesta más que ella.
#   B. Enumeración y propiedades:
#      B1. El corte global de B da el mínimo de las 2^(n-1) particiones de la
#          gran ruta (cada tramo con su mejor depósito), en instancias
#          sintéticas de hasta --nmax clientes, incluida una matriz asimétrica.
#      B2. En --inst-aleatorias instancias al azar (holguras entre 0,40 y
#          0,85), cada cromosoma decodificado con A, B, C y el A literal del
#          plan pasa por el verificador propio: Q nunca se excede, cada cliente
#          aparece una vez, el costo coincide, los excesos reportados son los
#          reales, A y B sin forzados son factibles, C es la mejor de A y B y
#          todo es determinista.
#      B3. Generadores: el vector aleatorio cubre la demanda, la gran ruta
#          inicial es una permutación y la misma semilla da lo mismo.
#   C. Compilado = Python: los núcleos con Numba y como Python puro dan
#      resultados idénticos. Se omite si Numba no está instalada.
#
#  Parte que necesita las instancias (tu equipo; las soluciones de Hexaly
#  son opcionales):
#   D1. Constructiva codificada y decodificada con A, B y C (y el A literal).
#   D2. Solución de Hexaly codificada y decodificada (representación).
#   D3. --cromosomas cromosomas iniciales por generador de gran ruta (vecino
#       más cercano aleatorizado y permutación al azar): factibilidad, brecha
#       mediana, qué decodificador gana en C y tiempo por decodificación.
#   D4. Solución del VND (semilla 2026) codificada y decodificada (fidelidad
#       de la recodificación que usará el memético lamarckiano).
#   Las soluciones decodificadas con C en D1 y D2 y una muestra de D3 pasan
#   por el verificador propio y el oficial. Escribe
#   --salida/decodificador_ag.csv y --salida/tabla_decodificador_ag.tex.
#   Con --solo-tabla, solo regenera la tabla desde un CSV ya escrito.
#
#  Uso (desde la raíz del proyecto):
#    python src/pruebas_decodificador_ag.py --instancias data/instances \
#           --hexaly data/hexaly --salida results/etapa3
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
from contextlib import contextmanager
from itertools import product
from pathlib import Path

import numpy as np

import clrp_decodificador_ag as ag
import clrp_decodificadores as dec_seq
from clrp_base import (Instancia, escribir_solucion, leer_instancia, leer_solucion,
                       matriz_distancias_coords, verificar, verificar_oficial)
from clrp_constructiva import ConstructivaError, constructiva
from clrp_decodificador_ag import (DecodificadorAG, codificar, depositos_aleatorios,
                                   gran_ruta_aleatoria, gran_ruta_vmc_aleatoria)
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from clrp_vnd import busqueda_local
from pruebas_constructiva import crear_instancia, instancia_aleatoria
from pruebas_etapa1 import buscar_solucion_hexaly

SEMILLA = 2026
TOL = 1e-6


# =============================================================================
# Utilidades
# =============================================================================

def ids(res: ag.DecodificacionAG) -> list[tuple[int, list[int]]]:
    """Rutas en numeración de archivo (base 1), como las recibe el verificador."""
    return [(d + 1, [c + 1 for c in cl]) for d, cl in res.rutas()]


def asignacion(res: ag.DecodificacionAG) -> dict[int, int]:
    """Cliente (base 0) -> depósito (base 0)."""
    return {c: d for d, cl in res.rutas() for c in cl}


def revisar(inst: Instancia, res: ag.DecodificacionAG, lambdas, etiqueta: str) -> list[str]:
    """Propiedades que debe cumplir cualquier decodificación (parte B2)."""
    fallos = []
    v = verificar(inst, ids(res), costo_reportado=res.costo)
    codigos = v.codigos
    for c in ("ruta_vacia", "deposito_invalido", "cliente_invalido", "cliente_repetido",
              "cliente_faltante", "capacidad_vehiculo", "costo"):
        if c in codigos:
            fallos.append(f"{etiqueta}: el verificador reporta '{c}'")
    carga = np.zeros(inst.m, dtype=np.int64)
    rutas = np.zeros(inst.m, dtype=np.int64)
    for d, cl in res.rutas():
        carga[d] += int(inst.q[cl].sum())
        rutas[d] += 1
    ew = int(np.maximum(carga - inst.W, 0).sum())
    ev = int(np.maximum(rutas - inst.V, 0).sum())
    if (ew, ev) != (res.exceso_W, res.exceso_V):
        fallos.append(f"{etiqueta}: excesos reportados {(res.exceso_W, res.exceso_V)} y reales {(ew, ev)}")
    if ("capacidad_deposito" in codigos) != (ew > 0) or ("limite_vehiculos" in codigos) != (ev > 0):
        fallos.append(f"{etiqueta}: el verificador y los excesos no coinciden")
    if abs(res.valor - (res.costo + lambdas[0] * ew + lambdas[1] * ev)) > TOL:
        fallos.append(f"{etiqueta}: valor penalizado incorrecto")
    return fallos


@contextmanager
def python_puro():
    """Reemplaza los núcleos compilados (de este módulo y del corte óptimo)
    por su versión en Python puro (py_func)."""
    modulos = (ag, dec_seq)
    originales = [(mod, k, v) for mod in modulos for k, v in vars(mod).items() if hasattr(v, "py_func")]
    try:
        for mod, k, v in originales:
            setattr(mod, k, v.py_func)
        yield
    finally:
        for mod, k, v in originales:
            setattr(mod, k, v)


def instancia_pequena(rng, k: int, asimetrica: bool = False) -> Instancia:
    """Instancia sintética de 2 a --nmax clientes para enumerar (parte B1)."""
    m, n = int(rng.integers(1, 5)), int(rng.integers(2, 11))
    coords = rng.uniform(0, 100, (m + n, 2))
    q = np.concatenate([np.zeros(m, np.int64), rng.integers(1, 10, n)])
    Q = int(rng.integers(int(q.max()), int(q.sum()) + 1))
    D = matriz_distancias_coords(coords)
    if asimetrica:
        D = np.round(D * rng.uniform(0.8, 1.3, D.shape), 1)
        np.fill_diagonal(D, 0.0)
    return Instancia(nombre=f"pequena_{k}", m=m, n=n, Q=Q, g=round(float(rng.uniform(0, 60)), 2),
                     formato="FULL_MATRIX" if asimetrica else "COORDS", coords=coords,
                     f=np.round(rng.uniform(0, 500, m), 2), W=np.full(m, int(q.sum()), np.int64),
                     V=np.full(m, n, np.int64), q=q, D=D)


# =============================================================================
# A. Casos diseñados a mano
# =============================================================================
#  Coordenadas sobre el eje x salvo que se indique otra cosa; f_i = 1.
#  A1 V_i:    d0 en 0 (V=1), d1 en 10. Clientes en x = 1, 2, 3 con q = 6, Q = 10.
#             El 1 va a d0; el 2 ya no cabe en el vehículo de d0 y d0 no tiene
#             otro, así que va a d1 (y el 3 también). El A literal pone todo en
#             d0 y excede V en 2.
#  A2 W_i:    d0 en 0 (W=8), d1 en 10; q = 6, 6 en x = 1, 2: el 2 va a d1.
#  A3 primer ajuste: un depósito con V=2, Q=10 y q = 6, 6, 4, 4 en x = 1..4.
#             Siguiente ajuste: [6] [6,4]; el último 4 no cabe y no hay más
#             vehículos, así que va al primero: [6,4] [6,4], factible. El A
#             literal necesita 3 rutas (exceso 1).
#  A4 abrir:  solo d0 disponible (W=6); el segundo cliente abre d1.
#  A5 forzar: un depósito con W=8 y q = 6, 6: exceso de W de 4.
#  A6 vector vacío: A abre el depósito más cercano al primer cliente; B no
#             aplica y C usa A.
#  B1 tramos: d0 en 0 y d1 en 100; clientes en 1, 2, 98, 99 (q=1), g=10.
#             B corta [1,2] con d0 y [98,99] con d1: costo 2 + 8 + 2*10 = 30.
#  B2 regla:  d0 en (0,0) con W=4 y d1 en (20,0). Ruta Y en x = 8, 9 (cuesta
#             18 en d0 y 24 en d1) y ruta X en x = -5, -6 (12 en d0 y 52 en d1),
#             q = 2, Q = 4, gran ruta Y, X. Arrepentimiento: X (40) antes que Y
#             (6), así X -> d0 e Y -> d1. Mayor carga (empatan; gana el orden):
#             Y -> d0 y X -> d1, más caro.
#  B3 empaque: d0 en (0,0) con V=1 y d1 en (100,0) con W=1; clientes en 5 y
#             95 con q = 2, g = 0. El corte global separa [5] (d0) y [95] (d1);
#             [95] no cabe en d1 y comparte el único vehículo de d0; el recorte
#             deja una ruta [5, 95]. Factible sin abrir ni forzar.
#  B4 abrir:  solo d0 disponible con W=2; dos rutas de carga 2 (Q=2): la
#             segunda abre d1.
# =============================================================================

def parte_a(rng) -> list[str]:
    fallos: list[str] = []
    print("\nA. Casos diseñados a mano")

    def caso(nombre: str, ok: bool, detalle: str = "") -> None:
        print(f"   {nombre:44s} {'OK' if ok else 'FALLA'} {detalle}")
        if not ok:
            fallos.append(f"{nombre} {detalle}")

    def cromosoma(inst, bits, orden):
        return np.asarray(bits, dtype=np.bool_), np.asarray(orden, dtype=np.int64) + inst.m

    # A1. Regla r_min <= V_i.
    inst = crear_instancia("A1", [[0, 0], [10, 0]], [[1, 0], [2, 0], [3, 0]], [6, 6, 6], 10,
                           V=[1, 5])
    dec = DecodificadorAG(inst)
    b, g = cromosoma(inst, [1, 1], [0, 1, 2])
    a = dec.decodificar(b, g, "A")
    lit = dec.decodificar(b, g, "A", control_V=False)
    caso("A1 regla r_min <= V_i", a.factible and asignacion(a) == {2: 0, 3: 1, 4: 1},
         f"asignación {asignacion(a)}")
    caso("A1 decodificador literal del plan", lit.exceso_V == 2 and set(asignacion(lit).values()) == {0},
         f"exceso_V {lit.exceso_V}")
    # A2. Capacidad W_i.
    inst = crear_instancia("A2", [[0, 0], [10, 0]], [[1, 0], [2, 0]], [6, 6], 10, W=[8, 100])
    a = DecodificadorAG(inst).decodificar(*cromosoma(inst, [1, 1], [0, 1]), "A")
    caso("A2 capacidad W_i", a.factible and asignacion(a) == {2: 0, 3: 1}, f"{asignacion(a)}")
    # A3. Primer ajuste.
    inst = crear_instancia("A3", [[0, 0]], [[1, 0], [2, 0], [3, 0], [4, 0]], [6, 6, 4, 4], 10, V=[2])
    dec = DecodificadorAG(inst)
    b, g = cromosoma(inst, [1], [0, 1, 2, 3])
    a = dec.decodificar(b, g, "A")
    lit = dec.decodificar(b, g, "A", control_V=False)
    cargas = sorted(int(inst.q[cl].sum()) for _, cl in a.rutas())
    caso("A3 primer ajuste", a.factible and a.num_rutas == 2 and cargas == [10, 10],
         f"rutas {a.rutas()}")
    caso("A3 literal excede V_i", lit.exceso_V == 1, f"exceso_V {lit.exceso_V}")
    # A4. Apertura de un depósito cerrado.
    inst = crear_instancia("A4", [[0, 0], [10, 0]], [[1, 0], [2, 0]], [6, 6], 10, W=[6, 100])
    a = DecodificadorAG(inst).decodificar(*cromosoma(inst, [1, 0], [0, 1]), "A")
    caso("A4 abre un depósito cerrado", a.factible and a.abiertos_extra == 1 and asignacion(a)[3] == 1)
    # A5. Forzado con exceso de W_i.
    inst = crear_instancia("A5", [[0, 0]], [[1, 0], [2, 0]], [6, 6], 10, W=[8])
    dec = DecodificadorAG(inst)
    a = dec.decodificar(*cromosoma(inst, [1], [0, 1]), "A")
    caso("A5 forzado y penalización", a.forzados == 1 and a.exceso_W == 4 and
         abs(a.valor - a.costo - 4 * dec.lambdas[0]) < TOL, f"exceso_W {a.exceso_W}")
    # A6. Vector vacío.
    inst = crear_instancia("A6", [[0, 0], [10, 0]], [[9, 0], [8, 0]], [1, 1], 10)
    dec = DecodificadorAG(inst)
    b, g = cromosoma(inst, [0, 0], [0, 1])
    a, c = dec.decodificar(b, g, "A"), dec.decodificar(b, g, "C")
    try:
        dec.decodificar(b, g, "B")
        lanza = False
    except ValueError:
        lanza = True
    caso("A6 vector vacío (A abre, B no aplica, C usa A)",
         a.factible and a.abiertos_extra == 1 and c.ganador == "A" and lanza and
         abs(c.costo - a.costo) < TOL)

    # B1. Un depósito por tramo.
    inst = crear_instancia("B1", [[0, 0], [100, 0]], [[1, 0], [2, 0], [98, 0], [99, 0]],
                           [1, 1, 1, 1], 10, g=10)
    bb = DecodificadorAG(inst).decodificar(*cromosoma(inst, [1, 1], [0, 1, 2, 3]), "B")
    caso("B1 corte global con el mejor depósito por tramo",
         bb.factible and abs(bb.costo - 30.0) < TOL and asignacion(bb) == {2: 0, 3: 0, 4: 1, 5: 1},
         f"costo {bb.costo}")
    # B2. Arrepentimiento frente a mayor carga.
    inst = crear_instancia("B2", [[0, 0], [20, 0]], [[8, 0], [9, 0], [-5, 0], [-6, 0]],
                           [2, 2, 2, 2], 4, g=10, W=[4, 100])
    b, g = cromosoma(inst, [1, 1], [0, 1, 2, 3])
    arr = DecodificadorAG(inst, regla="arrepentimiento").decodificar(b, g, "B")
    may = DecodificadorAG(inst, regla="mayor_carga").decodificar(b, g, "B")
    caso("B2 arrepentimiento: X a d0, Y a d1", asignacion(arr) == {2: 1, 3: 1, 4: 0, 5: 0},
         f"{asignacion(arr)}")
    caso("B2 mayor carga: Y a d0, X a d1 (más caro)",
         asignacion(may) == {2: 0, 3: 0, 4: 1, 5: 1} and may.costo > arr.costo + TOL)
    # B3. Dos rutas en un vehículo.
    inst = crear_instancia("B3", [[0, 0], [100, 0]], [[5, 0], [95, 0]], [2, 2], 10, g=0,
                           W=[100, 1], V=[1, 5])
    bb = DecodificadorAG(inst).decodificar(*cromosoma(inst, [1, 1], [0, 1]), "B")
    caso("B3 dos rutas comparten el único vehículo",
         bb.factible and bb.num_rutas == 1 and bb.abiertos_extra == 0 and bb.forzados == 0,
         f"rutas {bb.rutas()}")
    # B4. Apertura en B.
    inst = crear_instancia("B4", [[0, 0], [10, 0]], [[1, 0], [9, 0]], [2, 2], 2, W=[2, 100])
    bb = DecodificadorAG(inst).decodificar(*cromosoma(inst, [1, 0], [0, 1]), "B")
    caso("B4 abre un depósito cerrado", bb.factible and bb.abiertos_extra == 1)

    # Propiedad de representación (W_i y V_i holgados).
    peores = 0
    for k in range(30):
        inst = instancia_aleatoria(rng, k)
        inst.W[:] = inst.demanda_total
        inst.V[:] = inst.n
        sol, _ = constructiva(inst)
        bits, gr = codificar(sol)
        dec = DecodificadorAG(inst)
        bb, cc = dec.decodificar(bits, gr, "B"), dec.decodificar(bits, gr, "C")
        peores += bb.costo > sol.costo() + TOL or cc.costo > sol.costo() + TOL or not bb.factible
    caso("Representación: B(codificar(s)) <= s (30 inst.)", peores == 0, f"peores {peores}")
    return fallos


# =============================================================================
# B. Enumeración y propiedades
# =============================================================================

def enumerar_corte_global(inst: Instancia, bits, gr) -> tuple[float, int]:
    """Mínimo de las 2^(n-1) particiones de la gran ruta y su número de rutas
    (a igual costo, el menor número de rutas)."""
    D, q = inst.D, inst.q
    abiertos = np.flatnonzero(bits)
    n = len(gr)
    mejor, rutas = np.inf, 0
    for mascara in product((0, 1), repeat=n - 1):
        cortes = [0] + [t + 1 for t, x in enumerate(mascara) if x] + [n]
        total = 0.0
        for a, b in zip(cortes, cortes[1:]):
            tramo = gr[a:b]
            if q[tramo].sum() > inst.Q:
                total = np.inf
                break
            interna = sum(D[tramo[t], tramo[t + 1]] for t in range(len(tramo) - 1))
            total += inst.g + interna + min(D[i, tramo[0]] + D[tramo[-1], i] for i in abiertos)
        r = len(cortes) - 1
        if total < mejor - TOL or (total <= mejor + TOL and r < rutas):
            mejor, rutas = total, r
    return mejor, rutas


def parte_b(args, rng) -> list[str]:
    fallos: list[str] = []
    print("\nB. Enumeración y propiedades")

    # B1. Corte global contra enumeración.
    casos, malos = 0, 0
    for k in range(args.casos_enum):
        inst = instancia_pequena(rng, k, asimetrica=(k % 4 == 3))
        bits = rng.random(inst.m) < 0.6
        if not bits.any():
            bits[rng.integers(inst.m)] = True
        gr = rng.permutation(np.arange(inst.m, inst.N)).astype(np.int64)
        ini = np.zeros(inst.n + 1, dtype=np.int64)
        R, valor = ag.corte_global(bits, gr, DecodificadorAG(inst).I, ini)
        esperado, r_esp = enumerar_corte_global(inst, bits, gr)
        casos += 1
        if abs(valor - esperado) > TOL or R != r_esp:
            malos += 1
            if malos <= 3:
                fallos.append(f"B1 caso {k}: corte global {valor:.2f}/{R} rutas, enumeración "
                              f"{esperado:.2f}/{r_esp}")
    print(f"   B1 corte global = enumeración: {casos - malos}/{casos} casos "
          f"({'OK' if not malos else 'FALLA'})")

    # B2. Propiedades en instancias aleatorias.
    stats = {"decodificaciones": 0, "factibles_C": 0, "gana_B": 0, "forzados_A": 0, "abiertos": 0}
    fallos_b2: list[str] = []
    for k in range(args.inst_aleatorias):
        inst = instancia_aleatoria(rng, k)
        vec = listas_vecinos(inst, 25)
        dec = DecodificadorAG(inst)
        cromosomas = []
        try:
            cromosomas.append(codificar(constructiva(inst)[0]))
        except ConstructivaError:
            pass
        for t in range(args.cromosomas_b2):
            bits = depositos_aleatorios(inst, rng) if t % 3 else rng.random(inst.m) < 0.3
            gr = gran_ruta_vmc_aleatoria(inst, vec, rng) if t % 2 else gran_ruta_aleatoria(inst, rng)
            cromosomas.append((bits, gr))
        for t, (bits, gr) in enumerate(cromosomas):
            et = f"inst {k} crom {t}"
            metodos = "ABC" if bits.any() else "AC"          # B no aplica sin depósitos
            res = {m: dec.decodificar(bits, gr, m) for m in metodos}
            res["L"] = dec.decodificar(bits, gr, "A", control_V=False)
            for m, r in res.items():
                fallos_b2 += revisar(inst, r, dec.lambdas, f"{et} {m}")
            a, b, c = res["A"], res.get("B"), res["C"]
            if a.forzados == 0 and not a.factible:
                fallos_b2.append(f"{et}: A sin forzados es infactible")
            if b is not None and b.forzados == 0 and not b.factible:
                fallos_b2.append(f"{et}: B sin forzados es infactible")
            # C debe ser la mejor de A y B (factible primero, luego menor valor).
            if b is not None:
                clave = lambda r: (not r.factible, r.valor)
                mejor = min((a, b), key=clave)
                if abs(c.valor - mejor.valor) > TOL or c.factible != mejor.factible:
                    fallos_b2.append(f"{et}: C no eligió la mejor de A y B")
            # Depósitos usados fuera del vector <= abiertos por el decodificador.
            for m in metodos[:-1]:
                r = res[m]
                fuera = int((r.depositos_usados(inst.m) & ~bits).sum())
                if fuera > r.abiertos_extra:
                    fallos_b2.append(f"{et} {m}: usa {fuera} depósitos fuera del vector y abrió {r.abiertos_extra}")
            # Determinismo.
            c2 = dec.decodificar(bits, gr, "C")
            if not (np.array_equal(c2.clientes, c.clientes) and c2.costo == c.costo):
                fallos_b2.append(f"{et}: C no es determinista")
            stats["decodificaciones"] += 4
            stats["factibles_C"] += c.factible
            stats["gana_B"] += c.ganador == "B"
            stats["forzados_A"] += a.forzados > 0
            stats["abiertos"] += c.abiertos_extra > 0
    total_c = stats["decodificaciones"] // 4
    print(f"   B2 propiedades en {args.inst_aleatorias} instancias aleatorias: "
          f"{'OK' if not fallos_b2 else f'{len(fallos_b2)} FALLOS'} | {stats['decodificaciones']} "
          f"decodificaciones; C factible {stats['factibles_C']}/{total_c}, elige B "
          f"{stats['gana_B']}, A con forzados {stats['forzados_A']}, C abrió depósitos {stats['abiertos']}")
    fallos += fallos_b2[:20]

    # B3. Generadores.
    fallos_b3 = []
    for k in range(20):
        inst = instancia_aleatoria(rng, 1000 + k)
        vec = listas_vecinos(inst, 25)
        bits = depositos_aleatorios(inst, np.random.default_rng(k))
        cap = np.minimum(inst.W, inst.V * inst.Q)
        if cap[bits].sum() < 1.1 * inst.demanda_total and not bits.all():
            fallos_b3.append(f"inst {k}: el vector aleatorio no cubre 1,1 x demanda")
        if not np.array_equal(bits, depositos_aleatorios(inst, np.random.default_rng(k))):
            fallos_b3.append(f"inst {k}: depósitos aleatorios no reproducibles")
        g1 = gran_ruta_vmc_aleatoria(inst, vec, np.random.default_rng(k))
        g2 = gran_ruta_vmc_aleatoria(inst, vec, np.random.default_rng(k))
        if not np.array_equal(np.sort(g1), np.arange(inst.m, inst.N)):
            fallos_b3.append(f"inst {k}: la gran ruta inicial no es una permutación")
        if not np.array_equal(g1, g2):
            fallos_b3.append(f"inst {k}: la gran ruta inicial no es reproducible")
    print(f"   B3 generadores (20 instancias): {'OK' if not fallos_b3 else fallos_b3[:3]}")
    fallos += fallos_b3
    return fallos


# =============================================================================
# C. Compilado = Python puro
# =============================================================================

def parte_c(rng) -> list[str]:
    if not NUMBA_DISPONIBLE:
        print("\nC. Omitida: Numba no está instalada")
        return []
    print("\nC. Núcleos compilados = Python puro")
    casos = []
    for k in range(12):
        inst = instancia_aleatoria(rng, 2000 + k)
        vec = listas_vecinos(inst, 25)
        dec = DecodificadorAG(inst)
        for t in range(3):
            bits = depositos_aleatorios(inst, rng)
            sem = int(rng.integers(1 << 30))
            casos.append((inst, vec, dec, bits, sem))
    compilado = []
    for inst, vec, dec, bits, sem in casos:
        gr = gran_ruta_vmc_aleatoria(inst, vec, np.random.default_rng(sem))
        compilado.append((gr, [dec.decodificar(bits, gr, m) for m in "ABC"]))
    distintos = 0
    with python_puro():
        for (inst, vec, dec, bits, sem), (gr_c, res_c) in zip(casos, compilado):
            gr = gran_ruta_vmc_aleatoria(inst, vec, np.random.default_rng(sem))
            res_p = [dec.decodificar(bits, gr, m) for m in "ABC"]
            iguales = np.array_equal(gr, gr_c) and all(
                np.array_equal(x.clientes, y.clientes) and np.array_equal(x.inicios, y.inicios)
                and np.array_equal(x.dep_ruta, y.dep_ruta) and x.costo == y.costo
                and x.valor == y.valor and x.ganador == y.ganador for x, y in zip(res_c, res_p))
            distintos += not iguales
    print(f"   {len(casos)} cromosomas (gran ruta inicial y A, B, C): "
          f"{'OK, idénticos' if not distintos else f'{distintos} distintos'}")
    return [f"C: {distintos} casos con resultados distintos"] if distintos else []


# =============================================================================
# D. Pruebas con las instancias
# =============================================================================

def brecha(costo: float, referencia: float | None) -> float | None:
    return None if not referencia else 100.0 * (costo - referencia) / referencia


def verificar_y_escribir(inst, res, ruta_inst, archivo, etiqueta) -> tuple[bool, bool | None]:
    """Verificador propio y oficial de una solución decodificada."""
    sol = res.a_solucion(inst)
    propio = verificar(inst, sol.como_ids(), costo_reportado=sol.costo())
    escribir_solucion(sol, archivo, etiqueta=etiqueta)
    oficial = verificar_oficial(ruta_inst, archivo)
    return propio.factible, (None if oficial is None else bool(oficial.feasible))


def parte_d(args, rng) -> list[str]:
    archivos = sorted(args.instancias.glob("*.txt")) if args.instancias.is_dir() else []
    if not archivos:
        print(f"\nD. Omitida: no hay instancias en {args.instancias}")
        return []
    fallos: list[str] = []
    filas = []
    for ruta_inst in archivos:
        inst = leer_instancia(ruta_inst)
        dec = DecodificadorAG(inst)
        vec = listas_vecinos(inst, 25)
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        ref = hexaly.costo() if hexaly else None
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m}) | referencia: "
              f"{'Hexaly ' + format(ref, '.2f') if ref else 'sin Hexaly (brechas omitidas)'}")
        fila = {"instancia": inst.nombre, "n": inst.n, "m": inst.m,
                "hexaly": None if ref is None else round(ref, 2)}

        # D1. Constructiva.
        sol, _ = constructiva(inst)
        bits, gr = codificar(sol)
        res = {m: dec.decodificar(bits, gr, m) for m in "ABC"}
        res["L"] = dec.decodificar(bits, gr, "A", control_V=False)
        propio, oficial = verificar_y_escribir(inst, res["C"], ruta_inst,
                                               args.salida / f"{inst.nombre}_ag_constructiva.sol.txt",
                                               "UNAL decodificador AG (constructiva)")
        if not res["C"].factible or not propio or oficial is False:
            fallos.append(f"{inst.nombre} D1: la constructiva decodificada con C no es factible")
        print(f"   D1 constructiva {sol.costo():.2f} | decodificada: literal "
              f"{res['L'].costo:.2f} (exc. V {res['L'].exceso_V}), A {res['A'].costo:.2f}, "
              f"B {res['B'].costo:.2f}, C {res['C'].costo:.2f} | propio {propio}, oficial {oficial}")
        fila.update(constructiva=round(sol.costo(), 2),
                    **{f"constr_{m}": round(res[m].costo, 2) for m in "ABC"})

        # D2. Solución de Hexaly.
        if hexaly is not None:
            bits, gr = codificar(hexaly)
            res = {m: dec.decodificar(bits, gr, m) for m in "ABC"}
            propio, oficial = verificar_y_escribir(inst, res["C"], ruta_inst,
                                                   args.salida / f"{inst.nombre}_ag_hexaly.sol.txt",
                                                   "UNAL decodificador AG (Hexaly)")
            if not propio or oficial is False:
                fallos.append(f"{inst.nombre} D2: la solución decodificada no pasa los verificadores")
            print("   D2 Hexaly recodificada: " + ", ".join(
                f"{m} {brecha(res[m].costo, ref):+.2f} %" for m in "ABC")
                + f" | C factible {res['C'].factible}, propio {propio}, oficial {oficial}")
            fila.update(**{f"hexaly_{m}": round(brecha(res[m].costo, ref), 2) for m in "ABC"})

        # D3. Cromosomas iniciales.
        referencia = ref if ref else sol.costo()
        for generador in ("vmc", "perm"):
            datos = {m: [] for m in ("L", "A", "B", "C")}
            tiempos = {m: [] for m in ("A", "B", "C")}
            gana_b = 0
            for t in range(args.cromosomas):
                bits = depositos_aleatorios(inst, rng)
                gr = (gran_ruta_vmc_aleatoria(inst, vec, rng) if generador == "vmc"
                      else gran_ruta_aleatoria(inst, rng))
                datos["L"].append(dec.decodificar(bits, gr, "A", validar=False, control_V=False))
                for m in "ABC":
                    t0 = time.perf_counter()
                    r = dec.decodificar(bits, gr, m, validar=False)
                    tiempos[m].append(time.perf_counter() - t0)
                    datos[m].append(r)
                gana_b += datos["C"][-1].ganador == "B"
                if generador == "vmc" and t < args.muestra_oficial:
                    propio, oficial = verificar_y_escribir(
                        inst, datos["C"][-1], ruta_inst,
                        args.salida / f"{inst.nombre}_ag_aleatorio_{t}.sol.txt",
                        "UNAL decodificador AG (cromosoma aleatorio)")
                    reportado_ok = datos["C"][-1].factible == propio and \
                        (oficial is None or oficial == propio)
                    if not reportado_ok:
                        fallos.append(f"{inst.nombre} D3: la factibilidad reportada no coincide "
                                      f"con los verificadores")
            fact = {m: 100.0 * np.mean([r.factible for r in datos[m]]) for m in datos}
            med = {m: brecha(float(np.median([r.costo for r in datos[m]])), referencia) for m in datos}
            us = {m: 1e6 * float(np.median(tiempos[m])) for m in tiempos}
            print(f"   D3 {generador:4s}: factibles " + ", ".join(f"{m} {fact[m]:.0f} %" for m in datos)
                  + " | brecha mediana " + ", ".join(f"{m} {med[m]:.1f} %" for m in datos)
                  + f" | C elige B {100 * gana_b / args.cromosomas:.0f} % | µs " +
                  ", ".join(f"{m} {us[m]:.0f}" for m in us))
            fila.update(**{f"{generador}_fact_{m}": round(fact[m], 1) for m in datos},
                        **{f"{generador}_brecha_{m}": round(med[m], 2) for m in datos},
                        **{f"{generador}_gana_B": round(100 * gana_b / args.cromosomas, 1)},
                        **{f"{generador}_us_{m}": round(us[m], 1) for m in us})
        fila["brecha_respecto_a"] = "hexaly" if ref else "constructiva"

        # D4. Recodificación de una solución del VND.
        est, resumen = busqueda_local(inst, sol, SEMILLA, vec)
        s_vnd = est.a_solucion()
        bits, gr = codificar(s_vnd)
        res = {m: dec.decodificar(bits, gr, m) for m in "ABC"}
        # Clientes que el VND no asignó a su depósito abierto más cercano: los
        # que el decodificador A no puede representar.
        abiertos = s_vnd.depositos_abiertos()
        asignado = {c: r.deposito for r in s_vnd.rutas_no_vacias() for c in r.clientes}
        no_cercano = sum(1 for c, d in asignado.items()
                         if d != min(abiertos, key=lambda i: (inst.D[i, c], i)))
        fila["vnd_no_cercano"] = round(100.0 * no_cercano / inst.n, 2)
        print(f"   D4 VND {s_vnd.costo():.2f} ({resumen.tiempo:.1f} s) | recodificada: " +
              ", ".join(f"{m} {100 * (res[m].costo / s_vnd.costo() - 1):+.2f} %" for m in "ABC")
              + f" | clientes fuera de su depósito más cercano: {fila['vnd_no_cercano']:.1f} %")
        fila.update(vnd=round(s_vnd.costo(), 2),
                    **{f"vnd_{m}": round(100 * (res[m].costo / s_vnd.costo() - 1), 2) for m in "ABC"})
        filas.append(fila)

    archivo = args.salida / "decodificador_ag.csv"
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)
    escribir_tabla(filas, args.salida / "tabla_decodificador_ag.tex", args.cromosomas)
    print(f"\n   resumen en {archivo} y tabla en {args.salida / 'tabla_decodificador_ag.tex'}")
    return fallos


def escribir_tabla(filas: list[dict], archivo: Path, cromosomas: int) -> None:
    """Tabla LaTeX generada desde las filas del CSV (nunca a mano)."""
    def num(x, fmt="{:.1f}"):
        if x is None or x == "":
            return "--"
        x = float(x)
        x = 0.0 if abs(x) < 0.05 else x                  # sin "-0,0"
        texto = fmt.replace("+", "").format(abs(x)).replace(".", "{,}")
        signo = "$-$" if x < 0 else ("+" if "+" in fmt and x > 0 else "")
        return signo + texto
    referencia = ("Hexaly" if all(f.get("brecha_respecto_a") == "hexaly" for f in filas)
                  else "la constructiva")
    con_hexaly = all(f.get("hexaly_A") not in (None, "") for f in filas)
    lineas = [
        "% Generado por pruebas_decodificador_ag.py desde decodificador_ag.csv. No editar a mano.",
        r"\begin{table}[t]",
        r"\centering",
        rf"\caption{{Decodificadores del genético. Factibles: porcentaje de {cromosomas} cromosomas "
        r"iniciales por instancia (vecino más cercano aleatorizado) que el decodificador literal del "
        r"plan, A y C convierten en soluciones factibles. Recodificación: cambio de costo (\%) al "
        r"codificar y decodificar " + (r"la solución de Hexaly y " if con_hexaly else "") +
        rf"la del VND. Brecha mediana de C frente a {referencia}.}}",
        r"\label{tab:decodificador_ag}",
        r"\setlength{\tabcolsep}{2.5pt}\small",
        r"\begin{tabular}{l" + "rrr" + ("rr" if con_hexaly else "") + "rrr}",
        r"\hline",
        r" & \multicolumn{3}{c}{Factibles (\%)} & " +
        (r"\multicolumn{2}{c}{Recod. Hexaly} & " if con_hexaly else "") +
        r"\multicolumn{2}{c}{Recod. VND} & Brecha\\",
        r"Instancia & Plan & A & C & " + ("A & C & " if con_hexaly else "") + r"A & C & med. C\\",
        r"\hline",
    ]
    for f in filas:
        nombre = f["instancia"].replace("mock_", "").replace("_", r"\_")
        celdas = [rf"\texttt{{{nombre}}}", num(f.get("vmc_fact_L"), "{:.0f}"),
                  num(f.get("vmc_fact_A"), "{:.0f}"), num(f.get("vmc_fact_C"), "{:.0f}")]
        if con_hexaly:
            celdas += [num(f.get("hexaly_A"), "{:+.1f}"), num(f.get("hexaly_C"), "{:+.1f}")]
        celdas += [num(f.get("vnd_A"), "{:+.1f}"), num(f.get("vnd_C"), "{:+.1f}"),
                   num(f.get("vmc_brecha_C"))]
        lineas.append(" & ".join(celdas) + r"\\")
    lineas += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    archivo.write_text("\n".join(lineas), encoding="utf-8", newline="\n")


def tabla_desde_csv(archivo_csv: Path, cromosomas: int) -> Path:
    """Regenera tabla_decodificador_ag.tex a partir de un CSV ya escrito."""
    with open(archivo_csv, encoding="utf-8") as fh:
        filas = list(csv.DictReader(fh))
    destino = archivo_csv.with_name("tabla_decodificador_ag.tex")
    escribir_tabla(filas, destino, cromosomas)
    return destino


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas del decodificador del genético (etapa 3, paso 1)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa3"))
    ap.add_argument("--casos-enum", type=int, default=400, help="casos de enumeración (B1)")
    ap.add_argument("--inst-aleatorias", type=int, default=40, help="instancias aleatorias (B2)")
    ap.add_argument("--cromosomas-b2", type=int, default=12, help="cromosomas por instancia (B2)")
    ap.add_argument("--cromosomas", type=int, default=200, help="cromosomas por generador (D3)")
    ap.add_argument("--muestra-oficial", type=int, default=3,
                    help="cromosomas de D3 que pasan por el verificador oficial")
    ap.add_argument("--solo-tabla", action="store_true",
                    help="solo regenera la tabla LaTeX desde --salida/decodificador_ag.csv")
    args = ap.parse_args()
    if args.solo_tabla:
        print(f"tabla escrita en {tabla_desde_csv(args.salida / 'decodificador_ag.csv', args.cromosomas)}")
        return
    args.salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")

    resultado = {"A": parte_a(rng), "B": parte_b(args, rng), "C": parte_c(rng), "D": parte_d(args, rng)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
