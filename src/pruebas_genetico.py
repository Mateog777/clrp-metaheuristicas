# =============================================================================
#  pruebas_genetico.py — Validación del algoritmo genético (etapa 3, pasos 2 y 3)
#
#  Todas las partes corren sin archivos (instancias sintéticas):
#   A. Operadores:
#      A1. OX: ejemplo a mano y, en cromosomas al azar, hijo = permutación,
#          segmento del primer padre en su sitio, resto en el orden del
#          segundo y padres iguales -> hijo igual (heredabilidad).
#      A2. Mutación de la gran ruta: con p = 0 no cambia; un intercambio es
#          siempre con un vecino de la lista; el número medio de mutaciones
#          por hijo es c (AG07).
#      A3. Reemplazo (mu+lambda): ejemplo a mano (gana el padre ante un clon)
#          y caso con todos los valores iguales.
#      A4. Medidas de diversidad: casos con valor conocido y comparación con
#          el cálculo por fuerza bruta.
#   B. Corridas completas en --instancias instancias aleatorias:
#      B1. Determinismo: misma semilla -> mismo resultado y misma traza.
#      B2. Reproducción por generaciones (AG03): una corrida limitada por
#          tiempo se reproduce idéntica con max_generaciones = generaciones
#          completadas y sin límite de tiempo; en el memético, también con
#          max_llamadas_vnd = llamadas hechas (el tiempo se agota a mitad de
#          una generación con VND).
#      B3. La solución reportada pasa el verificador propio, su costo coincide,
#          no empeora a la población inicial y la traza del mejor no sube.
#      B4. Población final sin valores repetidos y con el valor de cada
#          individuo igual al que da su cromosoma (también en el memético,
#          donde los hijos se reemplazan por su óptimo local: modelo
#          lamarckiano).
#   C. Compilado = Python: OX, mutación, diversidad y una corrida completa del
#      genético puro dan lo mismo con Numba y en Python puro.
#
#  Uso (desde la raíz del proyecto):  python src/pruebas_genetico.py
#  Código de salida 1 si alguna prueba falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager

import numpy as np

import clrp_decodificador_ag as ag
import clrp_decodificadores as dec_seq
import clrp_genetico as G
from clrp_base import verificar_solucion
from clrp_decodificador_ag import DecodificadorAG
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from clrp_genetico import (GeneticoCLRP, ParametrosAG, cruce_ox, diversidad_depositos,
                           diversidad_rutas, mutar_gran_ruta, reemplazo_mas)
from pruebas_constructiva import firma, instancia_aleatoria

SEMILLA = 2026
TOL = 1e-6


def sin_tiempo(traza: list[dict]) -> list[dict]:
    """La traza sin la columna de tiempo (lo único que cambia entre corridas)."""
    return [{k: v for k, v in fila.items() if k != "tiempo"} for fila in traza]


@contextmanager
def python_puro():
    """Reemplaza los núcleos compilados por su versión en Python (py_func)."""
    modulos = (ag, dec_seq, G)
    originales = [(mod, k, v) for mod in modulos for k, v in vars(mod).items() if hasattr(v, "py_func")]
    try:
        for mod, k, v in originales:
            setattr(mod, k, v.py_func)
        yield
    finally:
        for mod, k, v in originales:
            setattr(mod, k, v)


def ox_referencia(p1, p2, a, b) -> list[int]:
    """OX escrito directamente desde la definición de Talbi (p. 218)."""
    n = len(p1)
    hijo = [None] * n
    hijo[a:b] = list(p1[a:b])
    resto = [c for c in list(p2[b:]) + list(p2[:b]) if c not in hijo[a:b]]
    posiciones = list(range(b, n)) + list(range(0, a))
    for t, c in zip(posiciones, resto):
        hijo[t] = c
    return hijo


# =============================================================================
# A. Operadores
# =============================================================================

def parte_a(rng) -> list[str]:
    fallos: list[str] = []
    print("\nA. Operadores")

    def caso(nombre: str, ok: bool, detalle: str = "") -> None:
        print(f"   {nombre:52s} {'OK' if ok else 'FALLA'} {detalle}")
        if not ok:
            fallos.append(f"{nombre} {detalle}")

    # A1. OX: ejemplo a mano. p1 = 1..9, p2 = 9 3 7 8 2 6 5 1 4, puntos 3 y 7.
    # Segmento [4 5 6 7] en las posiciones 3..6; desde la posición 7 se ponen,
    # en el orden de p2 desde su posición 7, los que faltan: 1, 9, 3, 8, 2.
    p1 = np.arange(1, 10, dtype=np.int64)
    p2 = np.array([9, 3, 7, 8, 2, 6, 5, 1, 4], dtype=np.int64)
    hijo = cruce_ox(p1, p2, 3, 7, 10).tolist()
    caso("A1 OX, ejemplo a mano", hijo == [3, 8, 2, 4, 5, 6, 7, 1, 9], f"{hijo}")
    malos = 0
    for _ in range(2000):
        n = int(rng.integers(2, 40))
        a1, a2 = rng.permutation(n), rng.permutation(n)
        a, b = sorted(rng.choice(n + 1, size=2, replace=False))
        h = cruce_ox(a1, a2, a, b, n)
        malos += (sorted(h.tolist()) != list(range(n)) or h.tolist() != ox_referencia(a1, a2, a, b)
                  or not np.array_equal(cruce_ox(a1, a1, a, b, n), a1))
    caso("A1 OX en 2000 casos (permutación, definición, heredabilidad)", malos == 0, f"malos {malos}")

    # A2. Mutación de la gran ruta.
    inst = instancia_aleatoria(rng, 0)
    vec = listas_vecinos(inst, 25)
    gr = rng.permutation(np.arange(inst.m, inst.N)).astype(np.int64)
    copia = gr.copy()
    mutar_gran_ruta(copia, vec, inst.N, rng.random(inst.n), rng.integers(25, size=inst.n), 0.0)
    caso("A2 mutación con p = 0 no cambia nada", np.array_equal(copia, gr))
    malos = 0
    for _ in range(300):
        g = gr.copy()
        t = int(rng.integers(inst.n))
        azar = np.ones(inst.n)
        azar[t] = 0.0                                   # solo muta la posición t
        e = rng.integers(25, size=inst.n)
        c = int(g[t])
        mutar_gran_ruta(g, vec, inst.N, azar, e, 0.5)
        v = int(vec[c, e[t]])
        cambiados = set(np.flatnonzero(g != gr).tolist())
        esperado = {t, int(np.flatnonzero(gr == v)[0])}
        malos += cambiados != esperado or g[t] != v or sorted(g.tolist()) != sorted(gr.tolist())
    caso("A2 un intercambio es siempre con un vecino de la lista", malos == 0, f"malos {malos}")
    for c_mut in (0.5, 1.0, 2.0):
        p = c_mut / inst.n
        cuentas = [mutar_gran_ruta(gr.copy(), vec, inst.N, rng.random(inst.n),
                                   rng.integers(25, size=inst.n), p) for _ in range(3000)]
        media = float(np.mean(cuentas))
        caso(f"A2 mutaciones medias por hijo con c = {c_mut}", abs(media - c_mut) < 0.1 * c_mut + 0.05,
             f"media {media:.3f}")

    # A3. Reemplazo (mu+lambda) sin duplicados.
    idx = reemplazo_mas(np.array([5.0, 3.0, 8.0]), np.array([3.0, 1.0, 8.0, 9.0]), 3).tolist()
    caso("A3 reemplazo: ejemplo a mano (el padre gana al clon)", idx == [4, 1, 0], f"{idx}")
    idx = reemplazo_mas(np.full(3, 2.0), np.full(3, 2.0), 3).tolist()
    caso("A3 reemplazo con todos iguales completa con repetidos", len(idx) == 3 and idx[0] == 0, f"{idx}")

    # A4. Medidas de diversidad.
    U = np.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=np.bool_)
    caso("A4 depósitos: vectores complementarios = 1", abs(diversidad_depositos(U) - 1.0) < TOL)
    caso("A4 depósitos: todos iguales = 0", diversidad_depositos(np.repeat(U[:1], 5, axis=0)) == 0.0)
    R = np.array([gr, gr[::-1]])
    caso("A4 rutas: una gran ruta y su inversa = 0 (aristas sin sentido)",
         abs(diversidad_rutas(R, inst.N)) < TOL)
    malos = 0
    for _ in range(50):
        mu, n, m = int(rng.integers(2, 7)), int(rng.integers(2, 15)), int(rng.integers(1, 6))
        rutas = np.array([rng.permutation(n) for _ in range(mu)], dtype=np.int64)
        usados = rng.random((mu, m)) < 0.5
        pares = [(i, j) for i in range(mu) for j in range(i + 1, mu)]
        ar = lambda r: {frozenset((int(r[t]), int(r[t + 1]))) for t in range(n - 1)}
        ref_r = np.mean([1 - len(ar(rutas[i]) & ar(rutas[j])) / (n - 1) for i, j in pares])
        ref_d = np.mean([(usados[i] != usados[j]).sum() / m for i, j in pares])
        malos += abs(diversidad_rutas(rutas, n) - ref_r) > TOL or abs(diversidad_depositos(usados) - ref_d) > TOL
    caso("A4 diversidad = fuerza bruta en 50 poblaciones", malos == 0, f"malos {malos}")
    return fallos


# =============================================================================
# B. Corridas completas
# =============================================================================

def revisar_poblacion(inst, gen: GeneticoCLRP) -> list[str]:
    """Valores sin repetir y cada valor igual al que da su cromosoma."""
    fallos = []
    pob = gen.poblacion
    v = np.sort(pob.valor)
    if np.any(np.diff(v) <= G.EPS_CLON):
        fallos.append("la población final tiene valores repetidos")
    dec = DecodificadorAG(inst, regla=gen.par.regla)
    for i in range(len(pob.valor)):
        r = dec.decodificar(pob.bits[i], pob.rutas[i], "C")
        if abs(r.valor - pob.valor[i]) > TOL or r.factible != pob.factible[i]:
            fallos.append(f"individuo {i}: valor guardado {pob.valor[i]:.2f} y decodificado {r.valor:.2f}")
            break
    return fallos


def parte_b(args, rng) -> list[str]:
    fallos: list[str] = []
    print(f"\nB. Corridas completas en {args.instancias} instancias aleatorias")
    st = {"mejora": [], "gens_tiempo": [], "vnd": 0}
    for k in range(args.instancias):
        inst = instancia_aleatoria(rng, 100 + k)
        vec = listas_vecinos(inst, 25)
        sem = int(rng.integers(1 << 30))
        par = ParametrosAG(tam_poblacion=12, max_generaciones=25, tiempo_max=float("inf"))
        # B1. Determinismo.
        g1, g2 = GeneticoCLRP(inst, sem, par, vec), GeneticoCLRP(inst, sem, par, vec)
        r1, r2 = g1.correr(), g2.correr()
        if r1.costo != r2.costo or sin_tiempo(r1.traza) != sin_tiempo(r2.traza) or \
                firma(r1.solucion) != firma(r2.solucion):
            fallos.append(f"B1 inst {k}: dos corridas con la misma semilla difieren")
        # B3. Solución reportada.
        v = verificar_solucion(r1.solucion)
        if not v.factible or abs(v.costo_recalculado - r1.costo) > TOL:
            fallos.append(f"B3 inst {k}: solución reportada no factible o con costo distinto")
        mejores = [f["mejor_costo"] for f in r1.traza]
        if r1.costo > r1.costo_inicial + TOL or any(b > a + 0.01 for a, b in zip(mejores, mejores[1:])) \
                or abs(mejores[-1] - round(r1.costo, 2)) > 0.01:
            fallos.append(f"B3 inst {k}: el archivo empeora o la traza no coincide")
        st["mejora"].append(100 * (1 - r1.costo / r1.costo_inicial))
        # B4. Población final.
        fallos += [f"B4 inst {k}: {x}" for x in revisar_poblacion(inst, g1)]
        # B2. Reproducción por generaciones (AG03).
        if k < args.reproducciones:
            pt = ParametrosAG(tam_poblacion=12, tiempo_max=0.3)
            rt = GeneticoCLRP(inst, sem, pt, vec).correr()
            pg = ParametrosAG(tam_poblacion=12, max_generaciones=rt.generaciones, tiempo_max=float("inf"))
            rg = GeneticoCLRP(inst, sem, pg, vec).correr()
            st["gens_tiempo"].append(rt.generaciones)
            if rt.costo != rg.costo or sin_tiempo(rt.traza) != sin_tiempo(rg.traza):
                fallos.append(f"B2 inst {k}: la corrida por tiempo no se reproduce por generaciones")
        # B2 en el memético: tiempo agotado a mitad de una generación con VND.
        if k < args.memeticas:
            pt = ParametrosAG(tam_poblacion=10, k_memetico=1, tiempo_max=0.4)
            rt = GeneticoCLRP(inst, sem, pt, vec).correr()
            pg = ParametrosAG(tam_poblacion=10, k_memetico=1, tiempo_max=float("inf"),
                              max_generaciones=rt.generaciones, max_llamadas_vnd=rt.vnd_llamadas)
            rg = GeneticoCLRP(inst, sem, pg, vec).correr()
            st["gens_tiempo"].append(f"{rt.generaciones}+{rt.vnd_llamadas} VND")
            if rt.costo != rg.costo or sin_tiempo(rt.traza) != sin_tiempo(rg.traza):
                fallos.append(f"B2 memético inst {k}: la corrida por tiempo no se reproduce")
        # B4 en el memético (lamarckiano).
        if k < args.memeticas:
            pm = ParametrosAG(tam_poblacion=8, max_generaciones=6, k_memetico=2,
                              tiempo_max=float("inf"))
            gm = GeneticoCLRP(inst, sem, pm, vec)
            rm = gm.correr()
            st["vnd"] += rm.vnd_llamadas
            v = verificar_solucion(rm.solucion)
            if rm.vnd_llamadas == 0 or not v.factible or abs(v.costo_recalculado - rm.costo) > TOL:
                fallos.append(f"B4 memético inst {k}: sin VND o solución inválida")
            fallos += [f"B4 memético inst {k}: {x}" for x in revisar_poblacion(inst, gm)]
            rm2 = GeneticoCLRP(inst, sem, pm, vec).correr()
            if rm2.costo != rm.costo:
                fallos.append(f"B1 memético inst {k}: no es determinista")
    print(f"   B1-B4: {'OK' if not fallos else f'{len(fallos)} FALLOS'} | mejora media sobre la "
          f"población inicial {np.mean(st['mejora']):.1f} % | reproducciones por generaciones: "
          f"{len(st['gens_tiempo'])} (generaciones {st['gens_tiempo']}) | VND en el memético: {st['vnd']}")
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
    for k in range(3):
        inst = instancia_aleatoria(rng, 300 + k)
        casos.append((inst, listas_vecinos(inst, 25), int(rng.integers(1 << 30))))
    par = ParametrosAG(tam_poblacion=10, max_generaciones=8, tiempo_max=float("inf"))

    def ejecutar():
        salida = []
        for inst, vec, sem in casos:
            r = np.random.default_rng(sem)
            gr1 = r.permutation(np.arange(inst.m, inst.N)).astype(np.int64)
            gr2 = r.permutation(np.arange(inst.m, inst.N)).astype(np.int64)
            ox = G.cruce_ox(gr1, gr2, 3, inst.n - 2, inst.N)
            mut = gr1.copy()
            G.mutar_gran_ruta(mut, vec, inst.N, r.random(inst.n), r.integers(25, size=inst.n), 0.2)
            div = G.diversidad_rutas(np.array([gr1, gr2, ox]), inst.N)
            res = G.GeneticoCLRP(inst, sem, par, vec).correr()
            salida.append((ox.tolist(), mut.tolist(), div, res.costo, sin_tiempo(res.traza)))
        return salida

    compilado = ejecutar()
    with python_puro():
        puro = ejecutar()
    iguales = compilado == puro
    print(f"   OX, mutación, diversidad y 3 corridas del genético: "
          f"{'OK, idénticos' if iguales else 'DISTINTOS'}")
    return [] if iguales else ["C: resultados distintos entre Numba y Python puro"]


# =============================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas del algoritmo genético (etapa 3)")
    ap.add_argument("--instancias", type=int, default=12, help="instancias aleatorias (B)")
    ap.add_argument("--reproducciones", type=int, default=4, help="pruebas de reproducción (B2)")
    ap.add_argument("--memeticas", type=int, default=4, help="corridas meméticas (B4)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")
    resultado = {"A": parte_a(rng), "B": parte_b(args, rng), "C": parte_c(rng)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
