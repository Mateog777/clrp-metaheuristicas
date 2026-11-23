# =============================================================================
#  pruebas_aco.py — Validación de la colonia de hormigas MMAS (etapa 4)
#
#  Todas las partes corren sin archivos (instancias sintéticas):
#   A. Núcleos:
#      A1. Ruleta: frecuencias observadas = pesos (200 000 sorteos).
#      A2. Elección de depósitos: la capacidad efectiva abierta cubre
#          (1 + margen) * demanda o están todos abiertos; con tau1 = tau_max y
#          tau0 = tau_min se abren casi todos, y al revés casi ninguno antes
#          de completar la cobertura.
#      A3. Reempaque FFD: ejemplo a mano (cabe y no cabe sin tocar la secuencia).
#      A4. Preservación: miles de hormigas en instancias aleatorias del estilo
#          del reto y en otras muy ajustadas. Toda solución devuelta pasa el
#          verificador propio, su costo coincide con el recálculo y cada
#          cliente aparece una vez; se cuentan los respaldos usados y las
#          hormigas descartadas (deben ser 0 en las del estilo del reto).
#      A5. Feromona: evaporación exacta, depósito en los componentes de la
#          solución, nada fuera de [tau_min, tau_max].
#      A6. Entropía de depósitos: 1 sin información y cercana a 0 decidida.
#   B. Corridas completas en --instancias instancias aleatorias:
#      B1. Determinismo: misma semilla -> mismo resultado y misma traza.
#      B2. Reproducción por iteraciones (AG03): una corrida limitada por tiempo
#          se reproduce idéntica con max_iteraciones = iteraciones completadas
#          (y max_llamadas_vnd = llamadas hechas en la versión con VND).
#      B3. La solución reportada pasa el verificador propio, su costo coincide,
#          la traza del mejor no sube y no hay hormigas descartadas.
#   C. Compilado = Python: hormigas y una corrida completa dan lo mismo con
#      Numba y en Python puro.
#
#  Uso (desde la raíz del proyecto):  python src/pruebas_aco.py
#  Código de salida 1 si alguna prueba falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import sys
from contextlib import contextmanager

import numpy as np

import clrp_aco as A
import clrp_decodificadores as dec_seq
from clrp_aco import ColoniaCLRP, ParametrosACO
from clrp_base import Solucion, verificar_solucion
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from pruebas_constructiva import crear_instancia, firma, instancia_aleatoria

SEMILLA = 2026
TOL = 1e-6


def sin_tiempo(traza: list[dict]) -> list[dict]:
    return [{k: v for k, v in fila.items() if k != "tiempo"} for fila in traza]


@contextmanager
def python_puro():
    """Reemplaza los núcleos compilados por su versión en Python (py_func)."""
    modulos = (A, dec_seq)
    originales = [(mod, k, v) for mod in modulos for k, v in vars(mod).items() if hasattr(v, "py_func")]
    try:
        for mod, k, v in originales:
            setattr(mod, k, v.py_func)
        yield
    finally:
        for mod, k, v in originales:
            setattr(mod, k, v)


def instancia_ajustada(rng, k: int):
    """Como instancia_aleatoria, pero con W y V muy ajustados (holgura 0,90-0,95),
    para forzar los respaldos de preservación."""
    m, n = int(rng.integers(4, 9)), int(rng.integers(40, 101))
    coords_cli = rng.uniform(0, 100, (n, 2))
    q = rng.integers(1, 21, n)
    Q = int(rng.choice([40, 60]))
    rho = float(rng.choice([0.90, 0.95]))
    reparto = rng.dirichlet(np.ones(m))
    W = np.maximum(np.ceil(reparto * q.sum() / rho).astype(np.int64), Q)
    V = np.maximum(np.ceil(reparto * q.sum() / (rho * Q)).astype(np.int64), 1)
    return crear_instancia(f"ajustada_{k}", rng.uniform(0, 100, (m, 2)), coords_cli, q, Q,
                           g=round(float(rng.uniform(0, 40)), 2),
                           f=np.round(rng.uniform(300, 3000, m), 2), W=W, V=V)


def pesos_iniciales(col: ColoniaCLRP):
    """Pesos de la primera iteración (feromona en tau_max) para construir hormigas sueltas."""
    tmin, tmax, tmin_d, tmax_d = col._limites(1.0e4)
    inst = col.inst
    tau1 = np.full(inst.m, tmax_d)
    tau0 = np.full(inst.m, tmax_d)
    w_e = np.full(col.NN.shape, tmax) ** col.par.alpha * col.eta_e
    w_a = np.full((inst.m, inst.n), tmax) ** col.par.alpha * col.eta_a
    return w_e, tmax ** col.par.alpha, w_a, tau1, tau0


# =============================================================================
# A. Núcleos
# =============================================================================

def parte_a(rng, n_ajustadas: int, n_reto: int) -> list[str]:
    fallos: list[str] = []
    print("\nA. Núcleos")

    def caso(nombre, ok, detalle=""):
        print(f"   {nombre}: {'OK' if ok else 'FALLA'}{' | ' + detalle if detalle else ''}")
        if not ok:
            fallos.append(nombre)

    # A1. Ruleta.
    w = np.array([1.0, 3.0, 0.0, 6.0])
    u = rng.random(200_000)
    cuenta = np.bincount([A.ruleta(w, 4, x) for x in u], minlength=4) / u.size
    caso("A1 ruleta", np.allclose(cuenta, w / w.sum(), atol=0.005) and cuenta[2] == 0,
         f"frecuencias {np.round(cuenta, 3).tolist()}")

    # A2. Elección de depósitos.
    inst = instancia_aleatoria(rng, 900)
    col = ColoniaCLRP(inst, 1)
    ok_cob = True
    for _ in range(300):
        ab, _ = A.elegir_depositos(np.ones(inst.m), np.ones(inst.m), col.eta_dep, col.cap,
                                   col.demanda, 0.1, rng.random(col.largo_azar), 0)
        ok_cob &= bool(col.cap[ab].sum() >= 1.1 * col.demanda or ab.all())
    alto, bajo = np.full(inst.m, 1.0), np.full(inst.m, 1.0 / (2 * inst.n))
    todos = np.mean([A.elegir_depositos(alto, bajo, col.eta_dep, col.cap, 0.0, 0.0,
                                        rng.random(col.largo_azar), 0)[0].mean() for _ in range(300)])
    ninguno = np.mean([A.elegir_depositos(bajo, alto, col.eta_dep, col.cap, 0.0, 0.0,
                                          rng.random(col.largo_azar), 0)[0].mean() for _ in range(300)])
    caso("A2 depósitos", ok_cob and todos > 0.98 and ninguno < 0.02,
         f"cobertura siempre; abiertos con tau1 alto {todos:.3f}, con tau1 bajo {ninguno:.3f}")

    # A3. Reempaque FFD (q = 6, 3, 7, 4 con Q = 10: FFD arma [7, 3] y [6, 4]).
    q = np.array([0, 6, 3, 7, 4], dtype=np.int64)
    buf = np.zeros((1, 4), dtype=np.int64)
    buf[0, :3] = [1, 2, 3]
    lon = np.array([3], dtype=np.int64)
    ok2 = A.reempacar_ffd(buf, lon, 0, 4, q, 10, 2)
    rutas_ok = ok2 and buf[0].tolist() == [2, 3, 1, 4] and lon[0] == 4
    buf1 = np.zeros((1, 4), dtype=np.int64)
    buf1[0, :3] = [1, 2, 3]
    lon1 = np.array([3], dtype=np.int64)
    no_cabe = not A.reempacar_ffd(buf1, lon1, 0, 4, q, 10, 1) and buf1[0, :3].tolist() == [1, 2, 3] \
        and lon1[0] == 3
    caso("A3 reempaque FFD", rutas_ok and no_cabe, f"secuencia {buf[0].tolist()} (vehículos [3,2] y [1,4])")

    # A4. Preservación en instancias del estilo del reto y muy ajustadas.
    for nombre, generador, cuantas in (("reto", instancia_aleatoria, n_reto),
                                       ("ajustadas", instancia_ajustada, n_ajustadas)):
        hormigas = invalidas = descartadas = 0
        resp = np.zeros(4, dtype=np.int64)
        for k in range(cuantas):
            inst = generador(rng, 1000 + k)
            col = ColoniaCLRP(inst, int(rng.integers(1 << 30)))
            w_e, w_f, w_a, tau1, tau0 = pesos_iniciales(col)
            for _ in range(50):
                h = col.hormiga(w_e, w_f, w_a, tau1, tau0)
                hormigas += 1
                if h is None:
                    descartadas += 1
                    continue
                c, cl, ini, dr, R, rs = h
                resp += rs
                sol = Solucion.desde_listas(inst, A._rutas_a_listas(cl, ini, dr, R))
                v = verificar_solucion(sol)
                if not v.factible or abs(v.costo_recalculado - c) > TOL or \
                        sorted(cl[:ini[R]].tolist()) != list(range(inst.m, inst.N)):
                    invalidas += 1
        detalle = (f"{hormigas} hormigas en {cuantas} instancias; inválidas {invalidas}, descartadas "
                   f"{descartadas}; respaldos {dict(zip(A.RESPALDOS, resp.tolist()))}")
        ok = invalidas == 0 and (descartadas == 0 if nombre == "reto" else True)
        if nombre == "ajustadas":
            ok = ok and resp[:3].sum() > 0          # los respaldos sí se ejercitan
        caso(f"A4 preservación ({nombre})", ok, detalle)

    # A5. Feromona.
    inst = instancia_aleatoria(rng, 901)
    col = ColoniaCLRP(inst, 2)
    w_e, w_f, w_a, tau1, tau0 = pesos_iniciales(col)
    c, cl, ini, dr, R, _ = col.hormiga(w_e, w_f, w_a, tau1, tau0)
    tmin, tmax = 0.01, 1.0
    tau_e = rng.uniform(0.2, 0.6, col.NN.shape)
    tau_a = rng.uniform(0.2, 0.6, (inst.m, inst.n))
    t1 = rng.uniform(0.2, 0.6, inst.m)
    t0 = rng.uniform(0.2, 0.6, inst.m)
    antes_e, antes_a, antes_1, antes_0 = tau_e.copy(), tau_a.copy(), t1.copy(), t0.copy()
    rho, delta = 0.1, 0.05
    A.actualizar_feromona(tau_e, tau_a, t1, t0, col.NN, cl, ini, dr, R, rho, rho, delta,
                          tmin, tmax, tmin, tmax, True)
    usados = np.zeros(inst.m, bool)
    usados[dr[:R]] = True
    sirve = np.zeros((inst.m, inst.n), bool)
    for r in range(R):
        sirve[dr[r], cl[ini[r]:ini[r + 1]] - inst.m] = True
    ok_a = np.allclose(tau_a[sirve], (1 - rho) * antes_a[sirve] + delta) and \
        np.allclose(tau_a[~sirve], (1 - rho) * antes_a[~sirve])
    ok_d = np.allclose(t1[usados], (1 - rho) * antes_1[usados] + delta) and \
        np.allclose(t0[~usados], (1 - rho) * antes_0[~usados] + delta) and \
        np.allclose(t1[~usados], (1 - rho) * antes_1[~usados])
    # aristas: las consecutivas de una ruta que están en la lista de vecinos reciben delta
    x, y = cl[ini[0]], cl[ini[0] + 1] if ini[1] - ini[0] > 1 else dr[0]
    hay = np.flatnonzero(col.NN[x] == y)
    ok_e = (hay.size == 0 or np.isclose(tau_e[x, hay[0]], (1 - rho) * antes_e[x, hay[0]] + delta))
    cambio = ~np.isclose(tau_e, (1 - rho) * antes_e)
    ok_e = ok_e and cambio.sum() <= 2 * (inst.n + R)       # a lo sumo dos sentidos por arista
    ok_b = all(((x >= tmin - TOL) & (x <= tmax + TOL)).all() for x in (tau_e, tau_a, t1, t0))
    # acotamiento: una feromona alta queda en tau_max y una baja en tau_min
    t_alto, t_bajo = np.full(inst.m, 5.0), np.full(inst.m, 1e-6)
    A.actualizar_feromona(tau_e, tau_a, t_alto, t_bajo, col.NN, cl, ini, dr, R, rho, rho, delta,
                          tmin, tmax, tmin, tmax, True)
    ok_c = np.allclose(t_alto, tmax) and (t_bajo >= tmin - TOL).all()
    caso("A5 feromona", ok_a and ok_d and ok_e and ok_b and ok_c,
         "evaporación, depósito y límites MMAS")

    # A6. Entropía.
    e1 = A.entropia_depositos(np.ones(5), np.ones(5))
    e0 = A.entropia_depositos(np.array([1, 1e-4, 1, 1e-4, 1]), np.array([1e-4, 1, 1e-4, 1, 1e-4]))
    caso("A6 entropía", abs(e1 - 1) < TOL and e0 < 0.01, f"sin información {e1:.3f}; decidida {e0:.4f}")
    return fallos


# =============================================================================
# B. Corridas completas
# =============================================================================

def parte_b(args, rng) -> list[str]:
    fallos: list[str] = []
    print(f"\nB. Corridas completas en {args.instancias} instancias aleatorias")
    st = {"mejora": [], "repro": [], "vnd": 0}
    for k in range(args.instancias):
        inst = instancia_aleatoria(rng, 100 + k)
        vec = listas_vecinos(inst, 25)
        sem = int(rng.integers(1 << 30))
        par = ParametrosACO(hormigas=8, max_iteraciones=30, tiempo_max=float("inf"))
        r1 = ColoniaCLRP(inst, sem, par, vec).correr()
        r2 = ColoniaCLRP(inst, sem, par, vec).correr()
        if r1.costo != r2.costo or sin_tiempo(r1.traza) != sin_tiempo(r2.traza) or \
                firma(r1.solucion) != firma(r2.solucion):
            fallos.append(f"B1 inst {k}: dos corridas con la misma semilla difieren")
        v = verificar_solucion(r1.solucion)
        mejores = [f["mejor_costo"] for f in r1.traza[1:]]
        if not v.factible or abs(v.costo_recalculado - r1.costo) > TOL or r1.hormigas_fallidas or \
                any(b > a + 0.01 for a, b in zip(mejores, mejores[1:])) or abs(mejores[-1] - round(r1.costo, 2)) > 0.01:
            fallos.append(f"B3 inst {k}: solución, descartes o traza incorrectos")
        st["mejora"].append(100 * (1 - r1.costo / r1.costo_constructiva))
        if k < args.reproducciones:                                  # B2 sin VND
            rt = ColoniaCLRP(inst, sem, ParametrosACO(hormigas=8, tiempo_max=0.3), vec).correr()
            ri = ColoniaCLRP(inst, sem, ParametrosACO(hormigas=8, tiempo_max=float("inf"),
                                                      max_iteraciones=rt.iteraciones), vec).correr()
            st["repro"].append(rt.iteraciones)
            if rt.costo != ri.costo or sin_tiempo(rt.traza) != sin_tiempo(ri.traza):
                fallos.append(f"B2 inst {k}: la corrida por tiempo no se reproduce por iteraciones")
        if k < args.memeticas:                                       # B2 con VND cada k
            pt = ParametrosACO(hormigas=6, busqueda_local="cada_k", k_busqueda=2, tiempo_max=0.5)
            rt = ColoniaCLRP(inst, sem, pt, vec).correr()
            pi = ParametrosACO(hormigas=6, busqueda_local="cada_k", k_busqueda=2, tiempo_max=float("inf"),
                               max_iteraciones=rt.iteraciones, max_llamadas_vnd=rt.vnd_llamadas)
            ri = ColoniaCLRP(inst, sem, pi, vec).correr()
            st["repro"].append(f"{rt.iteraciones}+{rt.vnd_llamadas} VND")
            st["vnd"] += rt.vnd_llamadas
            v = verificar_solucion(rt.solucion)
            if rt.vnd_llamadas == 0 or not v.factible or rt.costo != ri.costo or \
                    sin_tiempo(rt.traza) != sin_tiempo(ri.traza):
                fallos.append(f"B2 memético inst {k}: sin VND, inválida o no se reproduce")
    print(f"   B1-B3: {'OK' if not fallos else f'{len(fallos)} FALLOS'} | mejora media sobre la "
          f"constructiva {np.mean(st['mejora']):.1f} % (30 iteraciones, 8 hormigas) | reproducciones: "
          f"{st['repro']} | VND: {st['vnd']}")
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
             for k, g in enumerate((instancia_aleatoria, instancia_ajustada, instancia_aleatoria))]
    par = ParametrosACO(hormigas=5, max_iteraciones=6, tiempo_max=float("inf"))

    def ejecutar():
        salida = []
        for inst, sem in casos:
            vec = listas_vecinos(inst, 25)
            col = ColoniaCLRP(inst, sem, par, vec)
            pesos = pesos_iniciales(col)
            hs = []
            for _ in range(10):
                h = col.hormiga(*pesos)
                hs.append(None if h is None else (h[0], h[1][:h[2][h[4]]].tolist(), h[3].tolist(), h[5].tolist()))
            res = ColoniaCLRP(inst, sem, par, vec).correr()
            salida.append((hs, res.costo, sin_tiempo(res.traza)))
        return salida

    compilado = ejecutar()
    with python_puro():
        puro = ejecutar()
    iguales = compilado == puro
    print(f"   30 hormigas y 3 corridas del MMAS: {'OK, idénticos' if iguales else 'DISTINTOS'}")
    return [] if iguales else ["C: resultados distintos entre Numba y Python puro"]


def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de la colonia de hormigas MMAS (etapa 4)")
    ap.add_argument("--instancias", type=int, default=12, help="instancias aleatorias (B)")
    ap.add_argument("--reproducciones", type=int, default=4, help="reproducciones sin VND (B2)")
    ap.add_argument("--memeticas", type=int, default=4, help="reproducciones con VND (B2)")
    ap.add_argument("--reto", type=int, default=20, help="instancias del estilo del reto (A4)")
    ap.add_argument("--ajustadas", type=int, default=20, help="instancias muy ajustadas (A4)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEMILLA)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semilla {SEMILLA}")
    resultado = {"A": parte_a(rng, args.ajustadas, args.reto), "B": parte_b(args, rng), "C": parte_c(rng)}
    print("\n" + "=" * 70)
    for parte, fallos in resultado.items():
        print(f"{parte}: {'OK' if not fallos else f'{len(fallos)} FALLOS'}")
        for f in fallos[:5]:
            print(f"   - {f}")
    sys.exit(1 if any(resultado.values()) else 0)


if __name__ == "__main__":
    main()
