# =============================================================================
#  etapa6_vns.py — Experimentos de desarrollo de la VNS general (etapa 6)
#
#  Para cada instancia pedida (por defecto las dos de desarrollo del plan,
#  mock_small_consolidation y mock_small_loose; con --instancias
#  data/diagnostico, las instancias de diagnóstico, sin Hexaly):
#    1. Constructiva (P01-P03) y, con cada semilla, el VND desde ella (línea
#       base de la etapa 2). La VNS parte de esa misma solución: la calcula
#       dentro de su propio tiempo, con la misma semilla.
#    2. Variantes con cada semilla y el mismo límite de tiempo (AG03):
#         clientes   N4 cierra e intercambia depósitos reinsertando clientes
#                    (diseño, VNS02);
#         rutas      N4 con las operaciones de la etapa 1, que mueven rutas
#                    completas (D21): comparador de la decisión VNS02.
#    3. Comprobaciones (checklist oficial de la etapa 6):
#         - todas las soluciones son factibles en todo momento: el módulo
#           comprueba cada x' (tras la sacudida) y cada x'' (tras el VND) y
#           se detiene si alguna es infactible; la reportada pasa además el
#           verificador propio y el oficial;
#         - supera a la constructiva con búsqueda local (VND, misma semilla);
#         - la solución inicial de la VNS es exactamente la del VND;
#         - se cuentan las mejoras por vecindario (CSV, tabla y figura).
#    4. Reproducción (AG03): la primera corrida de la variante 'clientes' se
#       repite con max_iteraciones igual a las que completó y sin límite de
#       tiempo; debe dar el mismo costo y la misma traza.
#  Salidas en --salida:
#    vns.csv                                  una fila por instancia, variante y semilla
#    trazas/<inst>_<variante>_<semilla>.csv   traza por iteración (todas las de las
#                                             primeras 3000; luego, una de cada 20)
#    tabla_vns.md                             tabla para el informe (generada del CSV)
#    convergencia_<inst>.png / .pdf           convergencia y mejoras por vecindario
#    mejoras_por_vecindario.png / .pdf        figura de todas las instancias (paso 3)
#    *_vns_<variante>_<semilla>.sol.txt       soluciones en el formato del reto
#
#  Uso (desde la raíz del proyecto):
#    python src/etapa6_vns.py --instancias data/instances --hexaly data/hexaly \
#           --salida results/etapa6
#  Opciones útiles: --nombres todas, --semillas 2026,1,2, --tiempo 60,
#  --tiempo-medianas 180, --variantes clientes,rutas.
#  Código de salida 1 si alguna comprobación falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

from clrp_base import escribir_solucion, leer_instancia, leer_solucion, verificar_oficial, verificar_solucion
from clrp_constructiva import constructiva
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from clrp_vnd import busqueda_local
from clrp_vns import CAMPOS_TRAZA, NOMBRES_VEC, ParametrosVNS, vns
from pruebas_constructiva import crear_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

TOL = 1e-6
DESARROLLO = "mock_small_consolidation,mock_small_loose"     # paso 4 del plan
NOMBRE = {"clientes": "N4 por clientes", "rutas": "N4 por rutas (D21)"}
ETIQ = {"relocate": "N1 relocate", "swap": "N2 swap", "segmentos": "N3 segmentos", "deposito": "N4 depósito"}
COL = {c: k for k, c in enumerate(CAMPOS_TRAZA)}


def calentar() -> None:
    """Compila los núcleos con una instancia diminuta, para que los tiempos no
    incluyan la compilación."""
    inst = crear_instancia("calentamiento", [[0, 0], [50, 0], [25, 40]],
                           [[1, 1], [2, 2], [48, 1], [49, 2], [25, 5], [30, 3], [24, 38], [26, 39]],
                           [1, 2, 1, 2, 1, 2, 1, 2], 4, g=1.0, f=[5.0, 5.0, 5.0], W=[100, 100, 100],
                           V=[5, 5, 5])
    for n4 in ("clientes", "rutas"):
        vns(inst, 0, ParametrosVNS(n4=n4, max_iteraciones=40, k_vecinos=4, tiempo_max=float("inf")))


def brecha(costo: float, ref: float | None) -> float | None:
    return None if not ref else 100.0 * (costo - ref) / ref


def escribir_csv(archivo: Path, filas: list[dict]) -> None:
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def escribir_traza(archivo: Path, traza: np.ndarray) -> None:
    """Todas las iteraciones de las primeras 3000 y luego una de cada 20
    (siempre se guardan las iteraciones con mejora)."""
    idx = np.arange(traza.shape[0])
    sel = np.flatnonzero((idx < 3000) | (idx % 20 == 19) | (traza[:, COL["mejora"]] == 1))
    reales = {COL["costo_sacudida"], COL["costo_vnd"], COL["costo_actual"], COL["tiempo"]}
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CAMPOS_TRAZA)
        for fila in traza[sel]:
            w.writerow([round(float(x), 4) if k in reales else int(x) for k, x in enumerate(fila)])


def coma(x, dec: int = 2) -> str:
    return "--" if x is None else f"{x:.{dec}f}".replace(".", ",")


def tabla_md(filas: list[dict], variantes: list[str], n_semillas: int, desarrollo: bool) -> str:
    """Con Hexaly: brechas de la constructiva, el VND (media) y cada variante
    (media y mejor) con sus depósitos. Sin Hexaly: mejora de cada variante
    frente al VND de la misma semilla. Además, las mejoras por vecindario de
    la primera variante (media de las semillas)."""
    hay_ref = all(f["brecha"] is not None for f in filas)
    if hay_ref:
        cab = "| Instancia | Constructiva | VND (media) | " + " | ".join(
            f"VNS {NOMBRE[v]} media | mejor | Dep." for v in variantes)
        ncol = 2 + 3 * len(variantes)
        titulo = "brecha en % frente a Hexaly"
    else:
        cab = "| Instancia | " + " | ".join(f"VNS {NOMBRE[v]} frente al VND, media | mejor | Dep." for v in variantes)
        ncol = 3 * len(variantes)
        titulo = "cambio en % frente al VND de la misma semilla (negativo = mejor); sin solución de Hexaly"
    cab += " | Mejoras N1/N2/N3/N4 (media) | Config. visitadas (media) |"
    sep = "|---|" + "---|" * (ncol + 2)
    origen = "instancias de desarrollo" if desarrollo else "exploración o diagnóstico, parámetros por defecto"
    lineas = [f"Tabla generada por etapa6_vns.py ({origen}; {n_semillas} semillas; {titulo}).", "", cab, sep]
    for nombre in dict.fromkeys(f["instancia"] for f in filas):
        fi = [f for f in filas if f["instancia"] == nombre]
        celdas = [nombre.removeprefix("mock_")]
        if hay_ref:
            celdas += [coma(fi[0]["brecha_constructiva"]), coma(float(np.mean([f["brecha_vnd"] for f in fi])))]
        for v in variantes:
            fv = [f for f in fi if f["variante"] == v]
            col = "brecha" if hay_ref else "cambio_vs_vnd"
            val = [f[col] for f in fv]
            mejor = min(fv, key=lambda f: f["costo"])
            dep = f"{mejor['depositos']}/{fi[0]['depositos_hexaly']}" if hay_ref else str(mejor["depositos"])
            celdas += [coma(float(np.mean(val))), coma(min(val)), dep]
        f0 = [f for f in fi if f["variante"] == variantes[0]]
        celdas.append("/".join(coma(float(np.mean([f[f"mejoras_{v}"] for f in f0])), 1) for v in NOMBRES_VEC))
        celdas.append(coma(float(np.mean([f["configuraciones_visitadas"] for f in f0])), 1))
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def figura_instancia(nombre: str, resultados: dict, ref: float | None, salida: Path) -> None:
    """(1) Convergencia de la solución actual (la mejor) frente al tiempo;
    (2) mejoras por vecindario de cada variante (suma de las semillas)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colores = {"clientes": "tab:red", "rutas": "tab:blue"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    vistos = set()
    for (variante, semilla), r in resultados.items():
        tr = r.traza
        y = tr[:, COL["costo_actual"]]
        y = (100 * (y - ref) / ref) if ref else y
        ax1.step(tr[:, COL["tiempo"]], y, where="post", color=colores[variante], alpha=0.8, lw=1.2,
                 label=f"VNS {NOMBRE[variante]}" if variante not in vistos else None)
        vistos.add(variante)
    ax1.set_xlabel("tiempo (s)")
    ax1.set_ylabel("brecha frente a Hexaly (%)" if ref else "costo")
    ax1.set_title("Convergencia (solución actual = mejor)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    variantes = list(dict.fromkeys(v for v, _ in resultados))
    x = np.arange(len(NOMBRES_VEC))
    ancho = 0.8 / len(variantes)
    for k, v in enumerate(variantes):
        tot = [sum(r.por_vecindario[n]["mejoras"] for (vv, _), r in resultados.items() if vv == v)
               for n in NOMBRES_VEC]
        ax2.bar(x + k * ancho - 0.4 + ancho / 2, tot, ancho, color=colores[v], label=f"VNS {NOMBRE[v]}")
    ax2.set_xticks(x, [ETIQ[n] for n in NOMBRES_VEC], fontsize=8)
    ax2.set_ylabel("mejoras (suma de las semillas)")
    ax2.set_title("Vecindario de sacudida que produjo cada mejora")
    ax2.grid(alpha=0.3, axis="y")
    ax2.legend(fontsize=8)
    fig.suptitle(nombre.removeprefix("mock_"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(salida / f"convergencia_{nombre}.{ext}", dpi=150)
    plt.close(fig)


def figura_mejoras(filas: list[dict], variante: str, salida: Path) -> None:
    """Figura del paso 3 del plan: por instancia, qué parte de las mejoras
    (número y monto) produjo cada vecindario de sacudida."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nombres = list(dict.fromkeys(f["instancia"] for f in filas if f["variante"] == variante))
    if not nombres:
        return
    colores = ("tab:blue", "tab:orange", "tab:green", "tab:red")
    fig, axes = plt.subplots(1, 2, figsize=(11, 0.45 * len(nombres) + 1.8), sharey=True)
    for ax, clave, titulo in ((axes[0], "mejoras", "número de mejoras"), (axes[1], "monto", "monto de la mejora")):
        izq = np.zeros(len(nombres))
        for c, v in zip(colores, NOMBRES_VEC):
            val = np.array([sum(f[f"{clave}_{v}"] for f in filas if f["instancia"] == n and f["variante"] == variante)
                            for n in nombres], dtype=float)
            tot = np.array([sum(f[f"{clave}_{w}"] for w in NOMBRES_VEC for f in filas
                                if f["instancia"] == n and f["variante"] == variante) for n in nombres], dtype=float)
            pct = 100 * val / np.maximum(tot, 1e-9)
            ax.barh(range(len(nombres)), pct, left=izq, color=c, label=ETIQ[v])
            izq += pct
        ax.set_xlabel(f"% del {titulo}")
        ax.set_xlim(0, 100)
        ax.grid(alpha=0.3, axis="x")
    axes[0].set_yticks(range(len(nombres)), [n.removeprefix("mock_") for n in nombres], fontsize=8)
    axes[0].invert_yaxis()
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"Mejoras por vecindario de sacudida (VNS, {NOMBRE[variante]}; suma de las semillas)")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(salida / f"mejoras_por_vecindario.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos de desarrollo de la VNS (etapa 6)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa6"))
    ap.add_argument("--nombres", default=DESARROLLO, help="instancias separadas por coma, o 'todas'")
    ap.add_argument("--semillas", default="2026,1,2")
    ap.add_argument("--tiempo", type=float, default=60.0, help="segundos por corrida")
    ap.add_argument("--tiempo-medianas", type=float, default=None,
                    help="segundos por corrida con 600 clientes o más (por defecto, --tiempo)")
    ap.add_argument("--variantes", default="clientes,rutas")
    ap.add_argument("--sin-reproduccion", action="store_true", help="omite la prueba de AG03")
    args = ap.parse_args()
    semillas = [int(s) for s in args.semillas.split(",")]
    variantes = [v.strip() for v in args.variantes.split(",")]
    if any(v not in NOMBRE for v in variantes):
        sys.exit(f"variantes válidas: {', '.join(NOMBRE)}")
    archivos = sorted(args.instancias.glob("*.txt"))
    if args.nombres != "todas":
        pedidas = [x.strip() for x in args.nombres.split(",")]
        archivos = [a for a in archivos if a.stem in pedidas]
    if not archivos:
        sys.exit(f"no hay instancias en {args.instancias} con los nombres pedidos")
    (args.salida / "trazas").mkdir(parents=True, exist_ok=True)
    par0 = ParametrosVNS()
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semillas {semillas} | {args.tiempo:g} s por corrida "
          f"(medianas: {args.tiempo_medianas or args.tiempo:g} s) | vecindarios {par0.vecindarios}, "
          f"intensidad {par0.intensidad}, segmentos 1-{par0.largo_segmento}, intentos {par0.intentos}")
    print("Compilando núcleos...")
    calentar()

    fallos: list[str] = []
    filas: list[dict] = []
    primera = None
    comprobadas = 0
    for ruta in archivos:
        inst = leer_instancia(ruta)
        tiempo = args.tiempo_medianas if (args.tiempo_medianas and inst.n >= 600) else args.tiempo
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        ref = hexaly.costo() if hexaly else None
        vec = listas_vecinos(inst, 25)
        sol0, _ = constructiva(inst)
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m}) | Hexaly "
              f"{format(ref, '.2f') if ref else '--'} | constructiva {sol0.costo():.2f}"
              f"{f' ({brecha(sol0.costo(), ref):+.2f} %)' if ref else ''} | {tiempo:g} s")
        vnd = {s: busqueda_local(inst, sol0, s, vec)[0].costo() for s in semillas}
        print("   VND (línea base): " + ", ".join(f"{brecha(c, ref):+.2f} %" if ref else f"{c:.2f}"
                                                for c in vnd.values()))
        resultados = {}
        for variante in variantes:
            for semilla in semillas:
                par = ParametrosVNS(n4=variante, tiempo_max=tiempo)
                r = vns(inst, semilla, par, vec)
                archivo = args.salida / f"{inst.nombre}_vns_{variante}_{semilla}.sol.txt"
                escribir_solucion(r.solucion, archivo, etiqueta=f"UNAL vns {variante} semilla {semilla}")
                propio = verificar_solucion(r.solucion)
                oficial = verificar_oficial(ruta, archivo)
                ok_oficial = None if oficial is None else bool(oficial.feasible)
                if not propio.factible or ok_oficial is False:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: solución no factible")
                if abs(r.costo_inicial - vnd[semilla]) > 1e-4:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: la inicial no es la del VND")
                if r.costo >= vnd[semilla] - TOL:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: no supera al VND")
                tr = r.traza
                aplicadas = int((tr[:, COL["movimientos"]] > 0).sum())
                comprobadas += 2 * aplicadas      # cada x' y cada x'' se comprobó factible
                pv = r.por_vecindario
                fila = {
                    "instancia": inst.nombre, "n": inst.n, "m": inst.m, "variante": variante,
                    "semilla": semilla, "tiempo_limite": tiempo,
                    "costo_hexaly": None if ref is None else round(ref, 2),
                    "costo_constructiva": round(sol0.costo(), 2),
                    "brecha_constructiva": None if ref is None else round(brecha(sol0.costo(), ref), 3),
                    "costo_vnd": round(vnd[semilla], 2),
                    "brecha_vnd": None if ref is None else round(brecha(vnd[semilla], ref), 3),
                    "costo": round(r.costo, 2),
                    "brecha": None if ref is None else round(brecha(r.costo, ref), 3),
                    "cambio_vs_vnd": round(brecha(r.costo, vnd[semilla]), 3),
                    "iteraciones": r.iteraciones,
                    "iter_por_segundo": round(r.iteraciones / max(r.tiempo, 1e-9), 1),
                    "tiempo": round(r.tiempo, 2), "tiempo_mejor": round(r.tiempo_mejor, 2),
                    "iteracion_mejor": r.iteracion_mejor,
                    "soluciones_comprobadas": 2 * aplicadas,
                    **{f"{k}_{v}": pv[v][k] for v in NOMBRES_VEC
                       for k in ("intentos", "fallidas", "movimientos", "rechazos", "mejoras", "monto")},
                    "pct_fallidas_deposito": round(100 * pv["deposito"]["fallidas"]
                                                   / max(pv["deposito"]["intentos"], 1), 2),
                    "configuraciones_visitadas": r.configuraciones_visitadas,
                    "configuraciones_aceptadas": r.configuraciones_aceptadas,
                    "depositos": len(r.solucion.depositos_abiertos()),
                    "depositos_hexaly": len(hexaly.depositos_abiertos()) if hexaly else None,
                    "rutas": r.solucion.num_rutas(),
                    "propio": propio.factible, "oficial": ok_oficial,
                }
                filas.append(fila)
                resultados[(variante, semilla)] = r
                escribir_traza(args.salida / "trazas" / f"{inst.nombre}_{variante}_{semilla}.csv", tr)
                txt_b = f" ({fila['brecha']:+.2f} %)" if ref else f" ({fila['cambio_vs_vnd']:+.2f} % vs VND)"
                txt_d = f"{fila['depositos']}" + (f"/{fila['depositos_hexaly']}" if hexaly else "")
                print(f"   VNS {variante:8s} semilla {semilla:5d}: {r.costo:10.2f}{txt_b} | "
                      f"{r.iteraciones} it. ({fila['iter_por_segundo']:.0f}/s), mejor a los "
                      f"{r.tiempo_mejor:.1f} s | dep. {txt_d} | mejoras N1-N4 "
                      f"{[pv[v]['mejoras'] for v in NOMBRES_VEC]} | N4 fallida {fila['pct_fallidas_deposito']:.1f} % | "
                      f"config. {r.configuraciones_visitadas}/{r.configuraciones_aceptadas} | "
                      f"propio {propio.factible}, oficial {ok_oficial}")
                if primera is None and variante == "clientes":
                    primera = (inst, semilla, par, vec, r)
        figura_instancia(inst.nombre, resultados, ref, args.salida)

    print(f"\nSoluciones comprobadas factibles durante la búsqueda (x' y x''): {comprobadas}")

    # Reproducción (AG03).
    if primera is not None and not args.sin_reproduccion:
        inst, semilla, par, vec, r = primera
        par2 = ParametrosVNS(**{**vars(par), "tiempo_max": float("inf"), "max_iteraciones": r.iteraciones})
        t0 = time.perf_counter()
        r2 = vns(inst, semilla, par2, vec)
        iguales = r2.costo == r.costo and np.array_equal(r.traza[:, :-1], r2.traza[:, :-1])
        print(f"\nReproducción de la primera corrida 'clientes' con {r.iteraciones} iteraciones: "
              f"{'OK, idéntica' if iguales else 'DISTINTA'} ({time.perf_counter() - t0:.1f} s)")
        if not iguales:
            fallos.append("la primera corrida no se reproduce por iteraciones (AG03)")

    escribir_csv(args.salida / "vns.csv", filas)
    (args.salida / "tabla_vns.md").write_text(
        tabla_md(filas, variantes, len(semillas), args.nombres == DESARROLLO), encoding="utf-8")
    figura_mejoras(filas, variantes[0], args.salida)
    print(f"\nResultados en {args.salida / 'vns.csv'}; trazas, figuras y tabla en {args.salida}")
    print("\n" + "=" * 70)
    print("Comprobaciones: " + ("OK" if not fallos else f"{len(fallos)} FALLOS"))
    for f in fallos[:10]:
        print(f"   - {f}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
