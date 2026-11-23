# =============================================================================
#  etapa5_tabu.py — Experimentos de desarrollo de la búsqueda tabú (etapa 5)
#
#  Para cada instancia pedida (por defecto las dos de desarrollo del plan,
#  mock_small_consolidation y mock_small_loose):
#    1. Constructiva (P01-P03) y, con cada semilla, el VND desde ella (línea
#       base de la etapa 2). La búsqueda tabú parte de esa misma solución: la
#       calcula dentro de su propio tiempo, con la misma semilla.
#    2. Variantes con cada semilla y el mismo límite de tiempo (AG03):
#         adaptativa   penalización adaptativa con oscilación estratégica (diseño);
#         estricta     rechazo de todo movimiento que aumente un exceso
#                      (vista previa de la ablación de la etapa 8).
#    3. Comprobaciones (checklist oficial de la etapa 5):
#         - la mejor reportada es factible con el verificador propio y el oficial;
#         - la variante adaptativa alterna entre soluciones factibles e
#           infactibles (cambios de factibilidad > 0) y la estricta nunca es
#           infactible;
#         - supera a la constructiva con búsqueda local (VND, misma semilla);
#         - la solución inicial de la tabú es exactamente la del VND.
#    4. Reproducción (AG03): la primera corrida adaptativa se repite con
#       max_iteraciones igual a las que completó y sin límite de tiempo; debe
#       dar el mismo costo y la misma traza.
#    5. Opcional (--linea-base): compara los costos del VND con los de
#       results/etapa2/linea_base.csv (deben ser idénticos: los recorridos
#       optimizados de T1 eligen los mismos movimientos).
#  Salidas en --salida:
#    tabu.csv                                 una fila por instancia, variante y semilla
#    trazas/<inst>_<variante>_<semilla>.csv   traza por iteración (todas las de las
#                                             primeras 3000; luego, una de cada 20)
#    tabla_tabu.md                            tabla para el informe (generada del CSV)
#    convergencia_<inst>.png / .pdf           convergencia y oscilación de lambda
#    *_tabu_<variante>_<semilla>.sol.txt      soluciones en el formato del reto
#
#  Uso (desde la raíz del proyecto):
#    python src/etapa5_tabu.py --instancias data/instances --hexaly data/hexaly \
#           --salida results/etapa5
#  Opciones útiles: --nombres todas, --semillas 2026,1,2, --tiempo 60,
#  --tiempo-medianas 180, --variantes adaptativa,estricta,
#  --linea-base results/etapa2/linea_base.csv.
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
from clrp_tabu import CAMPOS_TRAZA, ParametrosTabu, busqueda_tabu
from clrp_vnd import busqueda_local
from pruebas_constructiva import crear_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

TOL = 1e-6
DESARROLLO = "mock_small_consolidation,mock_small_loose"     # paso 4 del plan
NOMBRE = {"adaptativa": "adaptativa", "estricta": "estricta"}
COL = {c: k for k, c in enumerate(CAMPOS_TRAZA)}


def calentar() -> None:
    """Compila los núcleos con una instancia diminuta, para que los tiempos no
    incluyan la compilación."""
    inst = crear_instancia("calentamiento", [[0, 0], [50, 0]],
                           [[1, 1], [2, 2], [48, 1], [49, 2], [25, 5], [30, 3]], [1, 2, 1, 2, 1, 2], 3,
                           g=1.0, f=[5.0, 5.0], W=[100, 100], V=[5, 5])
    for pen in ("adaptativa", "estricta"):
        busqueda_tabu(inst, 0, ParametrosTabu(penalizacion=pen, max_iteraciones=60, frecuencia_deposito=10,
                                              iter_sin_mejora=20, k_vecinos=4, tiempo_max=float("inf")))


def brecha(costo: float, ref: float | None) -> float | None:
    return None if not ref else 100.0 * (costo - ref) / ref


def escribir_csv(archivo: Path, filas: list[dict]) -> None:
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def escribir_traza(archivo: Path, traza: np.ndarray) -> None:
    """Todas las iteraciones de las primeras 3000 y luego una de cada 20."""
    sel = np.flatnonzero((np.arange(traza.shape[0]) < 3000) | (np.arange(traza.shape[0]) % 20 == 19))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(CAMPOS_TRAZA)
        for fila in traza[sel]:
            w.writerow([int(x) if k not in (1, 2, 7, 8, 9, 12) else round(float(x), 4)
                        for k, x in enumerate(fila)])


def rachas(traza: np.ndarray) -> float:
    """Longitud media de las rachas de iteraciones factibles o infactibles."""
    f = traza[:, COL["factible"]].astype(int)
    cortes = np.flatnonzero(np.diff(f)) + 1
    return float(np.mean(np.diff(np.concatenate(([0], cortes, [len(f)]))))) if len(f) else 0.0


def coma(x, dec: int = 2) -> str:
    return "--" if x is None else f"{x:.{dec}f}".replace(".", ",")


def tabla_md(filas: list[dict], variantes: list[str], n_semillas: int, desarrollo: bool) -> str:
    """Brechas frente a Hexaly: constructiva, VND (media) y cada variante (media y
    mejor), depósitos de la mejor frente a Hexaly y % de iteraciones infactibles."""
    cab = "| Instancia | Constructiva | VND (media) | " + " | ".join(
        f"Tabú {NOMBRE[v]} media | mejor | Dep." for v in variantes) + " | % infact. (adapt.) |"
    sep = "|---|" + "---|" * (2 + 3 * len(variantes) + 1)
    lineas = [f"Tabla generada por etapa5_tabu.py ({'instancias de desarrollo' if desarrollo else 'exploración, parámetros por defecto'}; "
              f"{n_semillas} semillas; brecha en % frente a Hexaly).", "", cab, sep]
    for nombre in dict.fromkeys(f["instancia"] for f in filas):
        fi = [f for f in filas if f["instancia"] == nombre]
        celdas = [nombre.removeprefix("mock_"), coma(fi[0]["brecha_constructiva"]),
                  coma(float(np.mean([f["brecha_vnd"] for f in fi])))]
        for v in variantes:
            fv = [f for f in fi if f["variante"] == v]
            br = [f["brecha"] for f in fv]
            mejor = min(fv, key=lambda f: f["costo"])
            celdas += [coma(float(np.mean(br))), coma(min(br)), f"{mejor['depositos']}/{fi[0]['depositos_hexaly']}"]
        fa = [f["pct_infactibles"] for f in fi if f["variante"] == "adaptativa"]
        celdas.append(coma(float(np.mean(fa)), 1) if fa else "--")
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def figura(nombre: str, trazas: dict, ref: float | None, salida: Path) -> None:
    """(1) Convergencia de la mejor factible frente al tiempo; (2) oscilación:
    costo actual con las iteraciones infactibles sombreadas y lambda_Q, lambda_W
    y lambda_V (escala log.) en una ventana de 600 iteraciones de la primera
    corrida adaptativa."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colores = {"adaptativa": "tab:red", "estricta": "tab:blue"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for (variante, semilla), tr in trazas.items():
        primera = semilla == min(s for v, s in trazas if v == variante)
        y = tr[:, COL["mejor_factible"]]
        y = (100 * (y - ref) / ref) if ref else y
        ax1.step(tr[:, COL["tiempo"]], y, where="post", color=colores[variante], alpha=0.8, lw=1.2,
                 label=f"tabú {NOMBRE[variante]}" if primera else None)
    ax1.set_xlabel("tiempo (s)")
    ax1.set_ylabel("brecha frente a Hexaly (%)" if ref else "costo")
    ax1.set_title("Convergencia (mejor solución factible)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    clave = min((k for k in trazas if k[0] == "adaptativa"), default=None, key=lambda k: k[1])
    if clave is not None:
        tr = trazas[clave]
        a = min(1000, max(tr.shape[0] - 600, 0))
        w = tr[a:a + 600]
        it = w[:, COL["iteracion"]]
        y = w[:, COL["costo"]]
        y = (100 * (y - ref) / ref) if ref else y
        ax2.plot(it, y, color="black", lw=0.8, label="costo actual")
        inf = w[:, COL["factible"]] == 0
        ax2.fill_between(it, y.min(), y.max(), where=inf, color="tab:red", alpha=0.15, step="mid",
                         label="infactible")
        ax2.set_xlabel("iteración")
        ax2.set_ylabel("brecha del costo actual (%)" if ref else "costo actual")
        ax3 = ax2.twinx()
        for col, c in (("lambda_Q", "tab:green"), ("lambda_W", "tab:purple"), ("lambda_V", "tab:orange")):
            ax3.plot(it, w[:, COL[col]], color=c, lw=1.0, label=col.replace("lambda_", "λ_"))
        ax3.set_yscale("log")
        ax3.set_ylabel("peso de penalización")
        h1, l1 = ax2.get_legend_handles_labels()
        h2, l2 = ax3.get_legend_handles_labels()
        ax2.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=5)
        ax2.set_title(f"Oscilación estratégica (semilla {clave[1]})")
    fig.suptitle(nombre.removeprefix("mock_"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(salida / f"convergencia_{nombre}.{ext}", dpi=150)
    plt.close(fig)


def leer_linea_base(archivo: Path) -> dict:
    with open(archivo, encoding="utf-8") as fh:
        return {(f["instancia"], int(f["semilla"])): float(f["costo_vnd"])
                for f in csv.DictReader(fh) if f.get("inicio", "optimo") == "optimo"}


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos de desarrollo de la búsqueda tabú (etapa 5)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa5"))
    ap.add_argument("--nombres", default=DESARROLLO, help="instancias separadas por coma, o 'todas'")
    ap.add_argument("--semillas", default="2026,1,2")
    ap.add_argument("--tiempo", type=float, default=60.0, help="segundos por corrida")
    ap.add_argument("--tiempo-medianas", type=float, default=None,
                    help="segundos por corrida con 600 clientes o más (por defecto, --tiempo)")
    ap.add_argument("--variantes", default="adaptativa,estricta")
    ap.add_argument("--linea-base", type=Path, default=None, help="linea_base.csv de la etapa 2 para comparar")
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
    base = leer_linea_base(args.linea_base) if args.linea_base else None
    par0 = ParametrosTabu()
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semillas {semillas} | {args.tiempo:g} s por corrida "
          f"(medianas: {args.tiempo_medianas or args.tiempo:g} s) | permanencia {par0.permanencia}, "
          f"sin mejora {par0.iter_sin_mejora}, depósitos cada {par0.frecuencia_deposito}, mu {par0.mu}")
    print("Compilando núcleos...")
    calentar()

    fallos: list[str] = []
    filas: list[dict] = []
    primera = None
    comparadas = iguales_base = 0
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
        if base is not None:
            for s, c in vnd.items():
                if (inst.nombre, s) in base:
                    comparadas += 1
                    if abs(round(c, 2) - base[(inst.nombre, s)]) < 0.005:
                        iguales_base += 1
                    else:
                        fallos.append(f"{inst.nombre} semilla {s}: el VND da {c:.2f} y la línea base "
                                      f"{base[(inst.nombre, s)]:.2f}")
        trazas = {}
        for variante in variantes:
            for semilla in semillas:
                par = ParametrosTabu(penalizacion=variante, tiempo_max=tiempo)
                r = busqueda_tabu(inst, semilla, par, vec)
                archivo = args.salida / f"{inst.nombre}_tabu_{variante}_{semilla}.sol.txt"
                escribir_solucion(r.solucion, archivo, etiqueta=f"UNAL tabu {variante} semilla {semilla}")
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
                pct_inf = 100.0 * r.iteraciones_infactibles / max(r.iteraciones, 1)
                if variante == "adaptativa" and r.cambios_factibilidad == 0:
                    fallos.append(f"{inst.nombre} {semilla}: la adaptativa no alterna factible/infactible")
                if variante == "estricta" and r.iteraciones_infactibles:
                    fallos.append(f"{inst.nombre} {semilla}: la estricta visitó soluciones infactibles")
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
                    "iteraciones": r.iteraciones,
                    "iter_por_segundo": round(r.iteraciones / max(r.tiempo, 1e-9), 1),
                    "tiempo": round(r.tiempo, 2), "tiempo_mejor": round(r.tiempo_mejor, 2),
                    "iteracion_mejor": r.iteracion_mejor,
                    "pct_infactibles": round(pct_inf, 2),
                    "cambios_factibilidad": r.cambios_factibilidad,
                    "racha_media": round(rachas(tr), 1),
                    "lambda_Q_mediana": round(float(np.median(tr[:, COL["lambda_Q"]])), 3),
                    "lambda_W_mediana": round(float(np.median(tr[:, COL["lambda_W"]])), 3),
                    "lambda_V_mediana": round(float(np.median(tr[:, COL["lambda_V"]])), 3),
                    **{f"mov_{k}": v for k, v in r.movimientos.items()},
                    **{f"dep_{k}": v for k, v in r.operaciones_deposito.items()},
                    "aspiraciones": r.aspiraciones, "diversificaciones": r.diversificaciones,
                    "configuraciones_deposito": r.configuraciones_deposito,
                    "depositos": len(r.solucion.depositos_abiertos()),
                    "depositos_hexaly": len(hexaly.depositos_abiertos()) if hexaly else None,
                    "rutas": r.solucion.num_rutas(),
                    "propio": propio.factible, "oficial": ok_oficial,
                }
                filas.append(fila)
                trazas[(variante, semilla)] = tr
                escribir_traza(args.salida / "trazas" / f"{inst.nombre}_{variante}_{semilla}.csv", tr)
                txt_b = f" ({fila['brecha']:+.2f} %)" if ref else ""
                txt_d = f"{fila['depositos']}" + (f"/{fila['depositos_hexaly']}" if hexaly else "")
                print(f"   tabú {variante:10s} semilla {semilla:5d}: {r.costo:10.2f}{txt_b} | "
                      f"{r.iteraciones} it. ({fila['iter_por_segundo']:.0f}/s), mejor a los "
                      f"{r.tiempo_mejor:.1f} s | dep. {txt_d} | infactibles {pct_inf:.0f} % "
                      f"(racha media {fila['racha_media']}) | config. dep. {r.configuraciones_deposito} | "
                      f"propio {propio.factible}, oficial {ok_oficial}")
                if primera is None and variante == "adaptativa":
                    primera = (inst, semilla, par, vec, r)
        figura(inst.nombre, trazas, ref, args.salida)

    if base is not None:
        print(f"\nLínea base de la etapa 2: {iguales_base} de {comparadas} costos del VND idénticos")
        if comparadas == 0:
            fallos.append("no se encontró ninguna corrida comparable en la línea base")

    # Reproducción (AG03).
    if primera is not None and not args.sin_reproduccion:
        inst, semilla, par, vec, r = primera
        par2 = ParametrosTabu(**{**vars(par), "tiempo_max": float("inf"), "max_iteraciones": r.iteraciones})
        t0 = time.perf_counter()
        r2 = busqueda_tabu(inst, semilla, par2, vec)
        iguales = r2.costo == r.costo and np.array_equal(r.traza[:, :-1], r2.traza[:, :-1])
        print(f"\nReproducción de la primera corrida adaptativa con {r.iteraciones} iteraciones: "
              f"{'OK, idéntica' if iguales else 'DISTINTA'} ({time.perf_counter() - t0:.1f} s)")
        if not iguales:
            fallos.append("la primera corrida no se reproduce por iteraciones (AG03)")

    escribir_csv(args.salida / "tabu.csv", filas)
    if all(f["brecha"] is not None for f in filas):
        (args.salida / "tabla_tabu.md").write_text(
            tabla_md(filas, variantes, len(semillas), args.nombres == DESARROLLO), encoding="utf-8")
    print(f"\nResultados en {args.salida / 'tabu.csv'}; trazas, figuras y tabla en {args.salida}")
    print("\n" + "=" * 70)
    print("Comprobaciones: " + ("OK" if not fallos else f"{len(fallos)} FALLOS"))
    for f in fallos[:10]:
        print(f"   - {f}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
