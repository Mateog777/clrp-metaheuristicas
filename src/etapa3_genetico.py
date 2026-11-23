# =============================================================================
#  etapa3_genetico.py — Experimentos de desarrollo del genético (etapa 3, paso 4)
#
#  Para cada instancia pedida (por defecto las dos de desarrollo del plan,
#  mock_small_consolidation y mock_small_loose):
#    1. Constructiva (P01-P03) y, con cada semilla, el VND desde ella (línea
#       base de la etapa 2), para comparar.
#    2. Genético puro (k_memetico = 0) y memético (k_memetico = 10, AG18) con
#       cada semilla y el mismo límite de tiempo (AG03).
#    3. Comprobaciones (checklist oficial de la etapa 3):
#         - la solución reportada pasa el verificador propio y el oficial;
#         - supera a la constructiva;
#         - la traza por generación (mejor, media, factibles, diversidad de
#           depósitos y de rutas, depósitos del mejor) queda guardada.
#    4. Reproducción (AG03): la primera corrida memética (o la primera, si no
#       hay memética) se repite con max_generaciones y max_llamadas_vnd iguales
#       a los que completó y sin límite de tiempo; debe dar el mismo costo y la
#       misma traza.
#  Salidas en --salida:
#    genetico.csv                     una fila por instancia, variante y semilla
#    trazas/<inst>_<variante>_<semilla>.csv   traza por generación
#    tabla_genetico.tex               tabla para el informe (generada del CSV)
#    convergencia_<inst>.png / .pdf   curvas de convergencia y de diversidad
#    *_ag_<variante>_<semilla>.sol.txt  soluciones en el formato del reto
#
#  Uso (desde la raíz del proyecto):
#    python src/etapa3_genetico.py --instancias data/instances --hexaly data/hexaly \
#           --salida results/etapa3
#  Opciones útiles: --nombres todas  (las 10 instancias), --semillas 2026,1,2,
#  --tiempo 60, --variantes puro,memetico.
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
from clrp_genetico import K_MEMETICO, ParametrosAG, algoritmo_genetico
from clrp_vnd import busqueda_local
from pruebas_constructiva import crear_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

TOL = 1e-6
DESARROLLO = "mock_small_consolidation,mock_small_loose"     # paso 4 del plan
UMBRAL_COLAPSO = 0.01      # diversidad de depósitos por debajo de esto = colapsada
NOMBRE = {"puro": "puro", "memetico": "memético"}          # para tablas y figuras


def calentar() -> None:
    """Compila los núcleos (decodificador, operadores y VND) con una instancia
    diminuta, para que los tiempos no incluyan la compilación."""
    inst = crear_instancia("calentamiento", [[0, 0], [50, 0]],
                           [[1, 1], [2, 2], [48, 1], [49, 2], [25, 5], [30, 3]], [1, 2, 1, 2, 1, 2], 3,
                           g=1.0, f=[5.0, 5.0], W=[100, 100], V=[5, 5])
    for k in (0, 1):
        algoritmo_genetico(inst, 0, ParametrosAG(tam_poblacion=4, max_generaciones=2, k_memetico=k,
                                                 k_vecinos=4))


def brecha(costo: float, ref: float | None) -> float | None:
    return None if not ref else 100.0 * (costo - ref) / ref


def num(x, dec: int = 1) -> str:
    """Número con coma decimal y espacio fino de miles, para LaTeX en español."""
    if x is None:
        return "--"
    texto = f"{abs(x):,.{dec}f}".replace(",", "\\,").replace(".", "{,}")
    return f"$-${texto}" if x < -0.5 * 10 ** (-dec) else texto


def escribir_csv(archivo: Path, filas: list[dict]) -> None:
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def colapso(traza: list[dict]) -> tuple[int | None, float | None]:
    """Primera generación (y su tiempo) con diversidad de depósitos bajo el umbral."""
    for f in traza:
        if f["div_depositos"] < UMBRAL_COLAPSO:
            return f["generacion"], f["tiempo"]
    return None, None


def tabla_latex(filas: list[dict], variantes: list[str], n_semillas: int, tiempo: float,
                desarrollo: bool = True) -> str:
    """Brechas frente a Hexaly: constructiva, VND (media) y cada variante del
    genético (media y mejor de las semillas), con los depósitos de la mejor."""
    instancias = list(dict.fromkeys(f["instancia"] for f in filas))
    cuerpo = []
    for nombre in instancias:
        fi = [f for f in filas if f["instancia"] == nombre]
        celdas = [f"\\texttt{{{nombre.removeprefix('mock_').replace('_', chr(92) + '_')}}}",
                  num(fi[0]["brecha_constructiva"]), num(float(np.mean([f["brecha_vnd"] for f in fi])))]
        for v in variantes:
            fv = [f for f in fi if f["variante"] == v]
            br = [f["brecha"] for f in fv]
            mejor = min(fv, key=lambda f: f["costo"])
            celdas += [num(float(np.mean(br))), num(min(br)),
                       f"{mejor['depositos']}/{fi[0]['depositos_hexaly']}"]
        cuerpo.append(" & ".join(celdas) + " \\\\")
    cab_var = " & ".join(f"\\multicolumn{{3}}{{c}}{{AG {NOMBRE[v]}}}" for v in variantes)
    sub_var = " & ".join("media & mejor & Dep." for _ in variantes)
    return "\n".join([
        "% Generado por etapa3_genetico.py. No editar a mano.",
        "\\begin{table}",
        "\\caption{Algoritmo genético en las instancias "
        + ("de desarrollo" if desarrollo else "de exploración (parámetros por defecto, sin ajuste)")
        + ". Brecha (\\%) frente a "
        f"Hexaly de la constructiva, del VND (media de {n_semillas} semillas) y del genético puro "
        f"y memético (media y mejor de {n_semillas} semillas, {num(tiempo, 0)} s por corrida); "
        "depósitos de la mejor corrida frente a los de Hexaly.}",
        "\\label{tab:genetico}",
        "\\centering\\small",
        "\\begin{tabular}{lrr" + "rrc" * len(variantes) + "}",
        "\\hline",
        f" & & & {cab_var} \\\\",
        f"Instancia & Constr. & VND & {sub_var} \\\\",
        "\\hline",
        *cuerpo,
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])


def figura(nombre: str, trazas: dict, ref: float | None, salida: Path) -> None:
    """Curvas de convergencia (mejor factible) y de diversidad frente al tiempo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colores = {"puro": "tab:blue", "memetico": "tab:red"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (variante, semilla), traza in trazas.items():
        t = [f["tiempo"] for f in traza]
        y = [brecha(f["mejor_costo"], ref) if ref else f["mejor_costo"] for f in traza]
        primera = semilla == min(s for v, s in trazas if v == variante)
        ax1.step(t, y, where="post", color=colores.get(variante, "gray"), alpha=0.8, lw=1.2,
                 label=f"AG {NOMBRE[variante]}" if primera else None)
        ax2.plot(t, [f["div_depositos"] for f in traza], color=colores.get(variante, "gray"),
                 lw=1.0, alpha=0.8, label=f"depósitos ({NOMBRE[variante]})" if primera else None)
        ax2.plot(t, [f["div_rutas"] for f in traza], color=colores.get(variante, "gray"), ls="--",
                 lw=1.0, alpha=0.8, label=f"rutas ({NOMBRE[variante]})" if primera else None)
    ax1.set_xlabel("tiempo (s)")
    ax1.set_ylabel("brecha frente a Hexaly (%)" if ref else "costo")
    ax1.set_title("Convergencia (mejor factible)")
    ax1.grid(alpha=0.3)
    ax1.legend()
    ax2.set_xlabel("tiempo (s)")
    ax2.set_ylabel("diversidad")
    ax2.set_title("Diversidad de la población")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(nombre.removeprefix("mock_"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(salida / f"convergencia_{nombre}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos de desarrollo del genético (etapa 3)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa3"))
    ap.add_argument("--nombres", default=DESARROLLO, help="instancias separadas por coma, o 'todas'")
    ap.add_argument("--semillas", default="2026,1,2")
    ap.add_argument("--tiempo", type=float, default=60.0, help="segundos por corrida")
    ap.add_argument("--variantes", default="puro,memetico")
    ap.add_argument("--tam-poblacion", type=int, default=50)
    ap.add_argument("--c-mutacion", type=float, default=1.0)
    ap.add_argument("--sin-reproduccion", action="store_true", help="omite la prueba de AG03")
    args = ap.parse_args()
    semillas = [int(s) for s in args.semillas.split(",")]
    variantes = [v.strip() for v in args.variantes.split(",")]
    if any(v not in ("puro", "memetico") for v in variantes):
        sys.exit("las variantes válidas son 'puro' y 'memetico'")
    archivos = sorted(args.instancias.glob("*.txt"))
    if args.nombres != "todas":
        pedidas = [x.strip() for x in args.nombres.split(",")]
        archivos = [a for a in archivos if a.stem in pedidas]
    if not archivos:
        sys.exit(f"no hay instancias en {args.instancias} con los nombres pedidos")
    (args.salida / "trazas").mkdir(parents=True, exist_ok=True)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semillas {semillas} | {args.tiempo:g} s por corrida "
          f"| población {args.tam_poblacion}, c = {args.c_mutacion:g}, k memético = {K_MEMETICO}")
    print("Compilando núcleos...")
    calentar()

    fallos: list[str] = []
    filas: list[dict] = []
    primera_corrida = None
    for ruta in archivos:
        inst = leer_instancia(ruta)
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        ref = hexaly.costo() if hexaly else None
        vec = listas_vecinos(inst, 25)
        sol0, _ = constructiva(inst)
        print(f"\n=== {inst.nombre} (n={inst.n}, m={inst.m}) | Hexaly "
              f"{format(ref, '.2f') if ref else '--'} | constructiva {sol0.costo():.2f}"
              f"{f' ({brecha(sol0.costo(), ref):+.2f} %)' if ref else ''}")
        vnd = {s: busqueda_local(inst, sol0, s, vec)[0].costo() for s in semillas}
        print("   VND (línea base): " + ", ".join(f"{brecha(c, ref):+.2f} %" if ref else f"{c:.2f}"
                                                for c in vnd.values()))
        trazas = {}
        for variante in variantes:
            k = K_MEMETICO if variante == "memetico" else 0
            for semilla in semillas:
                par = ParametrosAG(tam_poblacion=args.tam_poblacion, c_mutacion=args.c_mutacion,
                                   k_memetico=k, tiempo_max=args.tiempo)
                r = algoritmo_genetico(inst, semilla, par, vec, sol0)
                archivo = args.salida / f"{inst.nombre}_ag_{variante}_{semilla}.sol.txt"
                escribir_solucion(r.solucion, archivo, etiqueta=f"UNAL AG {variante} semilla {semilla}")
                propio = verificar_solucion(r.solucion)
                oficial = verificar_oficial(ruta, archivo)
                ok_oficial = None if oficial is None else bool(oficial.feasible)
                if not propio.factible or ok_oficial is False:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: solución no factible")
                if r.costo >= sol0.costo() - TOL:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: no supera a la constructiva")
                gen_col, t_col = colapso(r.traza)
                fin = r.traza[-1]
                fila = {
                    "instancia": inst.nombre, "n": inst.n, "m": inst.m, "variante": variante,
                    "semilla": semilla, "tiempo_limite": args.tiempo,
                    "costo_hexaly": None if ref is None else round(ref, 2),
                    "costo_constructiva": round(sol0.costo(), 2),
                    "brecha_constructiva": None if ref is None else round(brecha(sol0.costo(), ref), 3),
                    "costo_vnd": round(vnd[semilla], 2),
                    "brecha_vnd": None if ref is None else round(brecha(vnd[semilla], ref), 3),
                    "costo": round(r.costo, 2),
                    "brecha": None if ref is None else round(brecha(r.costo, ref), 3),
                    "costo_inicial": round(r.costo_inicial, 2),
                    "generaciones": r.generaciones, "evaluaciones": r.evaluaciones,
                    "tiempo": round(r.tiempo, 2), "tiempo_mejor": round(r.tiempo_mejor, 2),
                    "generacion_mejor": r.generacion_mejor,
                    "depositos": len(r.solucion.depositos_abiertos()),
                    "depositos_hexaly": len(hexaly.depositos_abiertos()) if hexaly else None,
                    "rutas": r.solucion.num_rutas(),
                    "vnd_llamadas": r.vnd_llamadas, "vnd_tiempo": round(r.vnd_tiempo, 2),
                    "frac_ganador_B": round(r.frac_ganador_B, 4),
                    "generacion_colapso_depositos": gen_col, "tiempo_colapso_depositos": t_col,
                    "div_depositos_final": fin["div_depositos"], "div_rutas_final": fin["div_rutas"],
                    "propio": propio.factible, "oficial": ok_oficial,
                }
                filas.append(fila)
                trazas[(variante, semilla)] = r.traza
                escribir_csv(args.salida / "trazas" / f"{inst.nombre}_{variante}_{semilla}.csv", r.traza)
                txt_brecha = f" ({fila['brecha']:+.2f} %)" if ref else ""
                txt_dep = f"{fila['depositos']}" + (f"/{fila['depositos_hexaly']}" if hexaly else "")
                txt_col = f"gen {gen_col}" if gen_col is not None else "no"
                print(f"   AG {variante:8s} semilla {semilla:5d}: {r.costo:10.2f}{txt_brecha} | "
                      f"{r.generaciones} gen., mejor a los {r.tiempo_mejor:.1f} s | dep. {txt_dep} | "
                      f"VND {r.vnd_llamadas} | colapso dep. {txt_col} | propio {propio.factible}, "
                      f"oficial {ok_oficial}")
                if primera_corrida is None or (variante == "memetico" and
                                               primera_corrida[2].k_memetico == 0):
                    primera_corrida = (inst, semilla, par, vec, sol0, r)
        figura(inst.nombre, trazas, ref, args.salida)

    # Reproducción (AG03): la primera corrida, por generaciones y sin límite de tiempo.
    if primera_corrida is not None and not args.sin_reproduccion:
        inst, semilla, par, vec, sol0, r = primera_corrida
        par2 = ParametrosAG(**{**vars(par), "tiempo_max": float("inf"),
                               "max_generaciones": r.generaciones,
                               "max_llamadas_vnd": r.vnd_llamadas})
        t0 = time.perf_counter()
        r2 = algoritmo_genetico(inst, semilla, par2, vec, sol0)
        iguales = r2.costo == r.costo and [{k: v for k, v in f.items() if k != "tiempo"} for f in r.traza] \
            == [{k: v for k, v in f.items() if k != "tiempo"} for f in r2.traza]
        print(f"\nReproducción de la primera corrida con {r.generaciones} generaciones y "
              f"{r.vnd_llamadas} llamadas al VND: "
              f"{'OK, idéntica' if iguales else 'DISTINTA'} ({time.perf_counter() - t0:.1f} s)")
        if not iguales:
            fallos.append("la primera corrida no se reproduce por generaciones (AG03)")

    escribir_csv(args.salida / "genetico.csv", filas)
    if all(f["brecha"] is not None for f in filas):
        (args.salida / "tabla_genetico.tex").write_text(
            tabla_latex(filas, variantes, len(semillas), args.tiempo, args.nombres == DESARROLLO),
            encoding="utf-8", newline="\n")
    print(f"\nResultados en {args.salida / 'genetico.csv'}; trazas, figuras y tabla en {args.salida}")
    print("\n" + "=" * 70)
    print("Comprobaciones: " + ("OK" if not fallos else f"{len(fallos)} FALLOS"))
    for f in fallos[:10]:
        print(f"   - {f}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
