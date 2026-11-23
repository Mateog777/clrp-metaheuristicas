# =============================================================================
#  etapa4_aco.py — Experimentos de desarrollo de la colonia MMAS (etapa 4)
#
#  Para cada instancia pedida (por defecto las dos de desarrollo del plan,
#  mock_small_consolidation y mock_small_loose):
#    1. Constructiva (P01-P03) y, con cada semilla, el VND desde ella (línea
#       base de la etapa 2), para comparar.
#    2. Variantes con cada semilla y el mismo límite de tiempo (AG03):
#         puro         MMAS sin búsqueda local;
#         memetico     MMAS con VND a la mejor de la iteración cada 10
#                      iteraciones (ACO05, como AG02 y AG18);
#         puro_rd,     las mismas con una evaporación propia de la feromona de
#         memetico_rd  depósitos (--rho-depositos): prueba independiente del
#                      riesgo R3 (opción b), no forma parte del diseño.
#    3. Comprobaciones (checklist oficial de la etapa 4):
#         - el 100 % de las hormigas produce soluciones factibles (ninguna
#           descartada) y la reportada pasa el verificador propio y el oficial;
#         - supera a la constructiva;
#         - se guarda la entropía de la feromona de depósitos por iteración;
#         - se registran las iteraciones por segundo.
#    4. Reproducción (AG03): la primera corrida memética (o la primera, si no
#       hay memética) se repite con max_iteraciones y max_llamadas_vnd iguales a
#       los que completó y sin límite de tiempo; debe dar el mismo costo y la
#       misma traza.
#  Salidas en --salida:
#    aco.csv                                  una fila por instancia, variante y semilla
#    trazas/<inst>_<variante>_<semilla>.csv   traza por iteración
#    tabla_aco.md                             tabla para el informe (generada del CSV)
#    convergencia_<inst>.png / .pdf           convergencia y entropía de depósitos
#    *_aco_<variante>_<semilla>.sol.txt       soluciones en el formato del reto
#
#  Uso (desde la raíz del proyecto):
#    python src/etapa4_aco.py --instancias data/instances --hexaly data/hexaly \
#           --salida results/etapa4
#  Opciones útiles: --nombres todas, --semillas 2026,1,2, --tiempo 60,
#  --tiempo-medianas 180, --variantes puro,memetico,puro_rd,memetico_rd.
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

from clrp_aco import ParametrosACO, colonia_hormigas
from clrp_base import escribir_solucion, leer_instancia, leer_solucion, verificar_oficial, verificar_solucion
from clrp_constructiva import constructiva
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from clrp_vnd import busqueda_local
from pruebas_constructiva import crear_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

TOL = 1e-6
DESARROLLO = "mock_small_consolidation,mock_small_loose"     # paso 4 del plan
K_BUSQUEDA = 10            # VND cada 10 iteraciones en la versión memética (ACO05)
UMBRAL_ENTROPIA = 0.2      # entropía de depósitos por debajo de esto = colonia decidida (solo se reporta)
NOMBRE = {"puro": "puro", "memetico": "memético", "puro_rd": "puro (rho dep.)",
          "memetico_rd": "memético (rho dep.)"}


def parametros(variante: str, args, tiempo: float) -> ParametrosACO:
    return ParametrosACO(
        hormigas=args.hormigas, alpha=args.alpha, beta=args.beta, rho=args.rho,
        rho_depositos=args.rho_depositos if variante.endswith("_rd") else None,
        busqueda_local="cada_k" if variante.startswith("memetico") else "no",
        k_busqueda=K_BUSQUEDA, tiempo_max=tiempo)


def calentar() -> None:
    """Compila los núcleos con una instancia diminuta, para que los tiempos no
    incluyan la compilación."""
    inst = crear_instancia("calentamiento", [[0, 0], [50, 0]],
                           [[1, 1], [2, 2], [48, 1], [49, 2], [25, 5], [30, 3]], [1, 2, 1, 2, 1, 2], 3,
                           g=1.0, f=[5.0, 5.0], W=[100, 100], V=[5, 5])
    for bl in ("no", "cada_k"):
        colonia_hormigas(inst, 0, ParametrosACO(hormigas=3, max_iteraciones=4, busqueda_local=bl,
                                                k_busqueda=2, k_vecinos=4, tiempo_max=float("inf")))


def brecha(costo: float, ref: float | None) -> float | None:
    return None if not ref else 100.0 * (costo - ref) / ref


def escribir_csv(archivo: Path, filas: list[dict]) -> None:
    campos = list(dict.fromkeys(k for f in filas for k in f))
    with open(archivo, "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=campos, lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas)


def decision(traza: list[dict]) -> tuple[int | None, float | None]:
    """Primera iteración (y su tiempo) con entropía de depósitos bajo el umbral."""
    for f in traza[1:]:
        if f["entropia_depositos"] < UMBRAL_ENTROPIA:
            return f["iteracion"], f["tiempo"]
    return None, None


def coma(x, dec: int = 2) -> str:
    return "--" if x is None else f"{x:.{dec}f}".replace(".", ",")


def tabla_md(filas: list[dict], variantes: list[str], n_semillas: int, desarrollo: bool) -> str:
    """Brechas frente a Hexaly: constructiva, VND (media) y cada variante (media y
    mejor de las semillas), con los depósitos de la mejor frente a los de Hexaly."""
    cab = "| Instancia | Constructiva | VND (media) | " + " | ".join(
        f"ACO {NOMBRE[v]} media | mejor | Dep." for v in variantes) + " |"
    sep = "|---|" + "---|" * (2 + 3 * len(variantes))
    lineas = [f"Tabla generada por etapa4_aco.py ({'instancias de desarrollo' if desarrollo else 'exploración, parámetros por defecto'}; "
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
        lineas.append("| " + " | ".join(celdas) + " |")
    return "\n".join(lineas) + "\n"


def figura(nombre: str, trazas: dict, ref: float | None, salida: Path) -> None:
    """Convergencia (mejor solución) frente al tiempo y entropía de la feromona
    de depósitos frente a la iteración."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colores = {"puro": "tab:blue", "memetico": "tab:red", "puro_rd": "tab:cyan", "memetico_rd": "tab:orange"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for (variante, semilla), traza in trazas.items():
        filas = traza[1:]
        primera = semilla == min(s for v, s in trazas if v == variante)
        etiqueta = f"ACO {NOMBRE[variante]}" if primera else None
        y = [brecha(f["mejor_costo"], ref) if ref else f["mejor_costo"] for f in filas]
        ax1.step([f["tiempo"] for f in filas], y, where="post", color=colores[variante], alpha=0.8,
                 lw=1.2, label=etiqueta)
        ax2.plot([f["iteracion"] for f in traza], [f["entropia_depositos"] for f in traza],
                 color=colores[variante], lw=1.0, alpha=0.8, label=etiqueta)
    ax1.set_xlabel("tiempo (s)")
    ax1.set_ylabel("brecha frente a Hexaly (%)" if ref else "costo")
    ax1.set_title("Convergencia (mejor solución)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)
    ax2.set_xscale("symlog", linthresh=10)
    ax2.set_xlabel("iteración (escala logarítmica)")
    ax2.set_ylabel("entropía (bits)")
    ax2.set_title("Entropía de la feromona de depósitos")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)
    fig.suptitle(nombre.removeprefix("mock_"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(salida / f"convergencia_{nombre}.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Experimentos de desarrollo de la colonia MMAS (etapa 4)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa4"))
    ap.add_argument("--nombres", default=DESARROLLO, help="instancias separadas por coma, o 'todas'")
    ap.add_argument("--semillas", default="2026,1,2")
    ap.add_argument("--tiempo", type=float, default=60.0, help="segundos por corrida")
    ap.add_argument("--tiempo-medianas", type=float, default=None,
                    help="segundos por corrida con 600 clientes o más (por defecto, --tiempo)")
    ap.add_argument("--variantes", default="puro,memetico")
    ap.add_argument("--hormigas", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--rho", type=float, default=0.05)
    ap.add_argument("--rho-depositos", type=float, default=0.01, help="evaporación de depósitos de las variantes _rd")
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
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semillas {semillas} | {args.tiempo:g} s por corrida "
          f"(medianas: {args.tiempo_medianas or args.tiempo:g} s) | hormigas {args.hormigas}, "
          f"alpha {args.alpha:g}, beta {args.beta:g}, rho {args.rho:g} | VND cada {K_BUSQUEDA} iteraciones")
    print("Compilando núcleos...")
    calentar()

    fallos: list[str] = []
    filas: list[dict] = []
    primera = None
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
        trazas = {}
        for variante in variantes:
            for semilla in semillas:
                par = parametros(variante, args, tiempo)
                r = colonia_hormigas(inst, semilla, par, vec, sol0)
                archivo = args.salida / f"{inst.nombre}_aco_{variante}_{semilla}.sol.txt"
                escribir_solucion(r.solucion, archivo, etiqueta=f"UNAL ACO {variante} semilla {semilla}")
                propio = verificar_solucion(r.solucion)
                oficial = verificar_oficial(ruta, archivo)
                ok_oficial = None if oficial is None else bool(oficial.feasible)
                if not propio.factible or ok_oficial is False:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: solución no factible")
                if r.hormigas_fallidas:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: {r.hormigas_fallidas} hormigas descartadas")
                if r.costo >= sol0.costo() - TOL:
                    fallos.append(f"{inst.nombre} {variante} {semilla}: no supera a la constructiva")
                it_dec, t_dec = decision(r.traza)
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
                    "iteraciones": r.iteraciones, "hormigas_construidas": r.hormigas_construidas,
                    "hormigas_fallidas": r.hormigas_fallidas,
                    "hormigas_con_respaldo": r.hormigas_con_respaldo,
                    **{f"respaldo_{k}": v for k, v in r.respaldos.items()},
                    "tiempo": round(r.tiempo, 2), "tiempo_mejor": round(r.tiempo_mejor, 2),
                    "iteracion_mejor": r.iteracion_mejor,
                    "ms_por_iteracion": round(1000 * (r.tiempo - r.vnd_tiempo) / max(r.iteraciones, 1), 3),
                    "depositos": len(r.solucion.depositos_abiertos()),
                    "depositos_hexaly": len(hexaly.depositos_abiertos()) if hexaly else None,
                    "rutas": r.solucion.num_rutas(),
                    "vnd_llamadas": r.vnd_llamadas, "vnd_tiempo": round(r.vnd_tiempo, 2),
                    "iteracion_entropia_02": it_dec, "tiempo_entropia_02": t_dec,
                    "entropia_final": r.traza[-1]["entropia_depositos"],
                    "rho_depositos": par.rho_depositos,
                    "propio": propio.factible, "oficial": ok_oficial,
                }
                filas.append(fila)
                trazas[(variante, semilla)] = r.traza
                escribir_csv(args.salida / "trazas" / f"{inst.nombre}_{variante}_{semilla}.csv", r.traza)
                txt_b = f" ({fila['brecha']:+.2f} %)" if ref else ""
                txt_d = f"{fila['depositos']}" + (f"/{fila['depositos_hexaly']}" if hexaly else "")
                print(f"   ACO {variante:11s} semilla {semilla:5d}: {r.costo:10.2f}{txt_b} | "
                      f"{r.iteraciones} it. ({fila['ms_por_iteracion']:.1f} ms/it. sin VND), mejor a los "
                      f"{r.tiempo_mejor:.1f} s | dep. {txt_d} | VND {r.vnd_llamadas} | entropía < "
                      f"{UMBRAL_ENTROPIA} en it. {it_dec} | descartadas {r.hormigas_fallidas} | "
                      f"propio {propio.factible}, oficial {ok_oficial}")
                if primera is None or (variante.startswith("memetico") and
                                       primera[2].busqueda_local == "no"):
                    primera = (inst, semilla, par, vec, sol0, r)
        figura(inst.nombre, trazas, ref, args.salida)

    # Reproducción (AG03).
    if primera is not None and not args.sin_reproduccion:
        inst, semilla, par, vec, sol0, r = primera
        par2 = ParametrosACO(**{**vars(par), "tiempo_max": float("inf"),
                                "max_iteraciones": r.iteraciones, "max_llamadas_vnd": r.vnd_llamadas})
        t0 = time.perf_counter()
        r2 = colonia_hormigas(inst, semilla, par2, vec, sol0)
        quitar = ("tiempo",)
        iguales = r2.costo == r.costo and [{k: v for k, v in f.items() if k not in quitar} for f in r.traza] \
            == [{k: v for k, v in f.items() if k not in quitar} for f in r2.traza]
        print(f"\nReproducción de la primera corrida con {r.iteraciones} iteraciones y "
              f"{r.vnd_llamadas} llamadas al VND: {'OK, idéntica' if iguales else 'DISTINTA'} "
              f"({time.perf_counter() - t0:.1f} s)")
        if not iguales:
            fallos.append("la primera corrida no se reproduce por iteraciones (AG03)")

    escribir_csv(args.salida / "aco.csv", filas)
    if all(f["brecha"] is not None for f in filas):
        (args.salida / "tabla_aco.md").write_text(
            tabla_md(filas, variantes, len(semillas), args.nombres == DESARROLLO), encoding="utf-8")
    print(f"\nResultados en {args.salida / 'aco.csv'}; trazas, figuras y tabla en {args.salida}")
    print("\n" + "=" * 70)
    print("Comprobaciones: " + ("OK" if not fallos else f"{len(fallos)} FALLOS"))
    for f in fallos[:10]:
        print(f"   - {f}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
