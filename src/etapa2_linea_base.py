# =============================================================================
#  etapa2_linea_base.py — Línea base de la etapa 2 (P07, pasos 3 y 4 del plan)
#
#  Para cada instancia, en orden de tamaño:
#    1. Constructiva con el corte simple (P04a) y con el corte óptimo (P04b).
#    2. VND con operaciones de depósito desde cada constructiva, con cada
#       semilla pedida (P30).
#    3. Comprobaciones de cada VND (puntos 2 y 4 de la checklist oficial):
#         - mejora estrictamente la constructiva;
#         - la solución es factible para el verificador propio y el oficial;
#         - el costo seguido con los deltas coincide con el recálculo;
#         - es un óptimo local de los cuatro vecindarios y las operaciones de
#           depósito;
#         - en las instancias pequeñas (n <= 400) termina en menos de 60 s.
#    4. Ablación de P06: VND sin operaciones de depósito desde la constructiva
#       óptima (primera semilla), para medir cuánto aportan.
#  Salidas en --salida:
#    linea_base.csv          una fila por instancia, inicio y semilla
#    ablacion_deposito.csv   brecha y depósitos del VND con y sin P06
#    tabla_linea_base.tex    tabla para el informe LNCS (VND desde la
#                            constructiva óptima; con varias semillas, la
#                            brecha media y la mejor)
#    *_vnd_*.sol.txt         soluciones del VND, en el formato del reto
#
#  Uso (desde la raíz del proyecto):
#    python src/etapa2_linea_base.py --instancias data/instances --hexaly data/hexaly --salida results/etapa2
#  Recomendado: 10 semillas, porque el VND varía bastante con el orden de los
#  clientes (en las pruebas, hasta 6 puntos de brecha en una misma instancia):
#    python src/etapa2_linea_base.py ... --semillas 2026,1,2,3,4,5,6,7,8,9
#  Código de salida 1 si alguna comprobación falla.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from clrp_base import (costo_desde_cero, escribir_solucion, leer_instancia, leer_solucion,
                       verificar_oficial, verificar_solucion)
from clrp_constructiva import constructiva
from clrp_estado import NUMBA_DISPONIBLE, listas_vecinos
from clrp_movimientos import EPS_MEJORA, NOMBRES_DEP
from clrp_vnd import K_VECINOS, VECINDARIOS, busqueda_local, es_optimo_local
from pruebas_constructiva import crear_instancia
from pruebas_etapa1 import buscar_solucion_hexaly

TOL = 1e-6
N_PEQUENA = 400          # instancias "pequeñas" del plan: hasta 360 clientes
LIMITE_PEQUENA = 60.0    # segundos (checklist: menos de un minuto en las pequeñas)


def ids_estado(est) -> list[tuple[int, list[int]]]:
    return [(int(est.dep_ruta[k]) + 1, (est.rutas[k, 1:est.largo[k] + 1] + 1).tolist())
            for k in est.rutas_activas()]


def calentar() -> None:
    """Compila los núcleos de Numba con una instancia diminuta, para que el
    tiempo de la primera instancia no incluya la compilación."""
    inst = crear_instancia("calentamiento", [[0, 0], [50, 0]],
                           [[1, 1], [2, 2], [48, 1], [49, 2], [25, 5]], [1, 2, 1, 2, 1], 3,
                           g=1.0, f=[5.0, 5.0], W=[100, 100], V=[5, 5])
    sol, _ = constructiva(inst)
    busqueda_local(inst, sol, 0, listas_vecinos(inst, 4))


def num(x: float, dec: int = 1) -> str:
    """Número con coma decimal y espacio fino de miles, para LaTeX en español."""
    texto = f"{abs(x):,.{dec}f}".replace(",", "\\,").replace(".", "{,}")
    return f"$-${texto}" if x < 0 else texto


def tabla_latex(filas: list[dict], n_semillas: int) -> str:
    """Tabla de la línea base: brechas (%) frente a Hexaly, depósitos y tiempo.

    Con una semilla, la columna VND es esa corrida. Con varias, se muestran
    la brecha media y la mejor del VND; depósitos y tiempo son de la primera
    semilla y del promedio, respectivamente.
    """
    varias = n_semillas > 1
    cuerpo = []
    for f in filas:
        nombre = f["instancia"].removeprefix("mock_").replace("_", "\\_")
        vnd = f"{num(f['brecha_vnd_media'])} & {num(f['brecha_vnd_mejor'])}" if varias \
            else num(f["brecha_vnd_media"])
        cuerpo.append(f"\\texttt{{{nombre}}} & {f['n']} & {num(f['costo_hexaly'], 2)} & "
                      f"{num(f['brecha_simple'])} & {num(f['brecha_optimo'])} & {vnd} & "
                      f"{f['depositos_vnd']}/{f['depositos_hexaly']} & {num(f['segundos_vnd'], 2)} \\\\")
    media = lambda k: num(float(np.mean([f[k] for f in filas])), 2 if k == "segundos_vnd" else 1)  # noqa: E731
    vnd_media = f"{media('brecha_vnd_media')} & {media('brecha_vnd_mejor')}" if varias \
        else media("brecha_vnd_media")
    columnas = "lrrrrrrcr" if varias else "lrrrrrcr"
    encabezado_vnd = "\\multicolumn{2}{c}{VND}" if varias else ""
    sub_vnd = "media & mejor" if varias else "VND"
    nota = (f"VND: media y mejor de {n_semillas} semillas; depósitos de la primera semilla y "
            "tiempo medio." if varias else "VND con una semilla.")
    return "\n".join([
        "% Generado por etapa2_linea_base.py. No editar a mano.",
        "\\begin{table}",
        "\\caption{Línea base. Brecha (\\%) frente a Hexaly de la constructiva con cada corte y "
        "del VND con operaciones de depósito desde la constructiva con corte óptimo; depósitos "
        f"abiertos (propios/Hexaly) y tiempo del VND en segundos. {nota}}}",
        "\\label{tab:linea-base}",
        "\\centering\\small",
        f"\\begin{{tabular}}{{{columnas}}}",
        "\\hline",
        f" & & & \\multicolumn{{2}}{{c}}{{Constructiva}} & {encabezado_vnd} & & \\\\",
        f"Instancia & $n$ & Hexaly & simple & óptimo & {sub_vnd} & Dep. & $t$ \\\\",
        "\\hline",
        *cuerpo,
        "\\hline",
        f"Promedio & & & {media('brecha_simple')} & {media('brecha_optimo')} & {vnd_media} & & "
        f"{media('segundos_vnd')} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\end{table}",
        "",
    ])


def main() -> None:
    ap = argparse.ArgumentParser(description="Línea base de la etapa 2: constructiva + VND")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa2"))
    ap.add_argument("--semillas", default="2026", help="semillas del VND separadas por coma")
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)
    semillas = [int(s) for s in args.semillas.split(",") if s.strip()]
    archivos = sorted(args.instancias.glob("*.txt")) if args.instancias.is_dir() else []
    if not archivos:
        print(f"No hay instancias en {args.instancias}")
        sys.exit(1)
    print(f"Numba disponible: {NUMBA_DISPONIBLE} | semillas {semillas} | compilando...")
    calentar()

    leidas = sorted(((leer_instancia(r), r) for r in archivos), key=lambda x: (x[0].n, x[0].nombre))
    instancias = [inst for inst, _ in leidas]
    rutas_inst = {inst.nombre: r for inst, r in leidas}
    filas_csv, filas_tabla, filas_ablacion, fallos = [], [], [], []
    print(f"\n{'instancia':30s} {'inicio':6s} {'semilla':>7s} {'constructiva':>12s} {'VND':>9s} "
          f"{'brecha C':>8s} {'brecha VND':>10s} {'dep':>6s} {'seg':>6s}  verificación")
    for inst in instancias:
        ruta_inst = rutas_inst[inst.nombre]
        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        hexaly = leer_solucion(ruta_hex).a_solucion(inst) if ruta_hex else None
        costo_hex = hexaly.costo() if hexaly else float("nan")
        dep_hex = len(hexaly.depositos_abiertos()) if hexaly else None
        brecha = lambda c: 100 * (c - costo_hex) / costo_hex   # noqa: E731
        vecinos = listas_vecinos(inst, K_VECINOS)
        resumen_tabla = {"instancia": inst.nombre, "n": inst.n, "costo_hexaly": costo_hex,
                         "depositos_hexaly": dep_hex}
        for inicio in ("simple", "optimo"):
            sol_c, _ = constructiva(inst, inicio)
            costo_c = sol_c.costo()
            if not verificar_solucion(sol_c).factible:
                fallos.append(f"{inst.nombre}: constructiva {inicio} infactible")
            resumen_tabla[f"brecha_{inicio}"] = brecha(costo_c)
            for semilla in semillas:
                est, res = busqueda_local(inst, sol_c, semilla, vecinos)
                sol = est.a_solucion()
                archivo = args.salida / f"{inst.nombre}_vnd_{inicio}_s{semilla}.sol.txt"
                costo = escribir_solucion(sol, archivo, etiqueta=f"UNAL VND desde {inicio}")
                propio = verificar_solucion(sol)
                oficial = verificar_oficial(ruta_inst, archivo)
                recalculado = costo_desde_cero(inst, ids_estado(est))
                pendientes = es_optimo_local(est, vecinos)
                problemas = []
                if not propio.factible:
                    problemas.append(f"verificador propio: {propio.errores[:2]}")
                if oficial is not None and not oficial.feasible:
                    problemas.append(f"verificador oficial: {oficial.errors[:2]}")
                if abs(res.costo_final - recalculado) > TOL:
                    problemas.append(f"costo seguido {res.costo_final:.4f} vs recalculado {recalculado:.4f}")
                if not costo < costo_c - EPS_MEJORA:
                    problemas.append("el VND no mejoró la constructiva")
                if pendientes:
                    problemas.append(f"no es óptimo local ({pendientes})")
                if inst.n <= N_PEQUENA and res.tiempo > LIMITE_PEQUENA:
                    problemas.append(f"tardó {res.tiempo:.1f} s en una instancia pequeña")
                fallos += [f"{inst.nombre} ({inicio}, semilla {semilla}): {p}" for p in problemas]
                depositos = len(sol.depositos_abiertos())
                print(f"{inst.nombre:30s} {inicio:6s} {semilla:7d} {costo_c:12.2f} {costo:9.2f} "
                      f"{brecha(costo_c):7.1f}% {brecha(costo):9.1f}% {depositos:>3d}/{dep_hex} "
                      f"{res.tiempo:6.2f}  propio {propio.factible}, oficial "
                      f"{None if oficial is None else oficial.feasible}{'' if not problemas else '  FALLA'}")
                fila = {"instancia": inst.nombre, "n": inst.n, "m": inst.m, "inicio": inicio,
                        "semilla": semilla, "costo_hexaly": round(costo_hex, 2),
                        "depositos_hexaly": dep_hex, "costo_constructiva": round(costo_c, 2),
                        "brecha_constructiva": round(brecha(costo_c), 3), "costo_vnd": round(costo, 2),
                        "brecha_vnd": round(brecha(costo), 3), "depositos_vnd": depositos,
                        "rutas_vnd": sol.num_rutas(), "segundos_vnd": round(res.tiempo, 3)}
                fila.update({f"mejoras_{v}": res.mejoras[v] for v in VECINDARIOS})
                fila.update({f"op_{d}": res.operaciones_deposito[d] for d in NOMBRES_DEP})
                fila.update(factible_propio=propio.factible,
                            factible_oficial=None if oficial is None else oficial.feasible,
                            optimo_local=not pendientes)
                filas_csv.append(fila)
                if inicio == "optimo":
                    resumen_tabla.setdefault("brechas_vnd", []).append(brecha(costo))
                    resumen_tabla.setdefault("tiempos_vnd", []).append(res.tiempo)
                    resumen_tabla.setdefault("depositos_vnd", depositos)    # primera semilla
        resumen_tabla.update(brecha_vnd_media=float(np.mean(resumen_tabla["brechas_vnd"])),
                             brecha_vnd_mejor=float(min(resumen_tabla["brechas_vnd"])),
                             segundos_vnd=float(np.mean(resumen_tabla["tiempos_vnd"])))
        filas_tabla.append(resumen_tabla)

        # 4. Ablación de P06: mismo VND, misma semilla, sin operaciones de depósito.
        sol_o, _ = constructiva(inst, "optimo")
        est_sin, res_sin = busqueda_local(inst, sol_o, semillas[0], vecinos, operaciones_deposito=False)
        fila_con = next(f for f in filas_csv if f["instancia"] == inst.nombre
                        and f["inicio"] == "optimo" and f["semilla"] == semillas[0])
        filas_ablacion.append({
            "instancia": inst.nombre, "semilla": semillas[0],
            "brecha_vnd_sin_deposito": round(brecha(res_sin.costo_final), 3),
            "brecha_vnd_con_deposito": fila_con["brecha_vnd"],
            "depositos_sin": len(est_sin.depositos_abiertos()),
            "depositos_con": fila_con["depositos_vnd"], "depositos_hexaly": dep_hex,
            "operaciones_deposito": fila_con["op_cerrar"] + fila_con["op_abrir"]
            + fila_con["op_intercambiar"]})

    with open(args.salida / "linea_base.csv", "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(filas_csv[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas_csv)
    if all(f["costo_hexaly"] == f["costo_hexaly"] for f in filas_tabla):     # todas con Hexaly
        (args.salida / "tabla_linea_base.tex").write_text(tabla_latex(filas_tabla, len(semillas)),
                                                         encoding="utf-8")
    with open(args.salida / "ablacion_deposito.csv", "w", newline="", encoding="utf-8") as fh:
        escritor = csv.DictWriter(fh, fieldnames=list(filas_ablacion[0]), lineterminator="\n")
        escritor.writeheader()
        escritor.writerows(filas_ablacion)
    print(f"\nAblación de P06 (VND desde la constructiva óptima, semilla {semillas[0]}):")
    for f in filas_ablacion:
        print(f"   {f['instancia']:30s} sin P06 {f['brecha_vnd_sin_deposito']:6.1f} % "
              f"({f['depositos_sin']} dep.) | con P06 {f['brecha_vnd_con_deposito']:6.1f} % "
              f"({f['depositos_con']} dep., {f['operaciones_deposito']} operaciones) | Hexaly {f['depositos_hexaly']} dep.")
    if len(semillas) > 1:
        print("\nVariación entre semillas (VND desde la constructiva óptima):")
        for inst in instancias:
            b = [f["brecha_vnd"] for f in filas_csv if f["instancia"] == inst.nombre and f["inicio"] == "optimo"]
            print(f"   {inst.nombre:30s} media {np.mean(b):6.2f} %  mín {min(b):6.2f} %  máx {max(b):6.2f} %")
    print(f"\nEscritos linea_base.csv, ablacion_deposito.csv y tabla_linea_base.tex en {args.salida}")
    print("=" * 70)
    print("OK" if not fallos else f"{len(fallos)} FALLOS")
    for f in fallos[:10]:
        print(f"   - {f}")
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
