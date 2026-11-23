# =============================================================================
#  resumen_lotes.py — Resumen compacto de los lotes de las etapas 3 y 4
#
#  Lee las salidas de etapa3_lote.bat y etapa4_lote.bat y escribe un solo
#  Markdown corto (results/resumen_lotes.md) con lo que hace falta para cerrar
#  las dos etapas, en lugar de traer los CSV completos al chat:
#    Etapa 3: códigos de salida del lote, columna vnd_no_cercano del
#             decodificador y resumen de la exploración del genético.
#    Etapa 4: códigos de salida del lote, resultado de las pruebas, prueba de
#             reproducción, y resumen del desarrollo, de la prueba de R3 (b) y
#             de la exploración del ACO.
#  Cada tabla agrupa por instancia y variante: corridas, brecha media, mínima y
#  máxima frente a Hexaly, VND y constructiva, depósitos de la mejor frente a
#  los de Hexaly, factibilidad con ambos verificadores y columnas propias de
#  cada metaheurística. Los archivos que no existan se omiten con un aviso.
#
#  Uso (desde la raíz del proyecto):  python src/resumen_lotes.py
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import statistics as st
from pathlib import Path


def leer_csv(ruta: Path) -> list[dict] | None:
    if not ruta.exists():
        return None
    with open(ruta, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def num(x: str | None) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def coma(x: float | None, dec: int = 2) -> str:
    return "--" if x is None else f"{x:.{dec}f}".replace(".", ",")


def mediana(valores: list) -> str:
    v = [num(x) for x in valores if num(x) is not None]
    return "--" if not v else coma(st.median(v), 0)


def tabla(filas: list[dict], extras: dict[str, callable]) -> list[str]:
    """Tabla Markdown por instancia y variante. 'extras' = {encabezado: función(grupo) -> texto}."""
    cab = ["Instancia", "Variante", "Corr.", "Brecha media", "mín", "máx", "VND", "Constr.",
           "Dep. mejor/Hex.", "Factibles"] + list(extras)
    lineas = ["| " + " | ".join(cab) + " |", "|" + "---|" * len(cab)]
    grupos: dict[tuple, list[dict]] = {}
    for f in filas:
        grupos.setdefault((f["instancia"], f["variante"]), []).append(f)
    for (inst, var), g in grupos.items():
        br = [num(f.get("brecha")) for f in g]
        usa_brecha = all(b is not None for b in br)
        val = br if usa_brecha else [num(f["costo"]) for f in g]
        mejor = min(g, key=lambda f: num(f["costo"]))
        vnd = [num(f.get("brecha_vnd")) for f in g if num(f.get("brecha_vnd")) is not None]
        factibles = sum(f.get("propio") == "True" and f.get("oficial") in ("True", "") for f in g)
        celdas = [inst.removeprefix("mock_"), var, str(len(g)), coma(st.mean(val)), coma(min(val)),
                  coma(max(val)), coma(st.mean(vnd)) if vnd else "--",
                  coma(num(g[0].get("brecha_constructiva"))),
                  f"{mejor.get('depositos', '?')}/{mejor.get('depositos_hexaly') or '?'}",
                  f"{factibles}/{len(g)}"]
        celdas += [fn(g) for fn in extras.values()]
        lineas.append("| " + " | ".join(celdas) + " |")
    if filas and not all(num(f.get("brecha")) is not None for f in filas):
        lineas.append("")
        lineas.append("(Sin solución de Hexaly en alguna instancia: las columnas de brecha muestran el costo.)")
    return lineas


def texto(ruta: Path, solo: tuple[str, ...] | None = None) -> list[str]:
    """Líneas de un archivo de texto (todas, o solo las que contienen alguna de 'solo')."""
    if not ruta.exists():
        return [f"(no se encontró {ruta})"]
    lineas = ruta.read_text(encoding="utf-8", errors="replace").splitlines()
    if solo:
        lineas = [x for x in lineas if any(s in x for s in solo)]
    return ["    " + x for x in lineas]


EXTRAS_AG = {
    "Gen. (mediana)": lambda g: mediana([f.get("generaciones") for f in g]),
    "VND (mediana)": lambda g: mediana([f.get("vnd_llamadas") for f in g]),
    "Colapso dep. (gen. mediana)": lambda g: mediana([f.get("generacion_colapso_depositos") for f in g]),
    "Mejor a los s (media)": lambda g: coma(st.mean([num(f["tiempo_mejor"]) for f in g]), 1),
}
EXTRAS_ACO = {
    "It. (mediana)": lambda g: mediana([f.get("iteraciones") for f in g]),
    "ms/it.": lambda g: coma(st.mean([num(f["ms_por_iteracion"]) for f in g]), 1),
    "VND (mediana)": lambda g: mediana([f.get("vnd_llamadas") for f in g]),
    "Entropía<0,2 (it. mediana)": lambda g: mediana([f.get("iteracion_entropia_02") for f in g]),
    "Descartadas": lambda g: str(sum(int(num(f["hormigas_fallidas"]) or 0) for f in g)),
    "Con respaldo (%)": lambda g: coma(100 * sum(num(f["hormigas_con_respaldo"]) for f in g)
                                       / max(sum(num(f["hormigas_construidas"]) for f in g), 1), 1),
    "Mejor a los s (media)": lambda g: coma(st.mean([num(f["tiempo_mejor"]) for f in g]), 1),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumen compacto de los lotes de las etapas 3 y 4")
    ap.add_argument("--resultados", type=Path, default=Path("results"))
    args = ap.parse_args()
    R = args.resultados
    md: list[str] = ["# Resumen de los lotes de las etapas 3 y 4", ""]

    # ---------------- Etapa 3 ----------------
    md += ["## Etapa 3 (genético)", "", "**Códigos de salida del lote**", ""]
    md += texto(R / "etapa3_lote" / "resumen.txt")
    dec = leer_csv(R / "etapa3" / "decodificador_ag.csv")
    md += ["", "**vnd_no_cercano** (% de clientes del VND fuera de su depósito abierto más cercano)", ""]
    if dec is None:
        md.append("(no se encontró results/etapa3/decodificador_ag.csv)")
    else:
        valores = [(f["instancia"].removeprefix("mock_"), num(f.get("vnd_no_cercano"))) for f in dec]
        md.append(", ".join(f"{i}: {coma(v)}" for i, v in valores))
        v = [x for _, x in valores if x is not None]
        if v:
            md.append(f"Rango: {coma(min(v))} a {coma(max(v))} %")
    for nombre, carpeta in (("pequeñas", "etapa3_exploracion_pequenas"), ("medianas", "etapa3_exploracion_medianas")):
        filas = leer_csv(R / carpeta / "genetico.csv")
        md += ["", f"**Exploración del genético, {nombre}** ({carpeta}/genetico.csv)", ""]
        md += [f"(no se encontró {carpeta}/genetico.csv)"] if filas is None else tabla(filas, EXTRAS_AG)

    # ---------------- Etapa 4 ----------------
    md += ["", "## Etapa 4 (ACO)", "", "**Códigos de salida del lote**", ""]
    md += texto(R / "etapa4_lote" / "resumen.txt")
    md += ["", "**Pruebas sin archivos (paso 1)**", ""]
    md += texto(R / "etapa4_lote" / "paso1_pruebas.txt", ("A:", "B:", "C:", "A4", "B1-B3", "FALLA", " - "))
    md += ["", "**Reproducción y comprobaciones (pasos 2 a 4)**", ""]
    for paso in ("paso2_desarrollo.txt", "paso3_r3b.txt", "paso4_exploracion.txt"):
        md += [f"  {paso}:"] + texto(R / "etapa4_lote" / paso, ("Reproducción", "Comprobaciones", "   - "))
    for titulo, carpeta in (("Desarrollo", "etapa4"), ("Prueba de R3, opción (b)", "etapa4_r3b"),
                            ("Exploración", "etapa4_exploracion")):
        filas = leer_csv(R / carpeta / "aco.csv")
        md += ["", f"**{titulo}** ({carpeta}/aco.csv)", ""]
        md += [f"(no se encontró {carpeta}/aco.csv)"] if filas is None else tabla(filas, EXTRAS_ACO)

    salida = R / "resumen_lotes.md"
    salida.write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\n(Guardado en {salida})")


if __name__ == "__main__":
    main()
