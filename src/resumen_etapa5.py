# =============================================================================
#  resumen_etapa5.py — Resumen compacto del lote de la etapa 5 (búsqueda tabú)
#
#  Lee las salidas de etapa5_lote.bat y escribe results/resumen_etapa5.md con
#  lo necesario para cerrar la etapa, en lugar de traer los CSV completos al
#  chat: códigos de salida, resultado de las pruebas, comparación con la línea
#  base de la etapa 2, reproducción y una tabla por instancia y variante
#  (brechas, depósitos, factibilidad, iteraciones por segundo, % de
#  iteraciones infactibles, rachas, pesos lambda y configuraciones de depósitos
#  visitadas). Reutiliza las funciones de resumen_lotes.py.
#
#  Uso (desde la raíz del proyecto):  python src/resumen_etapa5.py
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import statistics as st
from pathlib import Path

from resumen_lotes import coma, leer_csv, mediana, num, tabla, texto

EXTRAS_TABU = {
    "It./s (media)": lambda g: coma(st.mean([num(f["iter_por_segundo"]) for f in g]), 0),
    "% infact.": lambda g: coma(st.mean([num(f["pct_infactibles"]) for f in g]), 1),
    "Racha media": lambda g: coma(st.mean([num(f["racha_media"]) for f in g]), 1),
    "λQ/λW/λV (med.)": lambda g: "/".join(mediana([f.get(k) for f in g])
                                          for k in ("lambda_Q_mediana", "lambda_W_mediana", "lambda_V_mediana")),
    "Config. dep. (mediana)": lambda g: mediana([f.get("configuraciones_deposito") for f in g]),
    "Divers. (mediana)": lambda g: mediana([f.get("diversificaciones") for f in g]),
    "Mejor a los s (media)": lambda g: coma(st.mean([num(f["tiempo_mejor"]) for f in g]), 1),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumen compacto del lote de la etapa 5")
    ap.add_argument("--resultados", type=Path, default=Path("results"))
    args = ap.parse_args()
    R = args.resultados
    L = R / "etapa5_lote"
    md: list[str] = ["# Resumen del lote de la etapa 5 (búsqueda tabú)", "", "**Códigos de salida del lote**", ""]
    md += texto(L / "resumen.txt")
    md += ["", "**Pruebas (pasos 1 y 2)**", ""]
    md += texto(L / "paso1_pruebas_tabu.txt", ("A1-A2", "comparaciones", "A:", "B:", "C:", "FALLO", " - ",
                                                 "alterna", "idéntica", "OK, idénticas"))
    md += texto(L / "paso2_pruebas_base.txt", ("A:", "B:", "C:", "recorrido", "FALLO", "Comprobaciones"))
    md += ["", "**Línea base, reproducción y comprobaciones (pasos 3 a 5)**", ""]
    for paso in ("paso3_desarrollo.txt", "paso4_exploracion_pequenas.txt", "paso5_exploracion_medianas.txt"):
        md += [f"{paso}:"] + texto(L / paso, ("Línea base", "Reproducción", "Comprobaciones", " - "))
    for nombre, carpeta in (("desarrollo", "etapa5"), ("exploración, pequeñas", "etapa5_exploracion_pequenas"),
                            ("exploración, medianas", "etapa5_exploracion_medianas")):
        filas = leer_csv(R / carpeta / "tabu.csv")
        md += ["", f"**Búsqueda tabú, {nombre}** ({carpeta}/tabu.csv)", ""]
        md += [f"(no se encontró {carpeta}/tabu.csv)"] if filas is None else tabla(filas, EXTRAS_TABU)
    salida = R / "resumen_etapa5.md"
    salida.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Escrito {salida}")


if __name__ == "__main__":
    main()
