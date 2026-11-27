# =============================================================================
#  resumen_etapa6.py — Resumen compacto del lote de la etapa 6 (VNS)
#
#  Lee las salidas de etapa6_lote.bat y escribe results/resumen_etapa6.md con
#  lo necesario para cerrar la etapa, en lugar de traer los CSV completos al
#  chat: códigos de salida, resultado de las pruebas, huellas de las
#  instancias de diagnóstico (deben coincidir con las del entorno de Claude),
#  reproducción, soluciones comprobadas y una tabla por instancia y variante
#  (brechas o costos, cambio frente al VND, mejoras por vecindario, fallos de
#  N4, configuraciones de depósitos visitadas). Reutiliza resumen_lotes.py.
#
#  Uso (desde la raíz del proyecto):  python src/resumen_etapa6.py
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import hashlib
import statistics as st
from pathlib import Path

from resumen_lotes import coma, leer_csv, mediana, num, tabla, texto

VECS = ("relocate", "swap", "segmentos", "deposito")
# Huellas SHA-256 de las instancias de diagnóstico generadas en el entorno de
# Claude con src/instancias_diagnostico.yaml (finales de línea normalizados a LF).
HUELLAS = {
    "diag_medium_tight.txt": "9ffd29edc5029924e1b15b47f5d54c4abdabcb91a44ecee3ced764c3e451338b",
    "diag_small_asym_depot_binding.txt": "3d13390c7b452fadd6fa9e33b079d2d80a5f01f0f5e8a39530be19ce87ddab9b",
    "diag_small_asym_vehicle_binding.txt": "b3383b11f41feb22196bfa278022790eea738b63d1302b371aaf2c8b5366b748",
    "diag_small_tight.txt": "c96d0605f1c8a20295feab456db1dc107589d4b3db841818c3f9be40219b0d97",
}


def suma(g, clave):
    return sum(num(f.get(clave)) or 0 for f in g)


EXTRAS_VNS = {
    "Cambio vs VND % (media)": lambda g: coma(st.mean([num(f["cambio_vs_vnd"]) for f in g])),
    "It./s (media)": lambda g: coma(st.mean([num(f["iter_por_segundo"]) for f in g]), 0),
    "Mejoras N1/N2/N3/N4": lambda g: "/".join(str(int(suma(g, f"mejoras_{v}"))) for v in VECS),
    "% monto N4": lambda g: coma(100 * suma(g, "monto_deposito") / max(sum(suma(g, f"monto_{v}") for v in VECS), 1e-9), 1),
    "N4 fallida %": lambda g: coma(100 * suma(g, "fallidas_deposito") / max(suma(g, "intentos_deposito"), 1), 1),
    "Config. vis./acep. (mediana)": lambda g: (mediana([f.get("configuraciones_visitadas") for f in g]) + "/"
                                              + mediana([f.get("configuraciones_aceptadas") for f in g])),
    "Mejor a los s (media)": lambda g: coma(st.mean([num(f["tiempo_mejor"]) for f in g]), 1),
}


def huellas(carpeta: Path) -> list[str]:
    lineas = []
    for nombre, esperada in HUELLAS.items():
        ruta = carpeta / nombre
        if not ruta.exists():
            lineas.append(f"    {nombre}: NO ENCONTRADO")
            continue
        h = hashlib.sha256(ruta.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        lineas.append(f"    {nombre}: {'idéntica' if h == esperada else 'DISTINTA (' + h[:12] + '...)'}")
    return lineas


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumen compacto del lote de la etapa 6")
    ap.add_argument("--resultados", type=Path, default=Path("results"))
    ap.add_argument("--diagnostico", type=Path, default=Path("data/diagnostico"))
    args = ap.parse_args()
    R = args.resultados
    L = R / "etapa6_lote"
    md: list[str] = ["# Resumen del lote de la etapa 6 (VNS)", "", "**Códigos de salida del lote**", ""]
    md += texto(L / "resumen.txt")
    md += ["", "**Pruebas (paso 1)**", ""]
    md += texto(L / "paso1_pruebas_vns.txt", ("A1:", "A2:", "A3:", "A4.", "A5:", "idéntica", "OK, idénticas",
                                              "A:", "B:", "C:", "FALLO", "   - "))
    md += ["", "**Instancias de diagnóstico (paso 2): huellas frente al entorno de Claude**", ""]
    md += texto(L / "paso2_generar_diagnostico.txt", ("diag_", "Instancias de diagnóstico", "No se encontró",
                                                     "Error", "error"))
    md += huellas(args.diagnostico)
    md += ["", "**Reproducción, soluciones comprobadas y comprobaciones (pasos 3 a 6)**", ""]
    for paso in ("paso3_desarrollo.txt", "paso4_diagnostico.txt", "paso5_exploracion.txt", "paso6_tabu_diagnostico.txt"):
        md += [f"{paso}:"] + texto(L / paso, ("comprobadas", "Reproducción", "Comprobaciones", "   - "))
    for nombre, carpeta, archivo, extras in (
            ("VNS, desarrollo", "etapa6", "vns.csv", EXTRAS_VNS),
            ("VNS, diagnóstico", "etapa6_diagnostico", "vns.csv", EXTRAS_VNS),
            ("VNS, exploración", "etapa6_exploracion", "vns.csv", EXTRAS_VNS),
            ("Tabú adaptativa, diagnóstico (referencia)", "etapa6_tabu_diagnostico", "tabu.csv", {
                "Cambio vs VND % (media)": lambda g: coma(st.mean(
                    [100 * (num(f["costo"]) - num(f["costo_vnd"])) / num(f["costo_vnd"]) for f in g])),
                "It./s (media)": lambda g: coma(st.mean([num(f["iter_por_segundo"]) for f in g]), 0),
                "Config. dep. (mediana)": lambda g: mediana([f.get("configuraciones_deposito") for f in g]),
                "Mejor a los s (media)": lambda g: coma(st.mean([num(f["tiempo_mejor"]) for f in g]), 1)})):
        filas = leer_csv(R / carpeta / archivo)
        md += ["", f"**{nombre}** ({carpeta}/{archivo})", ""]
        md += [f"(no se encontró {carpeta}/{archivo})"] if filas is None else tabla(filas, extras)
    salida = R / "resumen_etapa6.md"
    salida.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Escrito {salida}")


if __name__ == "__main__":
    main()
