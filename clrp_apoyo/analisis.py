# =============================================================================
#  clrp_apoyo/analisis.py — resúmenes, pruebas estadísticas, tablas y figuras
#
#  Etapa 7 (E09): desviación porcentual frente a la mejor solución conocida de
#  cada instancia de ajuste [TA pp. 60-61], rango medio como desempate
#  [TA pp. 64-65] y Wilcoxon pareado para la confirmación de los parámetros
#  fijados (E08, paso 4).
#  (Las tablas y figuras de la etapa 8 se agregan en el bloque siguiente.)
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy import stats


def mejores_conocidas(filas: list[dict]) -> dict[str, float]:
    """Mejor costo factible de cada instancia entre todas las corridas dadas."""
    mejor: dict[str, float] = {}
    for f in filas:
        if f["factible_propio"] and f["factible_oficial"]:
            mejor[f["instancia"]] = min(mejor.get(f["instancia"], np.inf), f["costo"])
    return mejor


def desviacion(fila: dict, mejores: dict[str, float]) -> float:
    """Desviación porcentual del costo frente a la mejor conocida de su instancia."""
    return 100.0 * (fila["costo"] - mejores[fila["instancia"]]) / mejores[fila["instancia"]]


def resumen_configuraciones(filas: list[dict], variante: str, mejores: dict[str, float]) -> list[dict]:
    """Una fila por configuración de la variante, ordenadas por desviación media
    y, si empatan, por rango medio. El rango se calcula en cada bloque
    (instancia, semilla) entre las configuraciones que tienen ese bloque
    completo; 1 es el menor costo y los empates reciben el rango promedio."""
    propias = [f for f in filas if f["variante"] == variante]
    por_config: dict[str, list[dict]] = defaultdict(list)
    for f in propias:
        por_config[f["id_config"]].append(f)
    bloques: dict[tuple, dict[str, float]] = defaultdict(dict)
    for f in propias:
        bloques[(f["instancia"], f["semilla"])][f["id_config"]] = f["costo"]
    configs = sorted(por_config)
    rangos: dict[str, list[float]] = defaultdict(list)
    for costos in bloques.values():
        if len(costos) == len(configs):
            r = stats.rankdata([costos[c] for c in configs])
            for c, ri in zip(configs, r):
                rangos[c].append(float(ri))
    resumen = []
    for c in configs:
        fs = por_config[c]
        d = [desviacion(f, mejores) for f in fs]
        resumen.append(dict(id_config=c, etiqueta=fs[0]["etiqueta"], config=fs[0]["config"],
                            corridas=len(fs), desv_media=float(np.mean(d)),
                            rango_medio=float(np.mean(rangos[c])) if rangos[c] else np.nan,
                            todas_factibles=all(f["factible_propio"] and f["factible_oficial"] for f in fs)))
    resumen.sort(key=lambda x: (x["desv_media"], x["rango_medio"]))
    return resumen


def wilcoxon_pareado(filas: list[dict], id_a: str, id_b: str, mejores: dict[str, float]) -> dict:
    """Compara dos configuraciones de la misma variante sobre los pares
    (instancia, semilla) que ambas tienen. Prueba de rangos con signo de
    Wilcoxon, bilateral; la alternativa mejora si su media es menor y p < 0,05."""
    a = {(f["instancia"], f["semilla"]): desviacion(f, mejores) for f in filas if f["id_config"] == id_a}
    b = {(f["instancia"], f["semilla"]): desviacion(f, mejores) for f in filas if f["id_config"] == id_b}
    pares = sorted(set(a) & set(b))
    x = np.array([a[k] for k in pares])
    y = np.array([b[k] for k in pares])
    if len(pares) == 0 or np.allclose(x, y):
        p = 1.0
    else:
        p = float(stats.wilcoxon(x, y, alternative="two-sided").pvalue)
    return dict(pares=len(pares), media_a=float(x.mean()) if len(x) else np.nan,
                media_b=float(y.mean()) if len(y) else np.nan, p=p)
