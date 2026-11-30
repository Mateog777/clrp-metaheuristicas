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


# =============================================================================
# Etapa 8: tablas, pruebas y figuras (sección 13 del cuaderno)
# =============================================================================
import json  # noqa: E402
from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402

ETIQUETAS = {"vnd": "VND", "genetico": "AG", "aco": "ACO", "tabu": "TS", "vns": "VNS",
             "genetico_puro": "AG puro", "aco_puro": "ACO puro", "tabu_estricta": "TS estricta"}


def _coma(x: float, d: int = 2) -> str:
    """Número con coma decimal, para las tablas del informe."""
    return f"{x:.{d}f}".replace(".", ",")


def seleccionar(filas: list[dict], variantes=None, instancias=None, semillas=None) -> list[dict]:
    return [f for f in filas if (variantes is None or f["variante"] in variantes)
            and (instancias is None or f["instancia"] in instancias)
            and (semillas is None or f["semilla"] in semillas)]


def tabla_por_instancia(filas: list[dict], variantes, instancias, semillas=None) -> list[dict]:
    """Métricas del plan por instancia y variante: mejor costo, costo medio,
    desviación estándar, brecha media y mejor frente a Hexaly, tiempo hasta la
    mejor y número de depósitos abiertos."""
    tabla = []
    for inst in instancias:
        for v in variantes:
            fs = seleccionar(filas, [v], [inst], semillas)
            if not fs:
                continue
            c = np.array([f["costo"] for f in fs])
            b = np.array([f["brecha"] for f in fs], dtype=float)
            tabla.append(dict(instancia=inst, variante=v, corridas=len(fs), mejor=c.min(), media=c.mean(),
                              de=c.std(ddof=1) if len(c) > 1 else 0.0, brecha_media=b.mean(),
                              brecha_mejor=b.min(), tiempo_mejor=np.mean([f["tiempo_mejor"] for f in fs]),
                              depositos=np.mean([len(f["depositos"]) for f in fs]),
                              factibles=all(f["factible_propio"] and f["factible_oficial"] for f in fs)))
    return tabla


def matriz_brechas(filas: list[dict], variantes, instancias, semillas=None) -> np.ndarray:
    """Brecha media de cada variante (columnas) en cada instancia (filas)."""
    return np.array([[np.mean([f["brecha"] for f in seleccionar(filas, [v], [i], semillas)])
                      for v in variantes] for i in instancias])


def friedman(matriz: np.ndarray) -> dict:
    """Friedman sobre las brechas medias: bloques = instancias, tratamientos =
    variantes [TA pp. 63-64]. Devuelve el estadístico, p y el rango medio."""
    est = stats.friedmanchisquare(*matriz.T)
    rangos = np.mean([stats.rankdata(fila) for fila in matriz], axis=0)
    return dict(estadistico=float(est.statistic), p=float(est.pvalue), rango_medio=rangos.tolist())


def wilcoxon_por_pares(matriz: np.ndarray, variantes) -> list[dict]:
    """Wilcoxon pareado por instancia entre cada par de variantes [TA pp. 63-64].
    Sin corrección por comparaciones múltiples (decisión pendiente de la etapa 8)."""
    res = []
    for a in range(len(variantes)):
        for b in range(a + 1, len(variantes)):
            x, y = matriz[:, a], matriz[:, b]
            p = 1.0 if np.allclose(x, y) else float(stats.wilcoxon(x, y).pvalue)
            res.append(dict(a=variantes[a], b=variantes[b], media_a=float(x.mean()),
                            media_b=float(y.mean()), p=p))
    return res


def mann_whitney_por_instancia(filas, a: str, b: str, instancias, semillas=None) -> list[dict]:
    """Ablación: compara las corridas independientes de dos variantes en cada
    instancia con Mann-Whitney [TA pp. 63-64]."""
    res = []
    for inst in instancias:
        x = [f["brecha"] for f in seleccionar(filas, [a], [inst], semillas)]
        y = [f["brecha"] for f in seleccionar(filas, [b], [inst], semillas)]
        if x and y:
            p = float(stats.mannwhitneyu(x, y, alternative="two-sided").pvalue)
            res.append(dict(instancia=inst, media_a=float(np.mean(x)), media_b=float(np.mean(y)), p=p))
    return res


def tabla_latex(tabla: list[dict], variantes, instancias, archivo: Path) -> str:
    """Tabla principal del informe: brecha media (y mejor) por instancia y
    metaheurística, con coma decimal. Escribe el .tex y devuelve el texto."""
    cab = " & ".join(ETIQUETAS.get(v, v) for v in variantes)
    lineas = [r"\begin{tabular}{l" + "r" * len(variantes) + "}", r"\hline",
              f"Instancia & {cab} \\\\", r"\hline"]
    for inst in instancias:
        celdas = []
        for v in variantes:
            t = next((t for t in tabla if t["instancia"] == inst and t["variante"] == v), None)
            celdas.append(f"{_coma(t['brecha_media'])} ({_coma(t['brecha_mejor'])})" if t else "--")
        nombre = inst.replace("mock_", "").replace("_", r"\_")
        lineas.append(f"{nombre} & {' & '.join(celdas)} \\\\")
    lineas += [r"\hline", r"\end{tabular}"]
    texto = "\n".join(lineas)
    archivo.parent.mkdir(parents=True, exist_ok=True)
    archivo.write_text(texto, encoding="utf-8")
    return texto


def figura_cajas(filas, variantes, instancias, semillas, archivo: Path, titulo: str = ""):
    """Diagrama de cajas de las brechas por metaheurística, una caja por
    variante y un panel por instancia."""
    fig, axs = plt.subplots(1, len(instancias), figsize=(2.6 * len(instancias), 3.2), sharey=False)
    axs = np.atleast_1d(axs)
    for ax, inst in zip(axs, instancias):
        datos = [[f["brecha"] for f in seleccionar(filas, [v], [inst], semillas)] for v in variantes]
        ax.boxplot(datos, tick_labels=[ETIQUETAS.get(v, v) for v in variantes])
        ax.axhline(0, ls="--", lw=0.8, color="tab:red")
        ax.set_title(inst.replace("mock_", ""), fontsize=8)
        ax.tick_params(labelsize=7)
    axs[0].set_ylabel("brecha frente a Hexaly (%)")
    fig.suptitle(titulo, fontsize=9)
    fig.tight_layout()
    _guardar(fig, archivo)
    return fig


def figura_convergencia(datos: list[dict], variantes, instancia: str, referencia: float | None,
                        archivo: Path):
    """Curvas de convergencia de las variantes en una instancia: para cada una,
    la corrida de costo mediano (mejor costo frente a segundos)."""
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for v in variantes:
        fs = sorted(seleccionar(datos, [v], [instancia]), key=lambda f: f["costo"])
        if not fs:
            continue
        f = fs[(len(fs) - 1) // 2]
        t = [p[1] for p in f["convergencia"]] + [f["tiempo"]]
        c = [p[2] for p in f["convergencia"]] + [f["convergencia"][-1][2]]
        ax.step(t, c, where="post", label=f"{ETIQUETAS.get(v, v)} (semilla {f['semilla']})")
    if referencia:
        ax.axhline(referencia, ls="--", color="tab:red", lw=1, label="Hexaly")
    ax.set_xlabel("segundos")
    ax.set_ylabel("mejor costo factible")
    ax.set_title(instancia.replace("mock_", ""), fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _guardar(fig, archivo)
    return fig


def _guardar(fig, archivo: Path) -> None:
    archivo.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(archivo.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(archivo.with_suffix(".pdf"), bbox_inches="tight")


def guardar_json(datos, archivo: Path) -> None:
    archivo.parent.mkdir(parents=True, exist_ok=True)
    archivo.write_text(json.dumps(datos, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


# =============================================================================
# Etapa 7: efectos de los parámetros y figura de las mallas (sección 11.3)
# =============================================================================
MALLAS_FIGURA = {"genetico": ("tam_poblacion", "c_mutacion"), "aco": ("hormigas", "rho"),
                 "tabu": ("permanencia", "iter_sin_mejora"), "vns": ("k_max", "intensidad")}


def _de_malla(filas: list[dict], variante: str) -> list[dict]:
    return [f for f in filas if f["variante"] == variante and str(f["etiqueta"]).startswith("malla")]


def efectos_principales(filas: list[dict], mejores: dict[str, float], parametros: dict) -> list[dict]:
    """Efecto de cada parámetro sensible: desviación media por nivel y prueba
    pareada sobre bloques (instancia, semilla, niveles de los demás
    parámetros): Friedman con tres o más niveles, Wilcoxon con dos."""
    res = []
    for v, params in parametros.items():
        fs = _de_malla(filas, v)
        for p in params:
            otros = [q for q in params if q != p]
            bloques: dict[tuple, dict[str, float]] = defaultdict(dict)
            for f in fs:
                clave = (f["instancia"], f["semilla"]) + tuple(json.dumps(f["config"][q]) for q in otros)
                bloques[clave][json.dumps(f["config"][p])] = desviacion(f, mejores)
            niveles = sorted({n for b in bloques.values() for n in b}, key=json.loads)
            if len(niveles) < 2:                     # parámetro sin variación en la malla (α del ACO)
                continue
            M = np.array([[b[n] for n in niveles] for b in bloques.values() if len(b) == len(niveles)])
            if len(niveles) > 2:
                pv = float(stats.friedmanchisquare(*M.T).pvalue)
            else:
                pv = float(stats.wilcoxon(M[:, 0], M[:, 1]).pvalue)
            res.append(dict(variante=v, parametro=p, niveles=[json.loads(n) for n in niveles],
                            desv_media=M.mean(axis=0).tolist(), bloques=len(M), p=pv))
    return res


def figura_mallas(filas: list[dict], mejores: dict[str, float], elegidas: dict, archivo: Path):
    """Desviación media (%) de cada celda de las mallas: un mapa por
    metaheurística (en el ACO, promedio sobre β). Recuadro: configuración elegida."""
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.4))
    for ax, (v, (pf, pc)) in zip(axs, MALLAS_FIGURA.items()):
        fs = _de_malla(filas, v)
        nf = sorted({json.dumps(f["config"][pf]) for f in fs}, key=json.loads)
        nc = sorted({json.dumps(f["config"][pc]) for f in fs}, key=json.loads)
        M = np.array([[np.mean([desviacion(f, mejores) for f in fs if json.dumps(f["config"][pf]) == a
                                and json.dumps(f["config"][pc]) == b]) for b in nc] for a in nf])
        ax.imshow(M, cmap="viridis_r")
        for i in range(len(nf)):
            for j in range(len(nc)):
                ax.text(j, i, _coma(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > M.mean() else "black")
        e = elegidas[v]
        if json.dumps(e.get(pf)) in nf and json.dumps(e.get(pc)) in nc:
            i, j = nf.index(json.dumps(e[pf])), nc.index(json.dumps(e[pc]))
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="red", lw=2))
        etiquetas = [b if b.startswith("[") else (str(int(float(b))) if float(b).is_integer() else _coma(float(b)))
                     for b in nc]
        ax.set_xticks(range(len(nc)), etiquetas, fontsize=7)
        ax.set_yticks(range(len(nf)), [a for a in nf], fontsize=7)
        ax.set_xlabel(pc, fontsize=8)
        ax.set_ylabel(pf, fontsize=8)
        ax.set_title(ETIQUETAS[v] + (" (promedio sobre β)" if v == "aco" else ""), fontsize=9)
    fig.suptitle("Desviación media frente a la mejor conocida (%), 14 corridas por celda", fontsize=10)
    fig.tight_layout()
    _guardar(fig, archivo)
    return fig
