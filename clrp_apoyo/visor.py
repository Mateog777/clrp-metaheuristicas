# =============================================================================
#  clrp_apoyo/visor.py — visor en vivo (E04, E10)
#
#  Muestra, mientras corre una metaheurística, el mapa de la mejor solución
#  (depósitos abiertos y rutas por color) y su curva de convergencia por
#  iteración, con un dato propio del método: diversidad del genético,
#  entropía de la feromona del ACO, λ de la tabú o vecindario de la VNS.
#  Lo llama el observador del banco entre iteraciones y se redibuja a lo sumo
#  una vez por segundo. Solo lee la solución: no consume números aleatorios,
#  así que con el mismo número de iteraciones el resultado es idéntico con y
#  sin visor. Se usa en los modos de demostración y reproducción; en el ajuste
#  y en el experimento final queda apagado.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np

NOMBRES = {"genetico": "Algoritmo genético memético", "aco": "Colonia de hormigas MAX-MIN",
           "tabu": "Búsqueda tabú", "vns": "VNS general", "genetico_puro": "Genético puro",
           "aco_puro": "ACO puro", "tabu_estricta": "Tabú estricta"}


def dibujar_solucion(ax, sol, titulo: str = "") -> None:
    """Mapa de una solución: clientes, depósitos (abiertos en color, cerrados
    huecos) y cada ruta con el color de su depósito. Los nodos se numeran como
    en la instancia: depósitos 0..m-1 y clientes m..m+n-1."""
    inst = sol.inst
    xy = inst.coords
    m = inst.m
    ax.clear()
    ax.scatter(xy[m:, 0], xy[m:, 1], s=4, c="0.6", zorder=1)
    abiertos = sol.depositos_abiertos()
    colores = {d: plt.cm.tab20(d % 20) for d in abiertos}       # mismo color por depósito en todos los mapas
    for r in sol.rutas_no_vacias():
        camino = [r.deposito, *r.clientes, r.deposito]
        ax.plot(xy[camino, 0], xy[camino, 1], lw=0.8, color=colores[r.deposito], zorder=2)
    cerrados = [d for d in range(m) if d not in colores]
    ax.scatter(xy[cerrados, 0], xy[cerrados, 1], marker="s", s=40, facecolors="none",
               edgecolors="0.4", zorder=3)
    ax.scatter(xy[abiertos, 0], xy[abiertos, 1], marker="s", s=60,
               c=[colores[d] for d in abiertos], edgecolors="black", zorder=4)
    ax.set_title(titulo, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal", adjustable="datalim")


def _dato_metodo(variante: str, dato) -> str:
    """Texto con el dato propio del método (lo que recibe el observador)."""
    if not dato:
        return ""
    if variante.startswith("genetico"):
        return f"diversidad de rutas {dato.get('div_rutas', float('nan')):.2f}"
    if variante.startswith("aco"):
        return f"entropía de depósitos {dato.get('entropia_depositos', float('nan')):.2f}"
    if variante.startswith("tabu"):
        lam = np.asarray(dato["lambda"]).ravel()
        estado = "factible" if dato["factible"] else "infactible"
        return f"λ = {', '.join(f'{x:.3g}' for x in lam)} · actual {estado}"
    if variante == "vns":
        return f"vecindario {dato['vecindario']}"
    return ""


class Visor:
    """Visor de una corrida. Se llama como el observador:
    visor(iteración, mejor costo, mejor solución o función, dato, segundos)."""

    def __init__(self, variante: str, instancia: str, referencia: float | None = None,
                 intervalo: float = 1.0):
        from IPython.display import display
        self.variante, self.instancia, self.referencia = variante, instancia, referencia
        self.intervalo = intervalo
        self.ultimo = -math.inf
        self.curva_it: list[int] = []
        self.curva_costo: list[float] = []
        self.args = None                      # última llamada recibida (para el cuadro final)
        self.fig, (self.ax_mapa, self.ax_curva) = plt.subplots(
            1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
        plt.close(self.fig)                   # se muestra solo con display
        self.salida = display(self.fig, display_id=True)

    def __call__(self, iteracion, costo, mejor, dato, segundos) -> None:
        if math.isfinite(costo) and (not self.curva_costo or costo < self.curva_costo[-1]):
            self.curva_it.append(int(iteracion))
            self.curva_costo.append(float(costo))
        self.args = (iteracion, costo, mejor, dato, segundos)
        ahora = time.perf_counter()
        if ahora - self.ultimo >= self.intervalo:
            self.ultimo = ahora
            self._dibujar()

    def terminar(self) -> None:
        """Cuadro final con el último estado recibido (la solución reportada)."""
        if self.args is not None:
            self._dibujar(final=True)

    def _dibujar(self, final: bool = False) -> None:
        iteracion, costo, mejor, dato, segundos = self.args
        sol = mejor() if callable(mejor) else mejor
        nombre = NOMBRES.get(self.variante, self.variante)
        if sol is not None:
            brecha = (f" · brecha {100 * (costo - self.referencia) / self.referencia:+.2f} %"
                      if self.referencia else "")
            dibujar_solucion(self.ax_mapa, sol, f"{self.instancia}: costo {costo:,.2f}{brecha}\n"
                             f"{len(sol.depositos_abiertos())} depósitos, {sol.num_rutas()} rutas")
        ax = self.ax_curva
        ax.clear()
        if self.curva_it:
            xs = self.curva_it + [int(iteracion)]
            ys = self.curva_costo + [self.curva_costo[-1]]
            ax.step(xs, ys, where="post", color="tab:blue")
        if self.referencia:
            ax.axhline(self.referencia, ls="--", color="tab:red", lw=1, label="Hexaly")
            ax.legend(fontsize=8)
        ax.set_xlabel("iteración")
        ax.set_ylabel("mejor costo factible")
        ax.set_title(f"{'Final · ' if final else ''}iteración {iteracion} · {segundos:.0f} s\n"
                     f"{_dato_metodo(self.variante, dato)}", fontsize=9)
        ax.grid(alpha=0.3)
        self.fig.suptitle(nombre, fontsize=11)
        self.fig.tight_layout()
        self.salida.update(self.fig)
