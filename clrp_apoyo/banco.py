# =============================================================================
#  clrp_apoyo/banco.py — banco de experimentos (secciones 10 a 12 del cuaderno)
#
#  Una corrida es (variante, configuración, instancia, semilla) con su límite
#  de tiempo. El banco recorre las corridas de un experimento en serie y, al
#  terminar cada una:
#    1. llama a la función `ejecutar` del cuaderno, que corre la metaheurística,
#       escribe la solución en el formato del reto y la pasa por los dos
#       verificadores;
#    2. escribe su punto de control: puntos_control/<experimento>/<clave>.json,
#       con todos sus datos y su curva de convergencia (E11);
#    3. agrega su fila a resultados/<experimento>/corridas.csv.
#  Al reanudar se saltan las corridas que ya tienen punto de control. El CSV se
#  puede volver a recopilar desde los puntos de control en cualquier momento.
#
#  Las escrituras se reintentan si otro programa (antivirus, git, un
#  sincronizador) tiene el archivo abierto en ese instante, para que un
#  bloqueo momentáneo no detenga una ejecución de muchas horas.
#
#  El observador que recibe cada metaheurística (E10, E16) guarda la curva de
#  convergencia, actualiza el medidor de avance cada 2 s y, si se pide, el
#  visor. Solo lee: no consume números aleatorios ni cambia la búsqueda.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

# Columnas del CSV, en orden. Cada fila sale del punto de control de una corrida.
COLUMNAS = ["experimento", "variante", "etiqueta", "config", "instancia", "semilla",
            "tiempo_limite", "costo", "referencia", "brecha", "iteraciones", "vnd_llamadas",
            "iteracion_mejor", "tiempo", "tiempo_mejor", "tiempo_total", "depositos", "rutas",
            "factible_propio", "factible_oficial", "costo_oficial", "hora"]


# -----------------------------------------------------------------------------
# 1. Corridas
# -----------------------------------------------------------------------------
@dataclass
class Corrida:
    experimento: str                 # "demo", "ajuste" o "final"
    variante: str                    # "genetico", "aco", "tabu", "vns", "vnd" o de ablación
    config: dict                     # parámetros sensibles; {} = los de la variante
    instancia: str
    semilla: int
    tiempo: float                    # límite en segundos (0 en el VND, que no tiene límite)
    etiqueta: str = ""               # nombre corto de la configuración (p. ej. "malla 4")
    iteraciones: dict = field(default_factory=dict)   # solo para reproducir (AG03)

    @property
    def id_config(self) -> str:
        """Huella corta de la configuración: identifica la misma configuración
        en distintas instancias y semillas."""
        texto = json.dumps(self.config, sort_keys=True)
        return hashlib.sha1(texto.encode()).hexdigest()[:8]

    @property
    def clave(self) -> str:
        """Nombre único de la corrida, usado para el punto de control y la solución."""
        return f"{self.variante}__{self.id_config}__{self.instancia}__s{self.semilla}"


# -----------------------------------------------------------------------------
# 2. Medidor de avance (E16)
# -----------------------------------------------------------------------------
def _duracion(segundos: float) -> str:
    segundos = max(0, int(segundos))
    h, resto = divmod(segundos, 3600)
    return f"{h} h {resto // 60:02d} min" if h else f"{resto // 60} min {resto % 60:02d} s"


class Medidor:
    """Barra con el porcentaje del presupuesto total de tiempo (cada corrida pesa
    su límite), que avanza también dentro de la corrida en curso. Se muestra
    como una salida de IPython que se reemplaza y se copia en progreso.txt."""

    def __init__(self, nombre: str, presupuesto: float, hecho: float, n_total: int, n_hechas: int,
                 archivo: Path):
        from IPython.display import Pretty, display
        self._Pretty = Pretty
        self.nombre, self.presupuesto, self.hecho = nombre, max(presupuesto, 1e-9), hecho
        self.n_total, self.n_hechas = n_total, n_hechas
        self.archivo = archivo
        self.inicio = time.time()
        self.ultima_fila = "ninguna en esta ejecución"
        self.salida = display(Pretty(""), display_id=True)

    def actualizar(self, corrida: Corrida | None, segundos: float) -> None:
        en_curso = min(segundos, corrida.tiempo) if corrida else 0.0
        frac = min(1.0, (self.hecho + en_curso) / self.presupuesto)
        llenos = int(round(30 * frac))
        restante = self.presupuesto - self.hecho - en_curso
        lineas = [f"[{'█' * llenos}{'░' * (30 - llenos)}] {100 * frac:5.1f} %   "
                  f"{self.nombre}: {self.n_hechas}/{self.n_total} corridas"]
        if corrida:
            lineas.append(f"Corrida actual: {corrida.variante} · {corrida.etiqueta or corrida.id_config} · "
                          f"{corrida.instancia} · semilla {corrida.semilla} · "
                          f"{segundos:.0f}/{corrida.tiempo:.0f} s")
        lineas.append(f"Transcurrido {_duracion(time.time() - self.inicio)} · "
                      f"restante ≈ {_duracion(restante)} · última fila guardada: {self.ultima_fila}")
        texto = "\n".join(lineas)
        self.salida.update(self._Pretty(texto))
        try:
            self.archivo.write_text(f"Actualizado: {datetime.now():%Y-%m-%d %H:%M:%S}\n{texto}\n",
                                    encoding="utf-8")
        except OSError:
            pass                                  # el archivo es solo informativo

    def terminada(self, corrida: Corrida) -> None:
        self.hecho += corrida.tiempo
        self.n_hechas += 1
        self.ultima_fila = f"{datetime.now():%H:%M:%S}"
        self.actualizar(None, 0.0)


# -----------------------------------------------------------------------------
# 3. Observador que recibe cada metaheurística
# -----------------------------------------------------------------------------
class Observador:
    """Lo llama la metaheurística entre iteraciones con
    (iteración, mejor costo, mejor solución o función que la construye, datos
    propios del método). Guarda la convergencia, actualiza el medidor cada 2 s
    y pasa todo al visor si hay uno."""

    def __init__(self, medidor: Medidor | None = None, corrida: Corrida | None = None,
                 visor: Callable | None = None):
        self.medidor, self.corrida, self.visor = medidor, corrida, visor
        self.t0 = time.perf_counter()
        self.ultimo_medidor = 0.0
        self.mejor = math.inf
        self.convergencia: list[tuple[int, float, float]] = []   # (iteración, segundos, mejor costo)

    def __call__(self, iteracion: int, costo: float, mejor, dato) -> None:
        ahora = time.perf_counter() - self.t0
        if costo < self.mejor - 1e-9:
            self.mejor = costo
            self.convergencia.append((int(iteracion), round(ahora, 3), round(float(costo), 4)))
        if self.medidor is not None and ahora - self.ultimo_medidor >= 2.0:
            self.ultimo_medidor = ahora
            self.medidor.actualizar(self.corrida, ahora)
        if self.visor is not None:
            self.visor(iteracion, costo, mejor, dato, ahora)


# -----------------------------------------------------------------------------
# 4. Ejecutar un experimento y recopilar sus resultados
# -----------------------------------------------------------------------------
def con_reintentos(funcion: Callable, *args, intentos: int = 10, espera: float = 1.0, **kwargs):
    """Llama a funcion; si falla con un error del sistema de archivos (en
    Windows, otro programa tiene el archivo abierto en ese instante), espera
    y vuelve a intentar. Si falla `intentos` veces seguidas, deja pasar el error."""
    for k in range(intentos):
        try:
            return funcion(*args, **kwargs)
        except OSError:
            if k == intentos - 1:
                raise
            time.sleep(espera)


def _escribir_json(ruta: Path, datos: dict) -> None:
    """Escritura atómica: si se interrumpe a la mitad, no queda un archivo roto."""
    def escribir():
        tmp = ruta.with_suffix(".tmp")
        tmp.write_text(json.dumps(datos, ensure_ascii=False, indent=1), encoding="utf-8")
        os.replace(tmp, ruta)
    con_reintentos(escribir)


def _agregar_fila(archivo: Path, datos: dict) -> None:
    def agregar():
        nuevo = not archivo.exists()
        with archivo.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNAS)
            if nuevo:
                w.writeheader()
            w.writerow(_fila_csv(datos))
    con_reintentos(agregar)


def _fila_csv(datos: dict) -> dict:
    fila = {c: datos.get(c, "") for c in COLUMNAS}
    for c in ("config", "depositos"):
        fila[c] = json.dumps(fila[c], ensure_ascii=False)
    return fila


def ejecutar(nombre: str, corridas: list[Corrida], correr: Callable, dir_resultados: Path,
             dir_puntos_control: Path, visor: Callable | None = None, medidor: bool = True,
             presupuesto_extra: float = 0.0, hecho_extra: float = 0.0) -> list[dict]:
    """Corre en serie las corridas que no tienen punto de control.

    correr(corrida, archivo_solucion, observador) -> dict con los datos de la
    corrida (los de COLUMNAS y los que se quieran guardar además).
    visor: función que recibe la corrida y devuelve su visor (o None).
    presupuesto_extra y hecho_extra: segundos de corridas que se agregarán
    después o que ya se hicieron en otra llamada (por ejemplo, la confirmación
    de la etapa 7), para que el porcentaje del medidor se refiera al total.
    Devuelve las filas de todo el experimento (recopiladas al final).
    """
    claves = [c.clave for c in corridas]
    if len(set(claves)) != len(claves):
        raise ValueError("hay corridas repetidas en el experimento")
    carpeta_pc = dir_puntos_control / nombre
    carpeta_res = dir_resultados / nombre
    (carpeta_res / "soluciones").mkdir(parents=True, exist_ok=True)
    carpeta_pc.mkdir(parents=True, exist_ok=True)
    hechas = {p.stem for p in carpeta_pc.glob("*.json")}
    pendientes = [c for c in corridas if c.clave not in hechas]
    print(f"{nombre}: {len(corridas)} corridas, {len(corridas) - len(pendientes)} ya hechas, "
          f"{len(pendientes)} pendientes")
    med = None
    if medidor and pendientes:
        med = Medidor(nombre, sum(c.tiempo for c in corridas) + presupuesto_extra + hecho_extra,
                      sum(c.tiempo for c in corridas if c.clave in hechas) + hecho_extra,
                      len(corridas), len(corridas) - len(pendientes), carpeta_res / "progreso.txt")
        med.actualizar(None, 0.0)
    archivo_csv = carpeta_res / "corridas.csv"
    for c in pendientes:
        vis = visor(c) if visor is not None else None
        obs = Observador(med, c, vis)
        inicio = time.perf_counter()
        datos = correr(c, carpeta_res / "soluciones" / f"{c.clave}.sol.txt", obs)
        if vis is not None:
            vis.terminar()
        datos.update(experimento=c.experimento, variante=c.variante, etiqueta=c.etiqueta,
                     config=c.config, instancia=c.instancia, semilla=c.semilla,
                     tiempo_limite=c.tiempo, tiempo_total=round(time.perf_counter() - inicio, 2),
                     hora=f"{datetime.now():%Y-%m-%d %H:%M:%S}", clave=c.clave,
                     id_config=c.id_config, convergencia=obs.convergencia)
        _escribir_json(carpeta_pc / f"{c.clave}.json", datos)
        _agregar_fila(archivo_csv, datos)
        if med is not None:
            med.terminada(c)
    return recopilar(nombre, dir_resultados, dir_puntos_control)


def recopilar(nombre: str, dir_resultados: Path, dir_puntos_control: Path) -> list[dict]:
    """Rehace resultados/<nombre>/corridas.csv desde los puntos de control y
    devuelve sus datos completos (incluida la convergencia)."""
    datos = [json.loads(p.read_text(encoding="utf-8"))
             for p in sorted((dir_puntos_control / nombre).glob("*.json"))]
    carpeta_res = dir_resultados / nombre
    carpeta_res.mkdir(parents=True, exist_ok=True)
    def escribir():
        with (carpeta_res / "corridas.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNAS)
            w.writeheader()
            for d in datos:
                w.writerow(_fila_csv(d))
    con_reintentos(escribir)
    return datos
