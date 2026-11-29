# =============================================================================
#  equivalencia.py — prueba de equivalencia del cuaderno (etapa 6B, E14).
#  Herramienta de desarrollo: NO forma parte del entregable.
#
#  Ejecuta el mismo código de prueba (1) con los módulos de src/ y (2) dentro
#  del cuaderno, con un kernel real, y compara las salidas campo por campo.
#  Misma semilla y mismas iteraciones -> mismo costo, mismas rutas y misma
#  traza (sin los tiempos, que cambian entre ejecuciones).
#
#  Uso (desde la raíz del repositorio):
#    python desarrollo/equivalencia.py <prueba> <lado> [instancias...]
#      prueba: bloque1 (constructiva + VND) o bloque2 (las cuatro metaheurísticas)
#      lado:   modulos | cuaderno | comparar  (se pueden correr por separado,
#              porque cada llamada larga se corta a los 300 s)
#    Opciones por variables de entorno: VARIANTES=ag_memetico,vns
#    Requiere nbclient (pip install nbclient), solo para esta prueba.
# =============================================================================

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parents[1]
SRC = RAIZ / "desarrollo" / "modulos"
CUADERNO = RAIZ / "CLRP_metaheuristicas.ipynb"
TMP = RAIZ / "desarrollo" / "tmp"

PRACTICA = ["mock_small_consolidation", "mock_small_loose", "mock_small_loose_clustered",
            "mock_small_asym_depot_binding", "mock_small_moderate", "mock_small_asym_vehicle_binding",
            "mock_small_tight", "mock_medium_loose", "mock_medium_moderate", "mock_medium_tight"]
AJUSTE = ["diag_small_loose", "diag_small_loose_clustered", "diag_small_asym_depot_binding",
          "diag_small_asym_vehicle_binding", "diag_medium_tight"]


def ruta(nombre: str) -> str:
    carpeta = "ajuste" if nombre.startswith("diag_") else "instances"
    return str(RAIZ / "data" / carpeta / f"{nombre}.txt")


# Imports para correr las pruebas con los módulos.
PREAMBULO_MODULOS = """
import sys; sys.path.insert(0, {src!r})
from clrp_base import leer_instancia, verificar_solucion
from clrp_estado import listas_vecinos, Estado
from clrp_constructiva import constructiva
from clrp_vnd import busqueda_local
from clrp_genetico import GeneticoCLRP, ParametrosAG
from clrp_aco import ColoniaCLRP, ParametrosACO
from clrp_tabu import BusquedaTabu, ParametrosTabu
from clrp_vns import VNS, ParametrosVNS
"""

# Código de cada prueba: define resultado (dict serializable) a partir de RUTAS.
PRUEBAS = {
    "bloque1": """
def _rutas(sol):
    return [(int(r.deposito), [int(c) for c in r.clientes]) for r in sol.rutas_no_vacias()]

resultado = {}
for nombre, archivo in RUTAS.items():
    inst = leer_instancia(archivo)
    sol, res_c = constructiva(inst)
    vec = listas_vecinos(inst, 25)
    for s in SEMILLAS:
        est, r = busqueda_local(inst, sol, s, vec)
        final = est.a_solucion()
        resultado[f"{nombre}/{s}"] = dict(
            costo_constructiva=round(sol.costo(), 6), rutas_constructiva=_rutas(sol),
            escalones=res_c.conteo_escalones(), costo=round(final.costo(), 6),
            costo_seguido=round(r.costo_final, 6), rutas=_rutas(final), mejoras=r.mejoras,
            operaciones_deposito=r.operaciones_deposito,
            traza=[round(c, 6) for _, c in r.traza],
            factible=bool(verificar_solucion(final).factible))
""",
    "bloque2": """
import numpy as _np

def _j(x):
    if isinstance(x, dict):
        return {str(k): _j(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_j(v) for v in x]
    if isinstance(x, _np.ndarray):
        return _j(x.tolist())
    if isinstance(x, (bool, _np.bool_)):
        return bool(x)
    if isinstance(x, _np.integer):
        return int(x)
    if isinstance(x, (float, _np.floating)):
        return round(float(x), 6)
    return x

def _sin_tiempo(tr):
    if tr is None:
        return None
    if isinstance(tr, list):
        return [{k: v for k, v in f.items() if k != "tiempo"} for f in tr]
    return _np.asarray(tr)[:, :-1]

class _Obs:
    # Observador de prueba: lee lo que recibe, como hará el visor.
    def __init__(self):
        self.n, self.suma = 0, 0.0
    def __call__(self, it, costo, mejor, dato):
        self.n += 1
        if self.n % 5 == 0 and mejor is not None:
            sol = mejor() if callable(mejor) else mejor
            self.suma += sol.costo()

_VAR = {
    "ag_memetico": ("GeneticoCLRP", "ParametrosAG", dict(k_memetico=10, max_generaciones=22)),
    "ag_puro": ("GeneticoCLRP", "ParametrosAG", dict(max_generaciones=30)),
    "aco_memetico": ("ColoniaCLRP", "ParametrosACO", dict(busqueda_local="mejor_iteracion", max_iteraciones=8)),
    "aco_puro": ("ColoniaCLRP", "ParametrosACO", dict(max_iteraciones=20)),
    "tabu": ("BusquedaTabu", "ParametrosTabu", dict(max_iteraciones=1500)),
    "tabu_estricta": ("BusquedaTabu", "ParametrosTabu", dict(penalizacion="estricta", max_iteraciones=800)),
    "vns": ("VNS", "ParametrosVNS", dict(max_iteraciones=120)),
}
resultado = {}
for nombre, archivo in RUTAS.items():
    inst = leer_instancia(archivo)
    vec = listas_vecinos(inst, 25)
    for var in VARIANTES:
        clase, cpar, kw = _VAR[var]
        for s in SEMILLAS:
            for con_obs in OBSERVADOR:
                mh = globals()[clase](inst, s, globals()[cpar](tiempo_max=1e9, **kw), vec)
                obs = _Obs() if con_obs else None
                if con_obs:
                    mh.observador = obs
                r = mh.correr()
                d = {k: v for k, v in vars(r).items()
                     if k not in ("solucion", "tiempo", "tiempo_mejor", "vnd_tiempo", "parametros", "traza")}
                d["traza"] = _sin_tiempo(r.traza)
                d["rutas"] = [(int(x.deposito), [int(c) for c in x.clientes]) for x in r.solucion.rutas_no_vacias()]
                d["factible"] = bool(verificar_solucion(r.solucion).factible)
                clave = f"{nombre}/{var}/{s}"
                if con_obs:
                    clave += "/obs"
                    d["llamadas_observador"] = obs.n   # se informa aparte; no entra en la comparación
                resultado[clave] = _j(d)
""",
}


def variables(rutas: dict, semillas: list[int], observador: list[bool]) -> str:
    variantes = os.environ.get("VARIANTES", "ag_memetico,ag_puro,aco_memetico,aco_puro,tabu,tabu_estricta,vns")
    return (f"\nRUTAS = {rutas!r}\nSEMILLAS = {semillas!r}\nOBSERVADOR = {observador!r}\n"
            f"VARIANTES = {variantes.split(',')!r}\n")


def con_modulos(prueba: str, rutas: dict, semillas: list[int]) -> dict:
    TMP.mkdir(parents=True, exist_ok=True)
    salida = TMP / f"{prueba}_modulos.json"
    script = (PREAMBULO_MODULOS.format(src=str(SRC)) + variables(rutas, semillas, [False])
              + PRUEBAS[prueba] + f"\nimport json; json.dump(resultado, open({str(salida)!r}, 'w'))\n")
    (TMP / f"{prueba}_modulos.py").write_text(script, encoding="utf-8")
    subprocess.run([sys.executable, str(TMP / f"{prueba}_modulos.py")], check=True, cwd=str(TMP))
    return json.loads(salida.read_text())


def con_cuaderno(prueba: str, rutas: dict, semillas: list[int], extra: str = "") -> dict:
    TMP.mkdir(parents=True, exist_ok=True)
    salida = TMP / f"{prueba}_cuaderno.json"
    nb = nbformat.read(CUADERNO, as_version=4)
    for c in nb.cells:                      # ningún modo: solo se definen las funciones
        if c.cell_type == "code" and 'MODO = "demo"' in c.source:
            c.source = c.source.replace('MODO = "demo"', 'MODO = "equivalencia"')
    nb.cells.append(nbformat.v4.new_code_cell(
        extra + variables(rutas, semillas, [False, True]) + PRUEBAS[prueba]
        + f"\nimport json; json.dump(resultado, open({str(salida)!r}, 'w'))\n"))
    cliente = NotebookClient(nb, timeout=3000, kernel_name="python3",
                             resources={"metadata": {"path": str(RAIZ)}})
    cliente.execute()
    nbformat.write(nb, TMP / f"{prueba}_ejecutado.ipynb")
    return json.loads(salida.read_text())


def comparar(a: dict, b: dict) -> list[str]:
    """Cada caso del cuaderno (con y sin observador) contra el de los módulos."""
    difs = []
    b = {k: {c: v for c, v in d.items() if c != "llamadas_observador"} for k, d in b.items()}
    a = dict(a, **{k + "/obs": v for k, v in a.items() if any(x.endswith("/obs") for x in b)})
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            difs.append(f"{k}: falta en uno de los dos")
            continue
        for campo in sorted(set(a[k]) | set(b[k])):
            if a[k].get(campo) != b[k].get(campo):
                difs.append(f"{k}.{campo}: módulos={str(a[k].get(campo))[:80]} cuaderno={str(b[k].get(campo))[:80]}")
    return difs


def main() -> None:
    prueba, lado = sys.argv[1], sys.argv[2]
    nombres = sys.argv[3:] or PRACTICA + AJUSTE
    rutas = {n: ruta(n) for n in nombres}
    semillas = [1, 2]
    if lado == "modulos":
        t = time.time()
        a = con_modulos(prueba, rutas, semillas)
        print(f"Módulos: {len(a)} casos en {time.time() - t:.0f} s")
        return
    if lado == "cuaderno":
        t = time.time()
        b = con_cuaderno(prueba, rutas, semillas)
        print(f"Cuaderno: {len(b)} casos en {time.time() - t:.0f} s")
        return
    a = json.loads((TMP / f"{prueba}_modulos.json").read_text())
    b = json.loads((TMP / f"{prueba}_cuaderno.json").read_text())
    llamadas = [v["llamadas_observador"] for v in b.values() if "llamadas_observador" in v]
    if llamadas:
        print(f"Observador: {len(llamadas)} corridas, entre {min(llamadas)} y {max(llamadas)} llamadas")
    print(f"Casos: módulos {len(a)}, cuaderno {len(b)}")
    difs = comparar(a, b)
    infactibles = [k for k, v in b.items() if not v.get("factible", True)]
    print("Diferencias:", len(difs))
    for d in difs[:20]:
        print("  ", d)
    print("Infactibles:", infactibles or "ninguna")
    sys.exit(1 if difs or infactibles else 0)


if __name__ == "__main__":
    main()
