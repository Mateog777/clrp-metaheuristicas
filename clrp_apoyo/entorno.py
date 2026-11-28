# =============================================================================
#  clrp_apoyo/entorno.py — entorno de ejecución y datos (sección 2 del cuaderno)
#
#  1. Versiones de los paquetes y equipo, para la sección experimental del
#     informe (se reportan una sola vez y aplican a todos los tiempos).
#  2. Instancias de práctica: costos de Hexaly y huellas SHA-256 de las del
#     repositorio oficial del reto (instances/mock, commit 450520c).
#  3. Instancias de ajuste (E07): parámetros, huellas y generación con el
#     generador oficial si faltan.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

# -----------------------------------------------------------------------------
# 1. Versiones y equipo
# -----------------------------------------------------------------------------
PAQUETES = ("numpy", "numba", "llvmlite", "scipy", "matplotlib", "smio-clrp")


def nombre_procesador() -> str:
    """Nombre comercial del procesador (en Windows, del registro del sistema)."""
    try:
        if platform.system() == "Windows":
            import winreg
            clave = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, clave) as k:
                return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if platform.system() == "Linux":
            for linea in Path("/proc/cpuinfo").read_text().splitlines():
                if linea.startswith("model name"):
                    return linea.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip()
    except OSError:
        pass
    return platform.processor() or "desconocido"


def memoria_gb() -> float | None:
    """Memoria RAM total en GiB, sin bibliotecas adicionales."""
    try:
        if platform.system() == "Windows":
            import ctypes

            class _Memoria(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + \
                           [(c, ctypes.c_ulonglong) for c in ("total", "libre", "total_pag", "libre_pag",
                                                               "total_virt", "libre_virt", "libre_ext")]
            m = _Memoria()
            m.dwLength = ctypes.sizeof(_Memoria)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.total / 2 ** 30, 1)
        if platform.system() == "Linux":
            for linea in Path("/proc/meminfo").read_text().splitlines():
                if linea.startswith("MemTotal"):
                    return round(int(linea.split()[1]) / 2 ** 20, 1)
        if platform.system() == "Darwin":
            salida = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            return round(int(salida.stdout) / 2 ** 30, 1)
    except (OSError, ValueError, AttributeError):
        pass
    return None


def describir(archivo: Path | None = None) -> dict:
    """Equipo y versiones; los imprime y, si se da un archivo, los guarda en JSON."""
    def version(p):
        try:
            return metadata.version(p)
        except metadata.PackageNotFoundError:
            return None
    datos = {"procesador": nombre_procesador(), "nucleos_logicos": os.cpu_count(),
             "memoria_GiB": memoria_gb(), "sistema": platform.platform(),
             "python": platform.python_version(), "colab": "google.colab" in sys.modules}
    datos.update({p: version(p) for p in PAQUETES})
    if archivo is not None:
        archivo.parent.mkdir(parents=True, exist_ok=True)
        archivo.write_text(json.dumps(datos, indent=2, ensure_ascii=False), encoding="utf-8")
    for clave, valor in datos.items():
        print(f"{clave:>16}: {valor}")
    return datos


def huella(ruta: Path) -> str:
    """SHA-256 del archivo, con los finales de línea normalizados a LF."""
    return hashlib.sha256(Path(ruta).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


# -----------------------------------------------------------------------------
# 2. Instancias de práctica
# -----------------------------------------------------------------------------
# Costo de la solución de Hexaly publicada en la página de práctica del reto
# (app.smiochallenge.com/practice), en el orden de la tabla del plan.
HEXALY = {
    "mock_small_consolidation": 16271.05,
    "mock_small_loose": 29600.47,
    "mock_small_loose_clustered": 23730.63,
    "mock_small_asym_depot_binding": 37436.32,
    "mock_small_moderate": 40181.44,
    "mock_small_asym_vehicle_binding": 41559.40,
    "mock_small_tight": 41676.97,
    "mock_medium_loose": 56457.52,
    "mock_medium_moderate": 73582.52,
    "mock_medium_tight": 64802.84,
}
INSTANCIAS_PRACTICA = list(HEXALY)

# Huellas de instances/mock del repositorio oficial en el commit 450520c.
HUELLAS_PRACTICA = {
    "mock_small_consolidation": "fcb3642ceb98f085c5fcd23e9397d88cc249980e5ff0858e80156b9ded638fcf",
    "mock_small_loose": "91524ee89009ecc7ee30d7197128c479b1d247d06b9b154428f1f8c41bee7446",
    "mock_small_loose_clustered": "afcc98d10df8817172f18adbce651facaa00b0c67e20a8940c1412a110c0d59c",
    "mock_small_asym_depot_binding": "a5f07427ada6cbc11e9c1deeffd748aee5ae473c9db2a85fb4e3a326ff47ef77",
    "mock_small_moderate": "593532e5561034e54ed05f3006ea6389da9104b1540203fa91858cd25ba414a8",
    "mock_small_asym_vehicle_binding": "e018a9dd08e83a4b604d593f168924609d93f56fdeea718d4a339df45171990a",
    "mock_small_tight": "27a11c9e6e5608851f5650f164218d82996c215ab165b0f2fc253934ef97a259",
    "mock_medium_loose": "21f8f1ceeb8144de78b83139cc5835c99f7437115b4850c1e87ee8117a11d2a7",
    "mock_medium_moderate": "6126ee9bd940a6741be465c725ee9bf89eb8ed051c49333a09842a29363822c4",
    "mock_medium_tight": "985171a1bc9f9d50a17f7a33e6e7cdd3fbf9dd7484374e23bf4376874c406d2b",
}


def comprobar_practica(carpeta: Path) -> None:
    """Compara cada instancia de práctica con la del repositorio oficial."""
    print(f"Instancias de práctica en {carpeta}")
    for nombre in INSTANCIAS_PRACTICA:
        igual = huella(carpeta / f"{nombre}.txt") == HUELLAS_PRACTICA[nombre]
        print(f"  {nombre:<34} {'idéntica al repositorio oficial' if igual else 'DISTINTA del repositorio oficial'}")
        if not igual:
            raise RuntimeError(f"{nombre} no coincide con la del repositorio oficial")


# -----------------------------------------------------------------------------
# 3. Instancias de ajuste (E07)
# -----------------------------------------------------------------------------
#  Cinco hermanas de familias de práctica: los parámetros de su familia en
#  configs/mock-2026.yaml con semillas nuevas (las de práctica usan
#  7001-7010). El filtro de factibilidad del generador rechazó las semillas
#  9006 y 9010; por eso se usan la 9016 y la 9020.
VERSION_GENERADOR = "0.1.0"          # la misma de configs/mock-2026.yaml
PARAMETROS_AJUSTE = [
    dict(name="diag_small_loose",                   # hermana de mock_small_loose (7001)
         n=220, m=11, vehicle_capacity=50, route_fixed_cost=12.0,
         rho_depot_target=0.40, rho_vehicle_target=0.40,
         spatial="uniform", depot_positioning="random", demand="uniform",
         demand_range=[1, 20], opening_cost_range=[200.0, 1000.0], seed=9001),
    dict(name="diag_small_loose_clustered",         # hermana de mock_small_loose_clustered (7002)
         n=240, m=12, vehicle_capacity=55, route_fixed_cost=14.0,
         rho_depot_target=0.45, rho_vehicle_target=0.45,
         spatial="clustered", depot_positioning="grid", demand="bimodal", num_clusters=5,
         demand_range=[1, 50], opening_cost_range=[300.0, 1200.0],
         seed=9002, capacity_load_balanced=True),
    dict(name="diag_small_asym_depot_binding",      # hermana de mock_small_asym_depot_binding (7005)
         n=300, m=12, vehicle_capacity=50, route_fixed_cost=20.0,
         rho_depot_target=0.9, rho_vehicle_target=0.4,
         spatial="uniform", depot_positioning="grid", demand="uniform",
         demand_range=[1, 20], opening_cost_range=[400.0, 1500.0],
         seed=9005, capacity_load_balanced=True),
    dict(name="diag_small_asym_vehicle_binding",    # hermana de mock_small_asym_vehicle_binding (7006)
         n=340, m=14, vehicle_capacity=50, route_fixed_cost=24.0,
         rho_depot_target=0.4, rho_vehicle_target=0.98,
         spatial="uniform", depot_positioning="grid", demand="uniform",
         demand_range=[1, 20], opening_cost_range=[400.0, 1500.0],
         seed=9016, capacity_load_balanced=True),
    dict(name="diag_medium_tight",                  # hermana de mock_medium_tight (7010)
         n=900, m=28, vehicle_capacity=75, route_fixed_cost=30.0,
         rho_depot_target=0.88, rho_vehicle_target=0.97,
         spatial="clustered", depot_positioning="co_located", demand="uniform", num_clusters=8,
         demand_range=[1, 20], opening_cost_range=[700.0, 2000.0],
         seed=9020, capacity_load_balanced=True),
]
INSTANCIAS_AJUSTE = [p["name"] for p in PARAMETROS_AJUSTE]

# Huellas de los archivos de data/ajuste; las tres últimas coinciden con las
# instancias de diagnóstico de la etapa 6.
HUELLAS_AJUSTE = {
    "diag_small_loose": "279c21c07fc39616de491ff1a06626148a1fafeb2c097830c1e23c16754eba17",
    "diag_small_loose_clustered": "c618d1ff53ffd911cae2be282bb5ce4fa8797c5104ba9b115c56b6e5800f4a48",
    "diag_small_asym_depot_binding": "3d13390c7b452fadd6fa9e33b079d2d80a5f01f0f5e8a39530be19ce87ddab9b",
    "diag_small_asym_vehicle_binding": "b3383b11f41feb22196bfa278022790eea738b63d1302b371aaf2c8b5366b748",
    "diag_medium_tight": "9ffd29edc5029924e1b15b47f5d54c4abdabcb91a44ecee3ced764c3e451338b",
}


def preparar_ajuste(carpeta: Path) -> None:
    """Comprueba las instancias de ajuste y genera con el generador oficial las
    que falten. _config_from_entry es la función con que el propio generador
    convierte cada entrada de su configuración en parámetros, así que los
    valores por defecto son los mismos que con su archivo YAML."""
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"Instancias de ajuste en {carpeta}")
    for entrada in PARAMETROS_AJUSTE:
        nombre = entrada["name"]
        ruta = carpeta / f"{nombre}.txt"
        generada = False
        if not (ruta.exists() and huella(ruta) == HUELLAS_AJUSTE[nombre]):
            from smio_clrp.generator import _config_from_entry, generate_instance
            from smio_clrp.io import write_instance
            write_instance(generate_instance(_config_from_entry(entrada), VERSION_GENERADOR), ruta)
            generada = True
        igual = huella(ruta) == HUELLAS_AJUSTE[nombre]
        print(f"  {nombre:<34} {'generada, ' if generada else ''}"
              f"{'huella correcta' if igual else 'HUELLA DISTINTA'}")
        if not igual:
            raise RuntimeError(f"la instancia de ajuste {nombre} no coincide con la esperada")
