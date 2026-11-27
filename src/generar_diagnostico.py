# =============================================================================
#  generar_diagnostico.py — Instancias de diagnóstico de la etapa 6 (VNS03)
#
#  Genera las cuatro instancias de diagnóstico con el generador del reto (el
#  paquete smio_clrp del repositorio del autor, el mismo del reto). Son
#  «hermanas» de las familias ajustadas de las instancias de práctica: los
#  mismos parámetros que usaron los organizadores para cada familia
#  (configs/mock-2026.yaml del repositorio) y semillas nuevas. No forman parte
#  del experimento final ni tienen solución de Hexaly.
#
#  Motivo: las dos instancias de desarrollo del plan son holgadas; las de
#  diseño deben cubrir un rango amplio de dificultad y estar separadas de las
#  de prueba [HB 2003, cap. 2, §7.4, p. 51; Talbi, pp. 59-60]. El plan indica
#  generar instancias nuevas con el generador oficial si hacen falta.
#
#  Los parámetros se escriben aquí en Python y se pasan directamente al
#  generador, así que no hace falta un archivo YAML ni la biblioteca pyyaml.
#  Para instancias con coordenadas (COORDS) el generador solo usa NumPy.
#
#  Cada archivo generado se compara con su huella SHA-256 esperada (la de las
#  instancias generadas en el entorno de Claude): si coinciden, tu equipo
#  generó exactamente las mismas instancias. Si un archivo ya existe y su
#  huella coincide, no se vuelve a generar.
#
#  Uso (desde la raíz del proyecto):
#    python src/generar_diagnostico.py                  (escribe en data/diagnostico)
#    python src/generar_diagnostico.py --salida otra/carpeta
#  Código de salida 1 si alguna instancia no se pudo generar o su huella no
#  coincide.
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

VERSION_GENERADOR = "0.1.0"          # la misma de configs/mock-2026.yaml

# Parámetros de cada instancia: los de su familia en configs/mock-2026.yaml,
# con una semilla nueva. Las semillas 9006 y 9010 las rechazó el filtro de
# factibilidad del generador (V_i y W_i insuficientes); por eso se usan la
# 9016 y la 9020.
DIAGNOSTICO = [
    dict(name="diag_small_tight",                   # hermana de mock_small_tight (semilla 7004)
         n=360, m=15, vehicle_capacity=55, route_fixed_cost=26.0,
         rho_depot_target=0.87, rho_vehicle_target=0.97,
         spatial="uniform", depot_positioning="grid", demand="uniform",
         demand_range=[1, 20], opening_cost_range=[500.0, 1500.0],
         seed=9004, capacity_load_balanced=True),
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

# Huellas SHA-256 esperadas (archivos generados en el entorno de Claude).
HUELLAS = {
    "diag_small_tight": "c96d0605f1c8a20295feab456db1dc107589d4b3db841818c3f9be40219b0d97",
    "diag_small_asym_depot_binding": "3d13390c7b452fadd6fa9e33b079d2d80a5f01f0f5e8a39530be19ce87ddab9b",
    "diag_small_asym_vehicle_binding": "b3383b11f41feb22196bfa278022790eea738b63d1302b371aaf2c8b5366b748",
    "diag_medium_tight": "9ffd29edc5029924e1b15b47f5d54c4abdabcb91a44ecee3ced764c3e451338b",
}


def huella(ruta: Path) -> str:
    """SHA-256 del archivo, con los finales de línea normalizados a LF."""
    return hashlib.sha256(ruta.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description="Genera las instancias de diagnóstico (etapa 6)")
    ap.add_argument("--salida", type=Path, default=Path("data/diagnostico"))
    args = ap.parse_args()

    # Paso 1: cargar el generador del reto (paquete smio_clrp del repositorio
    # del autor). _config_from_entry es la función con que el propio generador
    # convierte cada entrada de su configuración en parámetros; usarla
    # garantiza los mismos valores por defecto que con su archivo YAML.
    try:
        from smio_clrp.generator import _config_from_entry, generate_instance
        from smio_clrp.io import write_instance
        from smio_clrp.screen import ScreenRejection
    except ImportError as exc:
        sys.exit(f"No se encontró el generador del reto (paquete smio_clrp): {exc}\n"
                 "Usa el mismo entorno de Python con el que corre el verificador oficial.")

    args.salida.mkdir(parents=True, exist_ok=True)
    fallos = 0
    for entrada in DIAGNOSTICO:
        nombre = entrada["name"]
        ruta = args.salida / f"{nombre}.txt"
        # Paso 2: si ya existe y es idéntica, no se regenera.
        if ruta.exists() and huella(ruta) == HUELLAS[nombre]:
            print(f"{nombre}: ya existe, idéntica a la del entorno de Claude")
            continue
        # Paso 3: generar con el generador del reto y escribir el archivo.
        try:
            instancia = generate_instance(_config_from_entry(entrada), VERSION_GENERADOR)
        except ScreenRejection as exc:
            print(f"{nombre}: RECHAZADA por el filtro del generador: {exc}")
            fallos += 1
            continue
        write_instance(instancia, ruta)
        # Paso 4: comparar la huella con la esperada.
        igual = huella(ruta) == HUELLAS[nombre]
        print(f"{nombre}: generada en {ruta} -> {'idéntica' if igual else 'DISTINTA'} a la del entorno de Claude")
        fallos += not igual
    print("Instancias de diagnóstico: " + ("OK" if not fallos else f"{fallos} con problemas"))
    sys.exit(1 if fallos else 0)


if __name__ == "__main__":
    main()
