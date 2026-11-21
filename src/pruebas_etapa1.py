# =============================================================================
#  pruebas_etapa1.py — Validación de la base común (etapa 1 del plan)
#
#  Qué comprueba, instancia por instancia:
#    A. Lectura: la instancia se lee y la matriz D coincide, entrada por
#       entrada, con la fórmula del verificador oficial.
#    B. Costo: el costo de la solución de Hexaly calculado con Solucion.costo()
#       coincide con el COST publicado (tolerancia 1e-4).
#    C. Verificadores: el propio y el oficial aceptan la solución de Hexaly.
#    D. Escritura: la solución reescrita con escribir_solucion() se relee igual
#       y el verificador oficial la acepta.
#    E. Soluciones dañadas: 9 variantes infactibles a propósito; el verificador
#       propio debe detectar el error esperado y el oficial debe rechazarlas.
#
#  Salidas (en --salida): costos_hexaly.csv, metricas_dataset.csv,
#  tabla_dataset.tex (lista para el informe LNCS) y las soluciones escritas.
#
#  Uso:
#    python pruebas_etapa1.py --instancias data/instances --hexaly data/hexaly \
#                             --salida results/etapa1
#
#  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
# =============================================================================

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from clrp_base import (
    TOLERANCIA_COSTO, Instancia, distancia_oficial, escribir_bloques, escribir_solucion,
    leer_instancia, leer_solucion, metricas_instancia, verificar, verificar_oficial,
    verificar_solucion,
)


def buscar_solucion_hexaly(carpeta: Path, nombre: str) -> Path | None:
    """Empareja la instancia con su solución de Hexaly, tolerando varios nombres."""
    for patron in (f"{nombre}.sol.txt", f"{nombre}_sol.txt", f"{nombre}.sol", f"{nombre}.txt"):
        candidato = carpeta / patron
        if candidato.exists():
            return candidato
    return None


# -----------------------------------------------------------------------------
# A. Lectura y matriz de distancias
# -----------------------------------------------------------------------------
def prueba_lectura(inst: Instancia) -> list[str]:
    fallos = []
    if inst.D.shape != (inst.N, inst.N):
        fallos.append(f"D tiene forma {inst.D.shape}")
    if any(inst.D[i, i] != 0 for i in range(inst.N)):
        fallos.append("la diagonal de D no es cero")
    if inst.formato == "COORDS":
        if not (inst.D == inst.D.T).all():
            fallos.append("D no es simétrica")
        # Comparación exhaustiva contra la fórmula oficial, entrada por entrada.
        xy = inst.coords.tolist()
        distintas = sum(
            1 for a in range(inst.N) for b in range(a + 1, inst.N)
            if inst.D[a, b] != distancia_oficial(xy[a][0], xy[a][1], xy[b][0], xy[b][1])
        )
        if distintas:
            fallos.append(f"{distintas} entradas de D difieren de la fórmula oficial")
    return fallos


# -----------------------------------------------------------------------------
# E. Generador de soluciones dañadas a propósito
# -----------------------------------------------------------------------------
def soluciones_danadas(inst: Instancia, rutas):
    """Devuelve (código_esperado, descripción, rutas_dañadas). Cada variante
    rompe una sola restricción a partir de la solución factible 'rutas'."""
    def copia():
        return [(d, list(cl)) for d, cl in rutas]

    def carga(cl):
        return sum(int(inst.q[c - 1]) for c in cl)

    variantes = []

    # R1: un cliente repetido. Se copia el cliente de menor demanda en otra
    # ruta con holgura, para no romper además la capacidad del vehículo.
    r = copia()
    origen, c = min(((i, c) for i, (_, cl) in enumerate(r) for c in cl),
                    key=lambda t: inst.q[t[1] - 1])
    k = next((i for i in range(len(r))
              if i != origen and carga(r[i][1]) + carga([c]) <= inst.Q), (origen + 1) % len(r))
    r[k][1].append(c)
    variantes.append(("cliente_repetido", "cliente duplicado en otra ruta", r))

    # R1: un cliente faltante (se quita el último de una ruta con >= 2 clientes).
    r = copia()
    k = next(i for i, (_, cl) in enumerate(r) if len(cl) >= 2)
    r[k][1].pop()
    variantes.append(("cliente_faltante", "cliente eliminado", r))

    # R1: id de cliente inexistente.
    r = copia()
    r[0][1][0] = inst.N + 1
    variantes.append(("cliente_invalido", f"id {inst.N + 1} en lugar de un cliente", r))

    # R2: depósito inexistente.
    r = copia()
    r[0] = (inst.N + 1, r[0][1])
    variantes.append(("deposito_invalido", f"ruta asignada al depósito {inst.N + 1}", r))

    # R2 / formato: ruta vacía.
    r = copia()
    r.append((r[0][0], []))
    variantes.append(("ruta_vacia", "ruta sin clientes", r))

    # R3: ruta sobrecargada (se le pasan clientes de otras rutas hasta superar Q).
    r = copia()
    k = 1
    while carga(r[0][1]) <= inst.Q and k < len(r):
        if r[k][1]:
            r[0][1].append(r[k][1].pop())
        else:
            k += 1
    r = [x for x in r if x[1]]
    variantes.append(("capacidad_vehiculo", "ruta con demanda > Q", r))

    # R4: depósito excedido (se le pasan rutas completas de otros depósitos).
    r = copia()
    destino = r[0][0]
    carga_dest = sum(carga(cl) for d, cl in r if d == destino)
    for i, (d, cl) in enumerate(r):
        if carga_dest > inst.W[destino - 1]:
            break
        if d != destino:
            r[i] = (destino, cl)
            carga_dest += carga(cl)
    if carga_dest > inst.W[destino - 1]:
        variantes.append(("capacidad_deposito", f"depósito {destino} con demanda > W", r))

    # R5: demasiadas rutas en un depósito (se parten sus rutas en rutas unitarias).
    r = copia()
    destino = r[0][0]
    nuevas, resto = [], []
    for d, cl in r:
        (nuevas if d == destino else resto).append((d, cl))
    unitarias = [(destino, [c]) for _, cl in nuevas for c in cl]
    if len(unitarias) > inst.V[destino - 1]:
        variantes.append(("limite_vehiculos", f"depósito {destino} con más de V rutas",
                          resto + unitarias))

    # Costo: solución intacta con COST alterado en 0.01.
    variantes.append(("costo", "COST reportado + 0.01", copia()))
    return variantes


def prueba_danadas(inst: Instancia, ruta_inst: Path, rutas, costo_ok: float,
                   carpeta: Path) -> list[str]:
    fallos = []
    for codigo, desc, r in soluciones_danadas(inst, rutas):
        # Se reporta el costo recalculado de la variante, para que el único
        # error presente sea la restricción rota (salvo en la variante 'costo').
        costo = costo_ok + 0.01 if codigo == "costo" else verificar(inst, r).costo_recalculado
        propio = verificar(inst, r, costo)
        if propio.factible or codigo not in propio.codigos:
            fallos.append(f"{codigo}: el verificador propio no lo detectó ({propio.codigos})")
        archivo = carpeta / "danadas" / f"{inst.nombre}__{codigo}.sol.txt"
        escribir_bloques(archivo, inst.nombre, r, costo)
        oficial = verificar_oficial(ruta_inst, archivo)
        if oficial is not None and oficial.feasible:
            fallos.append(f"{codigo}: el verificador oficial la aceptó")
    return fallos


# -----------------------------------------------------------------------------
# Tabla LaTeX del dataset (formato LNCS: título arriba, \hline)
# -----------------------------------------------------------------------------
def tabla_latex(filas: list[dict]) -> str:
    cuerpo = []
    for f in filas:
        nombre = f["instancia"].removeprefix("mock_").replace("_", r"\_")
        hexaly = f"{f['costo_hexaly']:.2f}" if f.get("costo_hexaly") is not None else "--"
        cuerpo.append(f"{nombre} & {f['n']} & {f['m']} & {f['Q']} & {f['g']:.0f} & "
                      f"{f['rho_deposito']:.2f} & {f['rho_vehiculo']:.2f} & "
                      f"{f['rutas_min']} & {hexaly} \\\\")
    return "\n".join([
        r"\begin{table}",
        r"\caption{Instancias de práctica del reto SMIO $\times$ Hexaly 2026. "
        r"$\rho_{dep}=\sum q_j/\sum W_i$, $\rho_{veh}=\sum q_j/(Q\sum V_i)$, "
        r"$K_{min}=\lceil \sum q_j / Q \rceil$.}",
        r"\label{tab:dataset}",
        r"\centering\small",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\hline",
        r"Instancia & $n$ & $m$ & $Q$ & $g$ & $\rho_{dep}$ & $\rho_{veh}$ & $K_{min}$ & Hexaly \\",
        r"\hline",
        *cuerpo,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
    ]) + "\n"


# -----------------------------------------------------------------------------
# Programa principal
# -----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Pruebas de la etapa 1 (base común del CLRP)")
    ap.add_argument("--instancias", type=Path, default=Path("data/instances"))
    ap.add_argument("--hexaly", type=Path, default=Path("data/hexaly"))
    ap.add_argument("--salida", type=Path, default=Path("results/etapa1"))
    args = ap.parse_args()
    args.salida.mkdir(parents=True, exist_ok=True)

    archivos = sorted(args.instancias.glob("*.txt"))
    if not archivos:
        raise SystemExit(f"No hay instancias .txt en {args.instancias}")
    if verificar_oficial(archivos[0], archivos[0]) is None:
        print("AVISO: smio_clrp_verify no está instalado; se omiten los chequeos oficiales.\n")

    filas_costo, filas_dataset = [], []
    leidas = con_hexaly = costo_ok = verif_ok = danadas_ok = escritura_ok = 0

    for ruta_inst in archivos:
        t0 = time.perf_counter()
        inst = leer_instancia(ruta_inst)
        fallos = prueba_lectura(inst)
        leidas += not fallos
        met = metricas_instancia(inst)
        print(f"\n=== {inst.nombre}  (n={inst.n}, m={inst.m}, lectura {time.perf_counter() - t0:.2f} s)")
        print("  A. lectura:", "OK" if not fallos else fallos)

        ruta_hex = buscar_solucion_hexaly(args.hexaly, inst.nombre)
        met["costo_hexaly"] = None
        if ruta_hex is None:
            print("  (sin solución de Hexaly: se omiten B a E)")
            filas_dataset.append(met)
            continue
        con_hexaly += 1

        # B. Costo de Hexaly con nuestra función de costo.
        leida = leer_solucion(ruta_hex)
        sol = leida.a_solucion(inst)
        desg = sol.desglose_costo()
        dif = abs(desg["total"] - leida.costo_reportado)
        costo_ok += dif <= TOLERANCIA_COSTO
        met["costo_hexaly"] = leida.costo_reportado
        filas_dataset.append(met)
        print(f"  B. costo: nuestro {desg['total']:.4f} | Hexaly {leida.costo_reportado:.4f} "
              f"| diferencia {dif:.2e}  -> {'OK' if dif <= TOLERANCIA_COSTO else 'FALLA'}")
        print(f"     desglose: apertura {desg['apertura']:.2f} + {desg['rutas']} rutas x g "
              f"= {desg['fijo_rutas']:.2f} + distancia {desg['distancia']:.1f}")

        # C. Verificadores sobre la solución de Hexaly.
        propio = verificar(inst, leida.rutas, leida.costo_reportado)
        interno = verificar_solucion(sol)
        oficial = verificar_oficial(ruta_inst, ruta_hex)
        ok_c = propio.factible and interno.factible and (oficial is None or oficial.feasible)
        verif_ok += ok_c
        print(f"  C. verificador propio: {propio.factible} | sobre Solucion: {interno.factible} "
              f"| oficial: {None if oficial is None else oficial.feasible}")

        # D. Escritura, relectura y verificador oficial sobre nuestro archivo.
        ruta_out = args.salida / f"{inst.nombre}_reescrita.sol.txt"
        escribir_solucion(sol, ruta_out, etiqueta="UNAL-OH-2026-2 etapa1")
        releida = leer_solucion(ruta_out)
        igual = sorted((d, tuple(c)) for d, c in releida.rutas) == \
            sorted((d, tuple(c)) for d, c in leida.rutas)
        of_out = verificar_oficial(ruta_inst, ruta_out)
        ok_d = igual and (of_out is None or of_out.feasible)
        escritura_ok += ok_d
        print(f"  D. escritura: relectura idéntica {igual} | oficial "
              f"{None if of_out is None else of_out.feasible}")

        # E. Soluciones dañadas.
        fallos_e = prueba_danadas(inst, ruta_inst, leida.rutas, leida.costo_reportado, args.salida)
        danadas_ok += not fallos_e
        print("  E. dañadas:", "las 9 variantes fueron rechazadas" if not fallos_e else fallos_e)

        filas_costo.append({
            "instancia": inst.nombre, "n": inst.n, "m": inst.m,
            "costo_hexaly": f"{leida.costo_reportado:.4f}", "costo_nuestro": f"{desg['total']:.4f}",
            "diferencia": f"{dif:.2e}", "depositos_abiertos": len(sol.depositos_abiertos()),
            "rutas": desg["rutas"], "verif_propio": propio.factible,
            "verif_oficial": None if oficial is None else oficial.feasible,
        })

    # Archivos de salida.
    if filas_costo:
        with open(args.salida / "costos_hexaly.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(filas_costo[0]))
            w.writeheader()
            w.writerows(filas_costo)
    with open(args.salida / "metricas_dataset.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas_dataset[0]))
        w.writeheader()
        w.writerows(filas_dataset)
    (args.salida / "tabla_dataset.tex").write_text(tabla_latex(filas_dataset), encoding="utf-8")

    # Resumen frente a la checklist de la etapa 1.
    total = len(archivos)
    print("\n" + "=" * 70 + "\nCHECKLIST ETAPA 1")
    print(f"  [{'x' if leidas == total else ' '}] Lectura de instancias: {leidas}/{total}")
    print(f"  [{'x' if con_hexaly and costo_ok == con_hexaly == total else ' '}] "
          f"Costo = Hexaly: {costo_ok}/{con_hexaly} soluciones encontradas ({total} instancias)")
    print(f"  [{'x' if con_hexaly and verif_ok == danadas_ok == con_hexaly == total else ' '}] "
          f"Verificador acepta Hexaly: {verif_ok}/{con_hexaly} | rechaza dañadas: {danadas_ok}/{con_hexaly}")
    print("  [ ] Delta = recálculo en 1.000 movimientos: pendiente (pasos 5, 7 y 8)")
    print(f"  [{'x' if con_hexaly and escritura_ok == con_hexaly == total else ' '}] "
          f"Escritura aceptada por el oficial: {escritura_ok}/{con_hexaly}")
    print(f"\nResultados en {args.salida.resolve()}")


if __name__ == "__main__":
    main()
