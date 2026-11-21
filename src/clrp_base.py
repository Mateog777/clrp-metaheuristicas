# =============================================================================
#  clrp_base.py — ETAPA 1: base común para las cuatro metaheurísticas
#  Problema: CLRP del reto SMIO x Hexaly 2026 (Capacitated Location Routing)
#  Curso: Optimización Heurística — Universidad Nacional de Colombia, 2026-2
#
#  Contenido
#    1. Lectura de instancias y matriz de distancias con el redondeo del reto
#    2. Estructura de solución y función de costo
#    3. Lectura y escritura del formato de solución del reto
#    4. Verificador propio de las 5 restricciones
#    5. Puente al verificador oficial (smio_clrp_verify), si está instalado
#
#  Convención de índices (la misma que usa internamente el verificador oficial)
#    - En los archivos, los depósitos tienen id 1..m y los clientes m+1..m+n.
#    - En el código usamos índices de nodo base 0:  nodo = id - 1
#        depósitos: 0 .. m-1        clientes: m .. m+n-1
#      Así la matriz de distancias D se indexa directamente con los nodos.
#
#  Este archivo es el primer bloque del entregable final (un solo .py/.ipynb);
#  las metaheurísticas de las etapas 3 a 6 se construyen sobre él.
#
#  Uso de IA: código generado con asistencia de Claude (Anthropic, modelo
#  Claude Opus 5.5) a partir de la especificación del reto y del código fuente
#  del verificador oficial; ver la nota sobre uso de IA del informe.
# =============================================================================

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Tolerancia absoluta con la que el verificador oficial compara el costo
# reportado contra el recalculado (SPEC §2.2 y §3.2, chequeo 8).
TOLERANCIA_COSTO = 1e-4


# =============================================================================
# 1. INSTANCIA Y MATRIZ DE DISTANCIAS
# =============================================================================

@dataclass
class Instancia:
    """Datos de una instancia del CLRP, con índices de nodo base 0."""

    nombre: str
    m: int                 # número de depósitos candidatos
    n: int                 # número de clientes
    Q: int                 # capacidad de cada vehículo (idénticos)
    g: float               # costo fijo por cada ruta despachada
    formato: str           # "COORDS" (euclidiana) o "FULL_MATRIX" (matriz dada)
    coords: np.ndarray     # (m+n, 2) coordenadas de todos los nodos
    f: np.ndarray          # (m,)   costo de apertura f_i de cada depósito
    W: np.ndarray          # (m,)   capacidad W_i (demanda máxima) de cada depósito
    V: np.ndarray          # (m,)   máximo de vehículos (rutas) V_i por depósito
    q: np.ndarray          # (m+n,) demanda por nodo; vale 0 en los depósitos
    D: np.ndarray          # (m+n, m+n) costo de cada arista, ya redondeado
    encabezado: dict[str, str] = field(default_factory=dict)  # líneas "# clave=valor"

    @property
    def N(self) -> int:
        """Número total de nodos (depósitos + clientes)."""
        return self.m + self.n

    @property
    def depositos(self) -> range:
        return range(self.m)

    @property
    def clientes(self) -> range:
        return range(self.m, self.m + self.n)

    @property
    def demanda_total(self) -> int:
        return int(self.q.sum())


def distancia_oficial(xa: float, ya: float, xb: float, yb: float) -> float:
    """Costo de una arista exactamente como lo calcula el verificador oficial.

    Se copia su expresión literal: round(math.sqrt(dx*dx + dy*dy), 1).
    El redondeo a un decimal se hace POR ARISTA, antes de sumar (SPEC §1.5).
    Ojo: round() de Python redondea al par en los empates exactos; por eso no
    se reemplaza por otra fórmula "equivalente".
    """
    dx = xa - xb
    dy = ya - yb
    return round(math.sqrt(dx * dx + dy * dy), 1)


def matriz_distancias_coords(coords: np.ndarray) -> np.ndarray:
    """Matriz (N x N) de distancias euclidianas redondeadas a un decimal.

    Paso 1: se calcula la distancia sin redondear de forma vectorizada. Las
            operaciones (resta, dos productos, suma y raíz) son las mismas que
            hace math.sqrt(dx*dx + dy*dy), así que el valor es idéntico bit a bit.
    Paso 2: se redondea con np.round, que es rápido pero no usa exactamente el
            mismo algoritmo que round() de Python.
    Paso 3: los únicos valores donde ambos redondeos podrían diferir son los que
            caen casi en la frontera x.x5; esos pocos se recalculan con la
            fórmula oficial. Así la matriz coincide con el verificador oficial
            sin pagar el costo de un doble bucle en Python.
    """
    x = coords[:, 0]
    y = coords[:, 1]
    dx = x[:, None] - x[None, :]
    dy = y[:, None] - y[None, :]
    crudo = np.sqrt(dx * dx + dy * dy)                      # paso 1
    D = np.round(crudo, 1)                                  # paso 2
    t = crudo * 10.0
    frontera = np.abs((t - np.floor(t)) - 0.5) < 1e-6       # paso 3
    for a, b in zip(*np.nonzero(frontera)):
        D[a, b] = distancia_oficial(float(coords[a, 0]), float(coords[a, 1]),
                                    float(coords[b, 0]), float(coords[b, 1]))
    return D


_CLAVES_ESCALARES = frozenset(
    {"NAME", "CUSTOMERS", "DEPOTS", "VEHICLE_CAPACITY", "ROUTE_FIXED_COST", "DISTANCE_FORMAT"}
)


def _siguiente(it: Iterator[str], contexto: str) -> str:
    """Devuelve la siguiente línea útil o falla con un mensaje claro."""
    try:
        return next(it)
    except StopIteration:
        raise ValueError(f"fin de archivo inesperado: se esperaba {contexto}") from None


def leer_instancia(ruta: str | Path) -> Instancia:
    """Lee un archivo de instancia del reto (SPEC §2.1)."""
    texto = Path(ruta).read_text(encoding="utf-8")

    # Paso 1: quedarse con las líneas útiles. Las que empiezan con '#' son
    # comentarios; si tienen la forma "clave=valor" se guardan en el encabezado.
    encabezado: dict[str, str] = {}
    lineas: list[str] = []
    for cruda in texto.splitlines():
        linea = cruda.strip()
        if not linea:
            continue
        if linea.startswith("#"):
            clave, sep, valor = linea[1:].partition("=")
            if sep:
                encabezado[clave.strip()] = valor.strip()
            continue
        lineas.append(linea)
    it = iter(lineas)

    # Paso 2: parámetros escalares "CLAVE : valor" hasta DEPOT_SECTION.
    esc: dict[str, str] = {}
    for linea in it:
        if linea == "DEPOT_SECTION":
            break
        clave, sep, valor = linea.partition(":")
        clave = clave.strip()
        if not sep or clave not in _CLAVES_ESCALARES:
            raise ValueError(f"línea de encabezado no reconocida: {linea!r}")
        esc[clave] = valor.strip()
    else:
        raise ValueError("falta DEPOT_SECTION")
    faltan = _CLAVES_ESCALARES - esc.keys()
    if faltan:
        raise ValueError(f"faltan parámetros: {sorted(faltan)}")

    m, n = int(esc["DEPOTS"]), int(esc["CUSTOMERS"])
    formato = esc["DISTANCE_FORMAT"]
    if formato not in ("COORDS", "FULL_MATRIX"):
        raise ValueError(f"DISTANCE_FORMAT inválido: {formato!r}")
    N = m + n
    coords = np.zeros((N, 2))
    f = np.zeros(m)
    W = np.zeros(m, dtype=np.int64)
    V = np.zeros(m, dtype=np.int64)
    q = np.zeros(N, dtype=np.int64)

    # Paso 3: depósitos -> "id x y costo_apertura capacidad max_vehiculos".
    for i in range(m):
        p = _siguiente(it, f"fila del depósito {i + 1}").split()
        if len(p) != 6 or int(p[0]) != i + 1:
            raise ValueError(f"fila de depósito inválida (se esperaba id {i + 1}): {p}")
        coords[i] = float(p[1]), float(p[2])
        f[i], W[i], V[i] = float(p[3]), int(p[4]), int(p[5])

    # Paso 4: clientes -> "id x y demanda", con id m+1..m+n.
    if _siguiente(it, "CUSTOMER_SECTION") != "CUSTOMER_SECTION":
        raise ValueError("falta CUSTOMER_SECTION después de los depósitos")
    for j in range(n):
        p = _siguiente(it, f"fila del cliente {m + j + 1}").split()
        if len(p) != 4 or int(p[0]) != m + j + 1:
            raise ValueError(f"fila de cliente inválida (se esperaba id {m + j + 1}): {p}")
        coords[m + j] = float(p[1]), float(p[2])
        q[m + j] = int(p[3])
        if q[m + j] <= 0:
            raise ValueError(f"el cliente {m + j + 1} tiene demanda no positiva")

    # Paso 5: distancias. COORDS -> se calculan con el redondeo oficial.
    # FULL_MATRIX -> se leen tal cual (pueden ser asimétricas) y no se redondean.
    linea = _siguiente(it, "DISTANCE_SECTION o EOF")
    if formato == "FULL_MATRIX":
        if linea != "DISTANCE_SECTION":
            raise ValueError("FULL_MATRIX requiere DISTANCE_SECTION")
        D = np.empty((N, N))
        for a in range(N):
            p = _siguiente(it, f"fila {a} de la matriz").split()
            if len(p) != N:
                raise ValueError(f"la fila {a} de la matriz tiene {len(p)} valores, no {N}")
            D[a] = np.array(p, dtype=np.float64)
        linea = _siguiente(it, "EOF")
    else:
        D = matriz_distancias_coords(coords)
    if linea != "EOF":
        raise ValueError(f"se esperaba EOF y se encontró {linea!r}")

    return Instancia(nombre=esc["NAME"], m=m, n=n, Q=int(esc["VEHICLE_CAPACITY"]),
                     g=float(esc["ROUTE_FIXED_COST"]), formato=formato, coords=coords,
                     f=f, W=W, V=V, q=q, D=D, encabezado=encabezado)


def metricas_instancia(inst: Instancia) -> dict[str, float | int | str]:
    """Métricas básicas para la sección de dataset del informe.

    rho_deposito = demanda total / suma de W_i        (SPEC §4.2)
    rho_vehiculo = demanda total / (suma de V_i * Q)  (SPEC §4.2)
    rutas_min    = cota inferior del número de rutas: ceil(demanda total / Q)
    """
    dem = inst.demanda_total
    return {
        "instancia": inst.nombre, "n": inst.n, "m": inst.m, "Q": inst.Q, "g": inst.g,
        "demanda_total": dem,
        "rho_deposito": dem / int(inst.W.sum()),
        "rho_vehiculo": dem / (int(inst.V.sum()) * inst.Q),
        "rutas_min": math.ceil(dem / inst.Q),
        "f_min": float(inst.f.min()), "f_max": float(inst.f.max()),
    }


# =============================================================================
# 2. ESTRUCTURA DE SOLUCIÓN Y FUNCIÓN DE COSTO
# =============================================================================

def distancia_ruta(inst: Instancia, deposito: int, clientes: Sequence[int]) -> float:
    """dist(R_k): depósito -> c1 -> ... -> cL -> depósito.

    Suma las aristas de D, que ya están redondeadas, sin redondear de nuevo.
    Se respeta el sentido de recorrido (importa si la matriz es asimétrica).
    """
    if not clientes:
        return 0.0
    camino = [deposito, *clientes, deposito]
    return float(inst.D[camino[:-1], camino[1:]].sum())


class Ruta:
    """Una ruta: su depósito, la secuencia de clientes y dos valores guardados.

    'carga' y 'dist' se guardan para no recalcularlos en cada evaluación; las
    metaheurísticas los actualizan con la evaluación incremental (delta).
    """

    __slots__ = ("deposito", "clientes", "carga", "dist")

    def __init__(self, inst: Instancia, deposito: int, clientes: Iterable[int]):
        self.deposito = deposito
        self.clientes = list(clientes)
        self.actualizar(inst)

    def actualizar(self, inst: Instancia) -> None:
        """Recalcula carga y distancia desde cero."""
        self.carga = int(inst.q[self.clientes].sum()) if self.clientes else 0
        self.dist = distancia_ruta(inst, self.deposito, self.clientes)

    def copia(self) -> Ruta:
        nueva = object.__new__(Ruta)
        nueva.deposito, nueva.clientes = self.deposito, self.clientes.copy()
        nueva.carga, nueva.dist = self.carga, self.dist
        return nueva

    def __repr__(self) -> str:
        return f"Ruta(dep={self.deposito}, carga={self.carga}, dist={self.dist:.1f}, {self.clientes})"


class Solucion:
    """Solución del CLRP: por cada depósito, su lista de rutas.

    Un depósito está abierto si tiene al menos una ruta con clientes; así
    y_i se deduce de las rutas y nunca se paga apertura por un depósito vacío
    (el verificador oficial cobra f_i solo a los depósitos que aparecen con
    rutas). Las rutas vacías no cuentan en el costo y no se escriben.
    """

    def __init__(self, inst: Instancia, rutas: dict[int, list[Ruta]] | None = None):
        self.inst = inst
        self.rutas: dict[int, list[Ruta]] = rutas if rutas is not None else {}

    @classmethod
    def desde_listas(cls, inst: Instancia,
                     bloques: Iterable[tuple[int, Sequence[int]]]) -> Solucion:
        """Construye una solución a partir de pares (nodo_depósito, [nodos_cliente])."""
        sol = cls(inst)
        for dep, clientes in bloques:
            sol.agregar_ruta(dep, clientes)
        return sol

    def agregar_ruta(self, deposito: int, clientes: Sequence[int]) -> Ruta:
        ruta = Ruta(self.inst, deposito, clientes)
        self.rutas.setdefault(deposito, []).append(ruta)
        return ruta

    # ---- consultas ---------------------------------------------------------
    def todas_las_rutas(self) -> Iterator[Ruta]:
        for dep in sorted(self.rutas):
            yield from self.rutas[dep]

    def rutas_no_vacias(self) -> Iterator[Ruta]:
        return (r for r in self.todas_las_rutas() if r.clientes)

    def depositos_abiertos(self) -> list[int]:
        return [i for i in sorted(self.rutas) if any(r.clientes for r in self.rutas[i])]

    def num_rutas(self) -> int:
        return sum(1 for _ in self.rutas_no_vacias())

    def carga_depositos(self) -> np.ndarray:
        """Demanda asignada a cada depósito (vector de longitud m)."""
        carga = np.zeros(self.inst.m, dtype=np.int64)
        for r in self.todas_las_rutas():
            carga[r.deposito] += r.carga
        return carga

    def rutas_por_deposito(self) -> np.ndarray:
        """Número de rutas no vacías de cada depósito (vector de longitud m)."""
        cuenta = np.zeros(self.inst.m, dtype=np.int64)
        for r in self.rutas_no_vacias():
            cuenta[r.deposito] += 1
        return cuenta

    # ---- función de costo --------------------------------------------------
    def desglose_costo(self) -> dict[str, float]:
        """Costo = sum f_i y_i  +  g |K|  +  sum dist(R_k)   (SPEC §1.5)."""
        abiertos = self.depositos_abiertos()
        apertura = float(self.inst.f[abiertos].sum()) if abiertos else 0.0
        k = self.num_rutas()
        fijo = self.inst.g * k
        distancia = sum(r.dist for r in self.rutas_no_vacias())
        return {"apertura": apertura, "rutas": k, "fijo_rutas": fijo,
                "distancia": distancia, "total": apertura + fijo + distancia}

    def costo(self) -> float:
        return self.desglose_costo()["total"]

    # ---- utilidades --------------------------------------------------------
    def limpiar(self) -> None:
        """Elimina rutas vacías y depósitos sin rutas."""
        for dep in list(self.rutas):
            self.rutas[dep] = [r for r in self.rutas[dep] if r.clientes]
            if not self.rutas[dep]:
                del self.rutas[dep]

    def copia(self) -> Solucion:
        return Solucion(self.inst, {d: [r.copia() for r in rs] for d, rs in self.rutas.items()})

    def como_ids(self) -> list[tuple[int, list[int]]]:
        """Rutas no vacías como (id_depósito, [ids_cliente]) en numeración de archivo."""
        return [(r.deposito + 1, [c + 1 for c in r.clientes]) for r in self.rutas_no_vacias()]

    def revisar_cache(self) -> list[str]:
        """Compara la carga y distancia guardadas en cada ruta con un recálculo.

        Sirve para depurar la evaluación incremental de los movimientos.
        """
        problemas = []
        for k, r in enumerate(self.todas_las_rutas()):
            carga = int(self.inst.q[r.clientes].sum()) if r.clientes else 0
            dist = distancia_ruta(self.inst, r.deposito, r.clientes)
            if carga != r.carga or abs(dist - r.dist) > 1e-9:
                problemas.append(f"ruta #{k}: guardado ({r.carga}, {r.dist}) vs real ({carga}, {dist})")
        return problemas


# =============================================================================
# 3. LECTURA Y ESCRITURA DEL FORMATO DE SOLUCIÓN (SPEC §2.2)
# =============================================================================

@dataclass
class SolucionLeida:
    """Contenido de un archivo de solución, sin interpretar (ids de archivo)."""

    instancia: str | None
    costo_reportado: float | None
    depositos_declarados: int | None
    rutas_declaradas: int | None
    rutas: list[tuple[int, list[int]]]   # (id_depósito, [ids_cliente]) en orden de aparición

    def a_solucion(self, inst: Instancia) -> Solucion:
        """Convierte a Solucion (índices base 0). Verificar antes si hay dudas."""
        for dep, clientes in self.rutas:
            if not 1 <= dep <= inst.m or any(not inst.m < c <= inst.N for c in clientes):
                raise ValueError(f"ids fuera de rango en la ruta del depósito {dep}")
        return Solucion.desde_listas(inst, ((d - 1, [c - 1 for c in cl]) for d, cl in self.rutas))


def leer_solucion(ruta: str | Path) -> SolucionLeida:
    """Lee un archivo de solución del reto. Acepta sangría delante de ROUTE."""
    instancia = costo = dep_decl = rut_decl = None
    rutas: list[tuple[int, list[int]]] = []
    deposito_actual: int | None = None
    vio_eof = False
    for num, cruda in enumerate(Path(ruta).read_text(encoding="utf-8").splitlines(), start=1):
        linea = cruda.strip()
        if not linea:
            continue
        if linea.startswith("#"):                       # comentario "# clave=valor"
            clave, _, valor = linea[1:].partition("=")
            if clave.strip() == "instance":
                instancia = valor.strip()
            continue
        if linea == "EOF":
            vio_eof = True
            break
        if linea.startswith("DEPOT "):                  # inicio de un bloque de depósito
            deposito_actual = int(linea.split()[1])
            continue
        clave, sep, valor = linea.partition(":")
        clave = clave.strip()
        if not sep:
            raise ValueError(f"línea {num}: se esperaba 'CLAVE : valor', llegó {linea!r}")
        if clave == "COST":
            costo = float(valor)
        elif clave == "DEPOTS_OPENED":
            dep_decl = int(valor)
        elif clave == "ROUTES":
            rut_decl = int(valor)
        elif clave == "ROUTE":
            if deposito_actual is None:
                raise ValueError(f"línea {num}: ROUTE antes de cualquier DEPOT")
            # Una ruta vacía se conserva para que el verificador la reporte.
            rutas.append((deposito_actual, [int(t) for t in valor.split()]))
        else:
            raise ValueError(f"línea {num}: clave desconocida {clave!r}")
    if not vio_eof:
        raise ValueError("falta la línea EOF")
    return SolucionLeida(instancia, costo, dep_decl, rut_decl, rutas)


def escribir_bloques(ruta: str | Path, nombre_instancia: str,
                     rutas_ids: Sequence[tuple[int, Sequence[int]]], costo: float,
                     etiqueta: str | None = None) -> None:
    """Escritura de bajo nivel: escribe las rutas tal como se le entregan.

    Agrupa las rutas por depósito (en orden de primera aparición) y produce el
    formato que acepta el verificador oficial: "DEPOT i" sin sangría y
    "ROUTE : ..." con sangría opcional. COST va con 4 decimales; como el costo
    real es múltiplo de 0.01, no se pierde precisión.
    """
    grupos: dict[int, list[Sequence[int]]] = {}
    for dep, clientes in rutas_ids:
        grupos.setdefault(dep, []).append(clientes)
    lineas = [f"# instance={nombre_instancia}"]
    if etiqueta:
        lineas.append(f"# generator_version={etiqueta}")
    lineas += [f"COST : {costo:.4f}", f"DEPOTS_OPENED : {len(grupos)}",
               f"ROUTES : {len(rutas_ids)}"]
    for dep, lista in grupos.items():
        lineas.append(f"DEPOT {dep}")
        lineas += [("  ROUTE : " + " ".join(map(str, cl))).rstrip() for cl in lista]
    lineas.append("EOF")
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8", newline="\n") as fh:   # UTF-8 sin BOM, fin LF
        fh.write("\n".join(lineas) + "\n")


def escribir_solucion(sol: Solucion, ruta: str | Path, etiqueta: str | None = None) -> float:
    """Escribe una Solucion en el formato del reto y devuelve el costo escrito.

    Omite rutas vacías y depósitos sin rutas (SPEC §2.2). Los depósitos se
    escriben en orden creciente.
    """
    costo = sol.costo()
    escribir_bloques(ruta, sol.inst.nombre, sol.como_ids(), costo, etiqueta)
    return costo


# =============================================================================
# 4. VERIFICADOR PROPIO DE LAS 5 RESTRICCIONES
# =============================================================================
#  Es independiente de las metaheurísticas: recibe las rutas en ids de archivo
#  y recalcula todo desde los datos originales (coordenadas y demandas), sin
#  usar la matriz D ni la carga o distancia guardadas en las rutas. Si D o la
#  evaluación incremental tuvieran un error, este verificador lo detectaría.
#
#  Restricciones del modelo (SPEC §1.4) y códigos de error:
#    R1 Servicio      cada cliente en exactamente una ruta
#                     -> cliente_invalido, cliente_repetido, cliente_faltante
#    R2 Asignación    cada ruta sale y vuelve a un único depósito abierto.
#                     El formato ya impone que la ruta empiece y termine en el
#                     depósito de su bloque, así que basta validar ese depósito
#                     -> deposito_invalido (y ruta_vacia: una ruta sin clientes
#                        no es una ruta válida, SPEC §2.2)
#    R3 Capacidad del vehículo   demanda de la ruta <= Q   -> capacidad_vehiculo
#    R4 Capacidad del depósito   demanda del depósito <= W_i -> capacidad_deposito
#    R5 Límite de vehículos      rutas del depósito <= V_i -> limite_vehiculos
#    Además: costo reportado = costo recalculado (tol. 1e-4) -> costo
# =============================================================================

@dataclass
class ResultadoVerificacion:
    factible: bool
    costo_reportado: float | None
    costo_recalculado: float
    errores: list[tuple[str, str]] = field(default_factory=list)  # (código, mensaje)

    @property
    def codigos(self) -> set[str]:
        return {c for c, _ in self.errores}

    def resumen(self) -> str:
        if self.factible:
            return f"FACTIBLE  costo={self.costo_recalculado:.4f}"
        detalle = "\n".join(f"  - [{c}] {msg}" for c, msg in self.errores)
        return f"INFACTIBLE  costo recalculado={self.costo_recalculado:.4f}\n{detalle}"


def _arista_desde_cero(inst: Instancia, xy: list[list[float]], a: int, b: int) -> float:
    """Costo de la arista a->b recalculado desde los datos de entrada."""
    if not (0 <= a < inst.N and 0 <= b < inst.N):
        return 0.0                       # id fuera de rango: ya se reportó como error
    if inst.formato == "FULL_MATRIX":
        return float(inst.D[a, b])       # en este formato la matriz ES el dato de entrada
    return distancia_oficial(xy[a][0], xy[a][1], xy[b][0], xy[b][1])


def costo_desde_cero(inst: Instancia, rutas_ids: Sequence[tuple[int, Sequence[int]]]) -> float:
    """Objetivo del reto recalculado desde cero para rutas en ids de archivo."""
    xy = inst.coords.tolist()
    validas = [(d, cl) for d, cl in rutas_ids if cl]
    abiertos = {d for d, _ in validas if 1 <= d <= inst.m}
    total = sum(float(inst.f[d - 1]) for d in abiertos)          # sum f_i y_i
    total += inst.g * len(validas)                                # g |K|
    for dep, clientes in validas:                                 # sum dist(R_k)
        camino = [dep - 1, *(c - 1 for c in clientes), dep - 1]
        total += sum(_arista_desde_cero(inst, xy, a, b) for a, b in zip(camino, camino[1:]))
    return total


def verificar(inst: Instancia, rutas_ids: Sequence[tuple[int, Sequence[int]]],
              costo_reportado: float | None = None) -> ResultadoVerificacion:
    """Verifica las 5 restricciones y, si se da, el costo reportado.

    Acumula todos los errores (no se detiene en el primero), como el oficial.
    """
    m, n = inst.m, inst.n
    errores: list[tuple[str, str]] = []

    # Rutas vacías (SPEC §2.2): una ruta sin clientes es infactible.
    for k, (dep, cl) in enumerate(rutas_ids):
        if not cl:
            errores.append(("ruta_vacia", f"la ruta #{k} del depósito {dep} no tiene clientes"))

    # R2. Cada ruta pertenece a un depósito con id válido 1..m.
    for k, (dep, _) in enumerate(rutas_ids):
        if not 1 <= dep <= m:
            errores.append(("deposito_invalido", f"la ruta #{k} usa el depósito {dep} (válidos 1..{m})"))

    # R1. Cada cliente m+1..m+n aparece exactamente una vez.
    visitas = Counter(c for _, cl in rutas_ids for c in cl)
    fuera = sorted(c for c in visitas if not m < c <= m + n)
    repetidos = sorted(c for c, k in visitas.items() if k > 1)
    faltantes = [c for c in range(m + 1, m + n + 1) if c not in visitas]
    if fuera:
        errores.append(("cliente_invalido", f"ids que no son clientes ({m + 1}..{m + n}): {fuera}"))
    if repetidos:
        errores.append(("cliente_repetido", f"clientes visitados más de una vez: {repetidos}"))
    if faltantes:
        errores.append(("cliente_faltante", f"clientes sin visitar: {faltantes}"))

    # Carga de cada ruta, recalculada con las demandas originales.
    def demanda(c: int) -> int:
        return int(inst.q[c - 1]) if m < c <= m + n else 0
    cargas = [sum(demanda(c) for c in cl) for _, cl in rutas_ids]

    # R3. Capacidad del vehículo.
    for k, ((dep, _), carga) in enumerate(zip(rutas_ids, cargas)):
        if carga > inst.Q:
            errores.append(("capacidad_vehiculo",
                            f"la ruta #{k} (depósito {dep}) lleva {carga} > Q={inst.Q}"))

    # Agregados por depósito: demanda asignada y número de rutas.
    carga_dep: Counter[int] = Counter()
    rutas_dep: Counter[int] = Counter()
    for (dep, _), carga in zip(rutas_ids, cargas):
        carga_dep[dep] += carga
        rutas_dep[dep] += 1

    # R4. Capacidad del depósito.
    for dep in sorted(carga_dep):
        if 1 <= dep <= m and carga_dep[dep] > inst.W[dep - 1]:
            errores.append(("capacidad_deposito",
                            f"el depósito {dep} atiende {carga_dep[dep]} > W={inst.W[dep - 1]}"))

    # R5. Límite de vehículos (rutas) por depósito.
    for dep in sorted(rutas_dep):
        if 1 <= dep <= m and rutas_dep[dep] > inst.V[dep - 1]:
            errores.append(("limite_vehiculos",
                            f"el depósito {dep} tiene {rutas_dep[dep]} rutas > V={inst.V[dep - 1]}"))

    # Costo: recalculado desde cero y comparado con el reportado.
    costo = costo_desde_cero(inst, rutas_ids)
    if costo_reportado is not None and abs(costo - costo_reportado) > TOLERANCIA_COSTO:
        errores.append(("costo", f"reportado {costo_reportado:.4f} vs recalculado {costo:.4f} "
                                 f"(diferencia {abs(costo - costo_reportado):.6g})"))

    return ResultadoVerificacion(not errores, costo_reportado, costo, errores)


def verificar_solucion(sol: Solucion) -> ResultadoVerificacion:
    """Verifica un objeto Solucion contra el costo que él mismo cree tener.

    Además de las 5 restricciones, detecta si la carga o distancia guardadas
    en las rutas (actualizadas por los deltas) se desviaron del valor real.
    Las rutas vacías se reportan como error para no ocultar fallas al limpiar.
    """
    rutas_ids = [(r.deposito + 1, [c + 1 for c in r.clientes]) for r in sol.todas_las_rutas()]
    return verificar(sol.inst, rutas_ids, costo_reportado=sol.costo())


def verificar_archivo(inst: Instancia, ruta_solucion: str | Path) -> ResultadoVerificacion:
    """Lee un archivo de solución y lo verifica, incluido su encabezado."""
    try:
        leida = leer_solucion(ruta_solucion)
    except (OSError, ValueError) as exc:
        return ResultadoVerificacion(False, None, 0.0, [("formato", str(exc))])
    res = verificar(inst, leida.rutas, leida.costo_reportado)
    if leida.costo_reportado is None:
        res.errores.append(("formato", "falta la línea COST"))
    if leida.rutas_declaradas is not None and leida.rutas_declaradas != len(leida.rutas):
        res.errores.append(("formato", f"ROUTES={leida.rutas_declaradas} pero hay {len(leida.rutas)}"))
    abiertos = len({d for d, _ in leida.rutas})
    if leida.depositos_declarados is not None and leida.depositos_declarados != abiertos:
        res.errores.append(("formato", f"DEPOTS_OPENED={leida.depositos_declarados} pero hay {abiertos}"))
    res.factible = not res.errores
    return res


# =============================================================================
# 5. PUENTE AL VERIFICADOR OFICIAL
# =============================================================================

def verificar_oficial(ruta_instancia: str | Path, ruta_solucion: str | Path):
    """Ejecuta el verificador oficial del reto si el paquete está instalado.

    Repositorio: github.com/eduardosalaz/smio_hexaly_challenge_26_generator
    Devuelve su VerificationResult (feasible, reported_cost, recomputed_cost,
    errors) o None si smio_clrp_verify no está disponible.
    """
    try:
        from smio_clrp_verify import verify
    except ImportError:
        return None
    return verify(ruta_instancia, ruta_solucion)
