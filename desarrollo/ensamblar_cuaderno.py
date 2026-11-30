# =============================================================================
#  ensamblar_cuaderno.py — arma CLRP_metaheuristicas.ipynb a partir de src/
#  (etapa 6B, E14). Herramienta de desarrollo: NO forma parte del entregable.
#
#  Qué hace, módulo por módulo, sin cambiar la lógica:
#    1. quita los imports entre módulos, `from __future__` y `__all__`
#       (los imports estándar se juntan en una sola celda);
#    2. aplica los parches declarados en PARCHES: quitan los comparadores de
#       desarrollo (E03) y actualizan los comentarios que los mencionaban;
#       cada parche debe encontrar su texto exactamente una vez;
#    3. renombra los nombres repetidos entre módulos (RENOMBRES), porque el
#       cuaderno tiene un solo espacio de nombres y Numba fija las funciones
#       globales al compilar (dos `_valor` distintos se pisarían);
#    4. quita las definiciones que nada alcanza desde lo que usa el cuaderno
#       (envoltorios heredados, comparadores sueltos);
#    5. parte cada módulo en celdas por sus separadores de sección.
#  La equivalencia (misma semilla y mismas iteraciones -> mismo costo y misma
#  traza que los módulos) la comprueba desarrollo/equivalencia.py.
#
#  Además inserta en el bucle de cada metaheurística la llamada al observador
#  (visor y medidor de avance, E10 y E16), que solo lee el estado.
#
#  Uso (desde la raíz del repositorio):  python desarrollo/ensamblar_cuaderno.py
# =============================================================================

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import nbformat as nbf

RAIZ = Path(__file__).resolve().parents[1]                # raíz del repositorio
SRC = RAIZ / "desarrollo" / "modulos"                    # módulos de las etapas 1 a 6 (referencia)
SALIDA = RAIZ / "CLRP_metaheuristicas.ipynb"
TEXTOS = RAIZ / "desarrollo" / "textos"                  # celdas de texto y de código nuevas

# Orden de los módulos en el cuaderno (todos se analizan para la alcanzabilidad).
MODULOS = ["clrp_base", "clrp_estado", "clrp_movimientos", "clrp_decodificadores",
           "clrp_constructiva", "clrp_vnd", "clrp_decodificador_ag", "clrp_genetico",
           "clrp_aco", "clrp_tabu", "clrp_vns"]

# Lo que usa el cuaderno (secciones 2 y 10-14); todo lo que estas raíces no
# alcanzan se quita.
RAICES = {
    "clrp_base": ["leer_instancia", "escribir_solucion", "leer_solucion", "verificar_solucion",
                  "verificar_oficial", "metricas_instancia", "Instancia", "Solucion"],
    "clrp_estado": ["listas_vecinos", "Estado"],
    # Los delta_* de 2-opt y 2-opt* quedan como referencia legible de las
    # fórmulas que los recorridos mejor_* escriben en línea (T1).
    "clrp_movimientos": ["delta_2opt", "delta_2opt_estrella"],
    "clrp_constructiva": ["constructiva"],
    "clrp_vnd": ["vnd", "busqueda_local"],
    "clrp_genetico": ["GeneticoCLRP", "ParametrosAG"],
    "clrp_aco": ["ColoniaCLRP", "ParametrosACO", "entropia_depositos"],
    "clrp_tabu": ["BusquedaTabu", "ParametrosTabu", "CAMPOS_TRAZA_TABU"],
    "clrp_vns": ["VNS", "ParametrosVNS", "CAMPOS_TRAZA_VNS", "NOMBRES_VEC"],
}

# Nombres repetidos entre módulos: (módulo, nombre viejo, nombre nuevo).
RENOMBRES = [
    ("clrp_decodificador_ag", "_valor", "_valor_ag"),            # distinto del de movimientos
    ("clrp_tabu", "CAMPOS_TRAZA", "CAMPOS_TRAZA_TABU"),
    ("clrp_vns", "CAMPOS_TRAZA", "CAMPOS_TRAZA_VNS"),
]

# Parches: (módulo, texto exacto, reemplazo, motivo). Se aplican antes de los
# renombres. Cada texto debe aparecer exactamente una vez.
PARCHES = [
    # ---- encabezados: la nota de IA va una sola vez en la portada ----------
    ("clrp_base", """#
#  Este archivo es el primer bloque del entregable final (un solo .py/.ipynb);
#  las metaheurísticas de las etapas 3 a 6 se construyen sobre él.
""", "", "texto de desarrollo"),

    # ---- corte simple P04a (comparador, E03) --------------------------------
    ("clrp_decodificadores", """#  Contenido
#    1. Corte simple (P04a): corta cada vez que el siguiente cliente no cabe
#       en el vehículo. Ignora V_i y reporta el exceso.
#    2. Corte óptimo (P04b)""", """#  Contenido
#    1. Corte óptimo (P04b)""", "E03: el corte simple es un comparador"),
    ("clrp_decodificadores", """#    3. Envoltorios en Python: validan la entrada, convierten los cortes en
#       rutas y arman una Solucion completa a partir de varias secuencias.""",
     """#    2. Envoltorio en Python: valida la entrada y convierte los cortes en
#       rutas.""", "E03"),
    ("clrp_decodificadores", """#  Lema que usan ambos decodificadores (P14): para una secuencia fija, el
#  corte simple produce el MÍNIMO número de rutas posible, r_min. Por eso
#  existe una partición con a lo sumo R rutas si y solo si r_min <= R.""",
     """#  Lema que usa el decodificador (P14): para una secuencia fija, cortar cada
#  vez que el siguiente cliente no cabe en el vehículo produce el MÍNIMO
#  número de rutas posible, r_min (rutas_minimas). Por eso existe una
#  partición con a lo sumo R rutas si y solo si r_min <= R. (El corte simple
#  completo, P04a, fue un comparador de la etapa 2 y no está en el cuaderno.)""", "E03"),
    ("clrp_decodificadores", """FASE_SIMPLE = 0        # corte simple
""", "", "E03"),
    ("clrp_decodificadores", """METODOS = {"simple": corte_simple, "optimo": corte_optimo}
""", "", "E03"),
    ("clrp_decodificadores", """def decodificar_deposito(inst: Instancia, deposito: int, secuencia: Sequence[int],
                         metodo: str = "optimo", max_rutas: int | None = None,
                         I: tuple | None = None) -> ResultadoDecodificacion:
    \"\"\"Decodifica la secuencia de un depósito con el método pedido.
""", """def decodificar_deposito(inst: Instancia, deposito: int, secuencia: Sequence[int],
                         max_rutas: int | None = None,
                         I: tuple | None = None) -> ResultadoDecodificacion:
    \"\"\"Decodifica la secuencia de un depósito con el corte óptimo (P04b).
""", "E03"),
    ("clrp_decodificadores", """    if metodo not in METODOS:
        raise ValueError(f"método desconocido {metodo!r}; usa {sorted(METODOS)}")
    sec = validar_secuencia""", """    sec = validar_secuencia""", "E03"),
    ("clrp_decodificadores", """METODOS[metodo](deposito, sec, max_rutas, I, cortes)""",
     """corte_optimo(deposito, sec, max_rutas, I, cortes)""", "E03"),
    ("clrp_constructiva", """#    3. Rutas por depósito (P03, P24, P25): una secuencia de clientes cortada
#       con un decodificador (P04a o P04b).""", """#    3. Rutas por depósito (P03, P24, P25): una secuencia de clientes cortada
#       con el decodificador óptimo (P04b).""", "E03"),
    ("clrp_constructiva", """    metodo: str                                   # decodificador: "optimo" o "simple"
""", "", "E03"),
    ("clrp_constructiva", """def rutas_deposito(inst: Instancia, dep: int, clientes: Sequence[int], metodo: str,
                   I: tuple)""", """def rutas_deposito(inst: Instancia, dep: int, clientes: Sequence[int], I: tuple)""", "E03"),
    ("clrp_constructiva", """decodificar_deposito(inst, dep, secuencia, metodo, I=I)""",
     """decodificar_deposito(inst, dep, secuencia, I=I)""", "E03"),
    ("clrp_constructiva", """def constructiva(inst: Instancia, metodo: str = "optimo",
                 margen: float = 0.10) -> tuple[Solucion, ResumenConstructiva]:
    \"\"\"Solución inicial factible: depósitos, asignación y rutas.

    metodo: decodificador de las secuencias, "optimo" (P04b) o "simple" (P04a).
    Ambos recorren exactamente el mismo flujo (P27): la escalera depende solo
    de r_min, que es igual para los dos.
    \"\"\"""", """def constructiva(inst: Instancia, margen: float = 0.10) -> tuple[Solucion, ResumenConstructiva]:
    \"\"\"Solución inicial factible: depósitos, asignación y rutas (corte óptimo, P04b).\"\"\"""", "E03"),
    ("clrp_constructiva", """ResumenConstructiva(metodo=metodo, abiertos_p01""",
     """ResumenConstructiva(abiertos_p01""", "E03"),
    ("clrp_constructiva", """rutas_deposito(inst, dep, grupos[dep], metodo, I)""",
     """rutas_deposito(inst, dep, grupos[dep], I)""", "E03"),
    # ---- decodificador literal del plan (AG13, comparador) -------------------
    ("clrp_decodificador_ag", """#  Con control_V = False se reproduce el decodificador literal del plan (solo
#  se mira W_i y la secuencia es la subsecuencia de la gran ruta); se conserva
#  únicamente para la comparación del informe (AG13).""",
     """#  (El decodificador literal del plan, que solo mira W_i, fue un comparador
#  de la etapa 3, AG13, y no está en el cuaderno.)""", "E03: AG13"),
    ("clrp_decodificador_ag", "def nucleo_a(bits, gran_ruta, dep_orden, I, control_V):",
     "def nucleo_a(bits, gran_ruta, dep_orden, I):", "E03: AG13"),
    ("clrp_decodificador_ag", "if not control_V or nveh[d] < V[d]:", "if nveh[d] < V[d]:", "E03: AG13"),
    ("clrp_decodificador_ag", "if d_sel < 0 and control_V:", "if d_sel < 0:", "E03: AG13"),
    ("clrp_decodificador_ag", "ra = nucleo_a(bits, gran_ruta, dep_orden, I, True)",
     "ra = nucleo_a(bits, gran_ruta, dep_orden, I)", "E03: AG13"),
    # ---- genético: observador ------------------------------------------------
    ("clrp_genetico", """    \"\"\"Una corrida del genético sobre una instancia (ver encabezado).\"\"\"
""", """    \"\"\"Una corrida del genético sobre una instancia (ver encabezado).\"\"\"

    observador = None   # función que recibe el avance (visor y medidor, E10 y E16); solo lee el estado
""", "E10, E16"),
    ("clrp_genetico", """            self._guardar(hijos, i, bits, gr, generacion)
        return aplicados""", """            self._guardar(hijos, i, bits, gr, generacion)
            if self.observador is not None:          # avance entre llamadas al VND (E16)
                self.observador(generacion, self.mejor_costo, self.mejor_solucion, None)
        return aplicados""", "E16"),
    ("clrp_genetico", """            traza.append(self._registrar(pob, generacion, gan_gen, ev_gen, aplicados))
""", """            traza.append(self._registrar(pob, generacion, gan_gen, ev_gen, aplicados))
            if self.observador is not None:          # visor y medidor (E10, E16)
                self.observador(generacion, self.mejor_costo, self.mejor_solucion, traza[-1])
""", "E10, E16"),
    # ---- ACO: rho_depositos (comparador), EPS_MEJORA repetido y observador ---
    ("clrp_aco", """EPS_MEJORA = 1e-6     # una mejora cuenta si baja más de esto (D12)
""", "", "nombre repetido: se usa el de movimientos (mismo valor)"),
    ("clrp_aco", """    rho_depositos: float | None = None  # prueba de R3 (b): evaporación propia de los depósitos; None = rho
""", "", "E03: rho_depositos"),
    ("clrp_aco", "self.rho_d = self.par.rho_depositos if self.par.rho_depositos is not None else self.par.rho",
     "self.rho_d = self.par.rho                                 # la misma evaporación para depósitos", "E03"),
    ("clrp_aco", """    \"\"\"Una corrida del MMAS sobre una instancia (ver encabezado).\"\"\"
""", """    \"\"\"Una corrida del MMAS sobre una instancia (ver encabezado).\"\"\"

    observador = None   # función que recibe el avance (visor y medidor, E10 y E16); solo lee el estado
""", "E10, E16"),
    ("clrp_aco", """                "vnd": hizo_vnd,
            })
""", """                "vnd": hizo_vnd,
            })
            if self.observador is not None:          # visor y medidor (E10, E16)
                self.observador(it, mejor_costo, mejor_sol, traza[-1])
""", "E10, E16"),
    # ---- tabú: observador ----------------------------------------------------
    ("clrp_tabu", """    \"\"\"Una corrida de la búsqueda tabú sobre una instancia (ver encabezado).\"\"\"
""", """    \"\"\"Una corrida de la búsqueda tabú sobre una instancia (ver encabezado).\"\"\"

    observador = None   # función que recibe el avance (visor y medidor, E10 y E16); solo lee el estado
""", "E10, E16"),
    ("clrp_tabu", """                nb = 0
        filas.append(bloque[:nb].copy())""", """                nb = 0
            if self.observador is not None:          # visor y medidor (E10, E16)
                self.observador(it, mejor_c, mejor.a_solucion, {"lambda": lam, "factible": factible})
        filas.append(bloque[:nb].copy())""", "E10, E16"),
    # ---- VNS: N4 por rutas (comparador), EPS repetido y observador ----------
    ("clrp_vns", """EPS = 1e-6                                       # una mejora cuenta si baja más de esto (D12)
""", "", "nombre repetido: se usa el de la tabú (mismo valor)"),
    ("clrp_vns", """#  La variante n4="rutas" usa las tres operaciones de la etapa 1 (D21) tal
#  cual; se conserva solo como comparador del informe (ver el registro).""",
     """#  (La variante que solo movía rutas completas, D21, fue un comparador de la
#  etapa 6 y no está en el cuaderno.)""", "E03: N4 por rutas"),
    ("clrp_vns", """    n4: str = "clientes"                          # "clientes" (VNS02) | "rutas" (D21, comparador)
""", "", "E03"),
    ("clrp_vns", """        if self.par.n4 not in ("clientes", "rutas"):
            raise ValueError("n4 debe ser 'clientes' o 'rutas'")
""", "", "E03"),
    ("clrp_vns", """    if par.n4 == "rutas":                        # comparador: operaciones de la etapa 1 (D21)
        m = est.inst.m
        abiertos = np.flatnonzero(est.nrutas_dep > 0)
        ops = [(DEP_CERRAR, int(i), -1) for i in abiertos]
        ops += [(DEP_INTERCAMBIAR, int(i), int(j)) for i in abiertos for j in range(m) if est.nrutas_dep[j] == 0]
        ops += [(DEP_ABRIR, -1, int(j)) for j in range(m) if est.nrutas_dep[j] == 0]
        fact = []
        for op in ops:
            d = delta_deposito(op[0], op[1], op[2], E, I)
            if d[0] != np.inf and d[2] <= 0 and d[3] <= 0:
                fact.append((op, float(d[0])))
        if not fact:
            return 0, len(ops), 0.0
        op, d = fact[int(rng.integers(len(fact)))]
        aplicar_deposito(op[0], op[1], op[2], E, I)
        return 1, len(ops) - len(fact), d

    ops = operaciones_n4""", """    ops = operaciones_n4""", "E03"),
    ("clrp_vns", """    \"\"\"Una corrida de la VNS general sobre una instancia (ver encabezado).\"\"\"
""", """    \"\"\"Una corrida de la VNS general sobre una instancia (ver encabezado).\"\"\"

    observador = None   # función que recibe el avance (visor y medidor, E10 y E16); solo lee el estado
""", "E10, E16"),
    ("clrp_vns", """                nb = 0
        filas.append(bloque[:nb].copy())""", """                nb = 0
            if self.observador is not None:          # visor y medidor (E10, E16)
                self.observador(it, f_act, act.a_solucion, {"vecindario": nombre, "mejora": mejora})
        filas.append(bloque[:nb].copy())""", "E10, E16"),
]


# Métodos de clases que nada usa: (módulo, clase, métodos).
METODOS_QUITAR = [
    # validar y decodificar solo servían a las pruebas y al comparador AG13;
    # el genético llama directamente a nucleo_c.
    ("clrp_decodificador_ag", "DecodificadorAG", ["validar", "decodificar"]),
]

# Títulos de las secciones internas de cada módulo (en lugar de MAYÚSCULAS).
TITULOS = {
    "clrp_base": {1: "Instancia y matriz de distancias", 2: "Estructura de solución y función de costo",
                  3: "Lectura y escritura del formato de solución (SPEC §2.2)",
                  4: "Verificador propio de las cinco restricciones", 5: "Puente al verificador oficial"},
    "clrp_estado": {1: "Datos de la instancia para los núcleos compilados",
                    2: "Núcleos compilados sobre el estado", 3: "Clase `Estado` y conversiones",
                    4: "Listas de vecinos (vecindario granular)"},
    "clrp_movimientos": {1: "Relocate", 2: "Swap", 3: "2-opt (dentro de una ruta)",
                         4: "2-opt* (entre dos rutas)", 5: "Operaciones de depósito (mueven rutas completas)"},
    "clrp_decodificadores": {0: "Auxiliares compilados", 1: "Corte simple (P04a)",
                             2: "Corte óptimo (P04b): programación dinámica", 3: "Envoltorio en Python"},
    "clrp_constructiva": {1: "Selección de depósitos (P01 + P21)", 2: "Asignación de clientes (P02 + P22 + P23)",
                          3: "Secuencias de un depósito (escalones de P24)",
                          4: "Último recurso: reasignar clientes (P25)", 5: "Constructiva completa"},
    "clrp_decodificador_ag": {1: "Datos auxiliares", 2: "Auxiliar común: cortar las secuencias de cada depósito",
                              3: "Decodificador A: asignación en el orden de la gran ruta (AG09)",
                              4: "Decodificador B: primero rutear, luego asignar",
                              5: "Decodificador C: el mejor de A y B", 6: "Envoltorio en Python",
                              7: "Codificación y cromosomas iniciales"},
    "clrp_genetico": {1: "Operadores (núcleos compilados)", 2: "Población, evaluación y ciclo principal"},
    "clrp_aco": {1: "Núcleos compilados", 2: "La colonia"},
    "clrp_tabu": {1: "Núcleo: mejor vecino admisible de ruteo", 2: "Núcleo: mejor operación de depósito admisible",
                  3: "Penalización adaptativa", 4: "La búsqueda"},
    "clrp_vns": {1: "Núcleos de la sacudida", 2: "Sacudidas", 3: "La VNS"},
}

# Secciones del cuaderno: (título, módulos). Las celdas de texto de cada
# sección están en desarrollo/textos/<archivo>.md; las de código nuevo, en .py.
SECCIONES = [
    ("seccion3", ["clrp_base", "clrp_estado"]),
    ("seccion4", ["clrp_movimientos"]),
    ("seccion5", ["clrp_decodificadores", "clrp_constructiva", "clrp_vnd"]),
    ("seccion6", ["clrp_decodificador_ag", "clrp_genetico"]),
    ("seccion7", ["clrp_aco"]),
    ("seccion8", ["clrp_tabu"]),
    ("seccion9", ["clrp_vns"]),
]
MODULOS_EN_CUADERNO = [m for _, ms in SECCIONES for m in ms]


# -----------------------------------------------------------------------------
# 1. Transformaciones de cada módulo
# -----------------------------------------------------------------------------
def aplicar_parches(nombre: str, src: str) -> str:
    for mod, viejo, nuevo, motivo in PARCHES:
        if mod != nombre:
            continue
        n = src.count(viejo)
        if n != 1:
            sys.exit(f"Parche de {mod} ({motivo}) encontrado {n} veces:\n{viejo[:200]}")
        src = src.replace(viejo, nuevo)
    return src


def quitar_metodos(nombre: str, src: str) -> str:
    for mod, clase, metodos in METODOS_QUITAR:
        if mod != nombre:
            continue
        lineas = src.splitlines(keepends=True)
        quitar = set()
        for n in ast.parse(src).body:
            if isinstance(n, ast.ClassDef) and n.name == clase:
                for f in n.body:
                    if isinstance(f, ast.FunctionDef) and f.name in metodos:
                        ini = min([f.lineno] + [d.lineno for d in f.decorator_list])
                        quitar.update(range(ini - 1, f.end_lineno))
        if len(quitar) == 0:
            sys.exit(f"No se encontraron los métodos {metodos} de {clase}")
        src = "".join(l for i, l in enumerate(lineas) if i not in quitar)
    return src


def renombrar(nombre: str, src: str) -> str:
    for mod, viejo, nuevo in RENOMBRES:
        if mod == nombre:
            src = re.sub(rf"\b{re.escape(viejo)}\b", nuevo, src)
    return src


def nodos_nivel_superior(src: str):
    """(nodo, línea inicial con decoradores, línea final) de cada sentencia."""
    for n in ast.parse(src).body:
        ini = min([n.lineno] + [d.lineno for d in getattr(n, "decorator_list", [])])
        yield n, ini, n.end_lineno


def nombres_definidos(n) -> list[str]:
    if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
        return [n.name]
    if isinstance(n, (ast.Assign, ast.AnnAssign)):
        tgs = n.targets if isinstance(n, ast.Assign) else [n.target]
        return [x.id for tg in tgs for x in ast.walk(tg) if isinstance(x, ast.Name)]
    return []


def alcanzables(fuentes: dict[str, str]) -> set[tuple[str, str]]:
    """Definiciones alcanzables desde RAICES siguiendo los nombres usados."""
    defs, imports = {}, {}
    for m, src in fuentes.items():
        defs[m], imports[m] = {}, {}
        for n, _, _ in nodos_nivel_superior(src):
            for x in nombres_definidos(n):
                defs[m][x] = n
            if isinstance(n, ast.ImportFrom) and n.module and n.module.startswith("clrp_"):
                for a in n.names:
                    imports[m][a.asname or a.name] = n.module

    def resolver(m, x):
        if x in defs[m]:
            return (m, x)
        if x in imports[m]:
            return resolver(imports[m][x], x)
        return None

    pila = [(m, x) for m, xs in RAICES.items() for x in xs]
    vistos = set()
    while pila:
        m, x = pila.pop()
        if (m, x) in vistos:
            continue
        vistos.add((m, x))
        for y in {z.id for z in ast.walk(defs[m][x]) if isinstance(z, ast.Name)}:
            r = resolver(m, y)
            if r and r not in vistos:
                pila.append(r)
    return vistos


def limpiar(nombre: str, src: str, vivos: set, imports_std: dict) -> tuple[str, list[str]]:
    """Quita imports, __all__ y definiciones no alcanzables. Devuelve el
    código y la lista de lo quitado (para el informe del ensamblado)."""
    lineas = src.splitlines()
    quitar, quitados = set(), []
    for n, ini, fin in nodos_nivel_superior(src):
        borrar = False
        if isinstance(n, ast.ImportFrom):
            if n.module == "__future__" or n.module.startswith("clrp_"):
                borrar = True
            else:
                imports_std.setdefault(("from", n.module), set()).update(a.name for a in n.names)
                borrar = True
        elif isinstance(n, ast.Import):
            for a in n.names:
                imports_std.setdefault(("import", a.name), set()).add(a.asname or "")
            borrar = True
        else:
            nombres = nombres_definidos(n)
            if nombres == ["__all__"]:
                borrar = True
            elif nombres and not any((nombre, x) in vivos for x in nombres):
                borrar = True
                quitados += nombres
        if borrar:
            quitar.update(range(ini - 1, fin))
    texto = "\n".join(l for i, l in enumerate(lineas) if i not in quitar)
    texto = re.sub(r"\n{4,}", "\n\n\n", texto)
    return texto, quitados


SEP = re.compile(r"^# ={20,}$")
TIT = re.compile(r"^# (\d+)\. (.+)$")


def partir(nombre: str, src: str) -> list[tuple[str | None, str]]:
    """Parte el módulo en (título, código). El primer trozo (encabezado y
    constantes) no tiene título."""
    lineas = src.splitlines()
    # Encabezado: bloque de comentarios inicial, sin las líneas ==== ni la nota de IA.
    k = 0
    while k < len(lineas) and lineas[k].startswith("#"):
        k += 1
    cab = [l for l in lineas[:k] if not SEP.match(l)]
    texto_cab = "\n".join(cab)
    texto_cab = re.sub(r"\n#\n#  Uso de IA:.*?(?=\n#\n|\Z)", "", texto_cab, flags=re.S)
    resto = lineas[k:]
    trozos, titulo, actual = [], None, [texto_cab]
    i = 0
    while i < len(resto):
        if (i + 2 < len(resto) and SEP.match(resto[i]) and TIT.match(resto[i + 1])
                and SEP.match(resto[i + 2])):
            trozos.append((titulo, "\n".join(actual)))
            num = int(TIT.match(resto[i + 1]).group(1))
            titulo = TITULOS.get(nombre, {}).get(num, TIT.match(resto[i + 1]).group(2).capitalize())
            actual, i = [], i + 3
            # Explicación en comentarios cerrada por otra línea ====: se conserva
            # la explicación y se quita la línea de cierre.
            j = i
            while j < len(resto) and resto[j].startswith("#") and not SEP.match(resto[j]):
                j += 1
            if j < len(resto) and SEP.match(resto[j]) and j > i:
                actual += resto[i:j]
                i = j + 1
            continue
        actual.append(resto[i])
        i += 1
    trozos.append((titulo, "\n".join(actual)))
    return [(t, c.strip("\n")) for t, c in trozos if c.strip()]


# -----------------------------------------------------------------------------
# 2. Cuaderno
# -----------------------------------------------------------------------------
def leer_texto(nombre: str) -> list[tuple[str, str]]:
    """Celdas de un archivo de textos: bloques separados por líneas
    '%% md' o '%% code'."""
    contenido = (TEXTOS / nombre).read_text(encoding="utf-8")
    celdas, tipo, buf = [], None, []
    for linea in contenido.splitlines():
        if linea.strip() in ("%% md", "%% code"):
            if tipo:
                celdas.append((tipo, "\n".join(buf).strip("\n")))
            tipo, buf = linea.strip()[3:], []
        else:
            buf.append(linea)
    if tipo:
        celdas.append((tipo, "\n".join(buf).strip("\n")))
    return celdas


DISENO = {"seccion6": "genetico", "seccion7": "aco", "seccion8": "tabu", "seccion9": "vns"}


def celda(tipo: str, texto: str):
    return nbf.v4.new_markdown_cell(texto) if tipo == "md" else nbf.v4.new_code_cell(texto)


def imports_comunes(imports_std: dict) -> str:
    lineas = ["from __future__ import annotations", ""]
    estandar = sorted(k for k in imports_std if not k[1].startswith(("numpy", "numba")))
    for tipo, mod in estandar:
        nombres = imports_std[(tipo, mod)]
        if tipo == "import":
            lineas.append(f"import {mod}")
        else:
            lineas.append(f"from {mod} import {', '.join(sorted(nombres))}")
    lineas += ["", "import numpy as np"]
    return "\n".join(lineas)


def main() -> None:
    fuentes = {}
    for m in MODULOS:
        src = (SRC / f"{m}.py").read_text(encoding="utf-8")
        fuentes[m] = quitar_metodos(m, renombrar(m, aplicar_parches(m, src)))
    vivos = alcanzables(fuentes)
    imports_std: dict = {}
    limpios, informe = {}, []
    for m in MODULOS:
        limpios[m], quitados = limpiar(m, fuentes[m], vivos, imports_std)
        if quitados and m in MODULOS_EN_CUADERNO:
            informe.append(f"  {m}: quitado {', '.join(quitados)}")

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    for tipo, texto in leer_texto("seccion0_2.txt"):
        nb.cells.append(celda(tipo, texto))
    for seccion, mods in SECCIONES:
        cab = leer_texto(f"{seccion}.txt")
        nb.cells.append(celda(*cab[0]))                      # título de la sección
        if seccion in DISENO:                                # diseño de la metaheurística
            nb.cells.append(celda("md", (TEXTOS / f"diseno_{DISENO[seccion]}.md").read_text(encoding="utf-8")))
        if seccion == "seccion3":
            nb.cells.append(celda("code", "# Imports comunes a todas las secciones de código.\n"
                                  + imports_comunes(imports_std)))
        for m in mods:
            md = [t for t in cab[1:] if f"`{m}.py`" in t[1]]
            if md:
                nb.cells.append(celda(*md[0]))
            for titulo, codigo in partir(m, limpios[m]):
                if titulo:
                    nb.cells.append(celda("md", f"#### {titulo}"))
                nb.cells.append(celda("code", codigo))
    for nombre in ("seccion10_12.txt", "seccion13_14.txt"):                # secciones de experimentos
        for tipo, texto in leer_texto(nombre):
            nb.cells.append(celda(tipo, texto))
    nbf.write(nb, SALIDA)
    n_cod = sum(c.cell_type == "code" for c in nb.cells)
    print(f"{SALIDA.name}: {len(nb.cells)} celdas ({n_cod} de código)")
    print("Definiciones quitadas por no alcanzables:")
    print("\n".join(informe) or "  ninguna")


if __name__ == "__main__":
    main()
