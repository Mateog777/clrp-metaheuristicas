### Diseño

Tomado de la versión extendida del material del informe (`informe_etapa3_genetico.md`); las claves de las citas están en la sección Referencias.

#### Representación y manejo de restricciones: decodificación

Cada individuo tiene dos partes:

- un **vector binario de depósitos disponibles**;
- una **gran ruta**, que es una permutación de los clientes.

La gran ruta no aparece en las fuentes del curso (nota 3). Se apoya en la representación indirecta y en los decodificadores de Talbi [TA p.41, 53, 98–99] y de M–C [p.109]. Si se cita a Prins (2004), es una fuente externa.

El cromosoma no es una solución: un **decodificador** la construye. Esta es la estrategia de decodificación de Talbi, y un buen decodificador cumple dos propiedades [TA p.53]:

1. Todo cromosoma da una solución, idealmente factible.
2. Toda solución buena es alcanzable.

El exceso residual de W_i o V_i se penaliza de forma **estática** [TA p.50; BH p.32]. La penalización adaptativa se reserva para la búsqueda tabú, así que las cuatro estrategias de manejo de restricciones quedan diferenciadas.

**Decodificador C (AG01): toma la mejor de dos decodificaciones.**

- **A (asignación en el orden de la gran ruta).** Cada cliente va al depósito disponible más cercano que pueda recibirlo, con capacidad W_i, en su último vehículo, en uno nuevo si quedan de los V_i, o en uno anterior por primer ajuste [TA p.22]. Así la secuencia de cada depósito siempre admite un corte con a lo sumo V_i rutas (regla r_min ≤ V_i, lema P14, propia). Después se corta con P04b.
- **B (primero rutear, luego asignar).**
  - Corte global óptimo de la gran ruta, con el depósito más barato en cada tramo.
  - Asignación de las rutas a depósitos con capacidad, en orden de **arrepentimiento**. Es una regla propia que no aparece en la bibliografía del curso (AG11).
  - Recorte de cada depósito con P04b.

**Evidencia (equipo del autor, 10 instancias):**

- La solución de Hexaly, codificada y decodificada con C, cuesta **exactamente lo mismo que Hexaly en las 10 instancias**; con A cuesta entre 6,1 % y 46,9 % más. Es la evidencia de la propiedad 2.
- Con cromosomas iniciales, el decodificador literal del plan da 0–4,5 % de soluciones factibles en 9 de 10 instancias; A y C, entre 87,5 % y 100 %.
- Al recodificar una solución del VND, C la cambia entre −2,5 % y +0,7 %, y A la encarece entre 1,5 % y 26,3 %.
- Entre el 1,8 % (`small_loose`) y el 13,1 % (`small_moderate`) de los clientes de una solución del VND no van a su depósito abierto más cercano (equipo del autor, columna `vnd_no_cercano`). A no puede representar esos clientes, y eso explica por qué A sola no alcanza las buenas soluciones.

#### Operadores y reemplazo

| Componente | Elección | Fuente |
|---|---|---|
| Selección | Torneo binario sobre el valor penalizado | [TA p.209; BH p.59] |
| Cruce | OX en la gran ruta y uniforme en los depósitos, con p_c = 0,9 | [TA pp.214–215, 218, 221] |
| Mutación | Por gen, p_m = c/k: intercambio con uno de los 25 vecinos en la gran ruta e inversión de bit en los depósitos; en promedio c mutaciones por hijo (AG07) | [TA pp.208, 221; BH p.63; Reeves p.70]; listas de vecinos [HB03 cap. 9, pp.275–276] |
| Reemplazo | (μ+λ) sin costos repetidos | [Reeves pp.71–72, 76] |
| Población inicial | La constructiva codificada, más depósitos aleatorizados y gran ruta por vecino más cercano aleatorizado (AG06) | [TA pp.198, 391] |

#### Versión memética (ablación)

Cada k = 10 generaciones, todos los hijos factibles reciben el VND de la etapa 2, y cada hijo se reemplaza por la codificación de su óptimo local (enfoque lamarckiano). Es una hibridación condicional estática [TA p.390; M–C p.116].

Con k = 1, el memético fue el peor en las tres instancias probadas, como advierte Talbi (p.390). El valor k = 10 es propio y queda fijo (AG18).

#### Parada y reproducibilidad

La parada usa un doble límite: tiempo máximo o número máximo de generaciones, el que llegue primero (AG03) [TA pp.198–199]. Cada corrida registra cuántas generaciones completó y cuántas veces llamó al VND, así que con la misma semilla se reproduce idéntica en otra máquina. Ese mecanismo es propio: las fuentes no tratan la reproducibilidad con límite de tiempo.

#### Pseudocódigo extendido

```text
P ← {constructiva codificada} ∪ {depósitos aleatorizados + gran ruta por vecino más cercano aleatorizado}
evaluar P con el decodificador C (A y B; gana la factible o la de menor valor penalizado)
mientras no se cumpla la parada (tiempo o generaciones):
    H ← ∅
    repetir μ/2 veces:
        p1, p2 ← torneo binario(P)
        con probabilidad p_c: (h1, h2) ← OX(gran ruta) + uniforme(depósitos); si no, copias
        mutar cada gen con p_m = c/k (intercambio con vecino; inversión de bit)
        H ← H ∪ {h1, h2}
    evaluar H con C
    si la versión es memética y la generación es múltiplo de 10:
        a cada hijo factible: VND y recodificar el óptimo local (lamarckiano)
    P ← los μ mejores de P ∪ H sin costos repetidos
    registrar: mejor factible, media, diversidad de depósitos y de rutas
devolver la mejor solución factible vista
```

#### Parámetros

| Parámetro | Valor por defecto | Fuente | Malla de la etapa 7 |
|---|---|---|---|
| Tamaño de población μ = λ | 50 | Entre 20 y 100 [TA p.221] | 30, 50, 100 |
| Mutaciones esperadas por hijo, c | 1 | [TA p.208; Reeves p.70] (AG07) | 0,5; 1; 2 |
| p_c | 0,9 | [0,45; 0,95] [TA p.221] | — |
| k (memético) | 10 | Propio [TA p.390] (AG18) | — |
| Penalización residual | λ_V = máx f_i + g + 2·máx d; λ_W = λ_V/Q | Propios [TA p.50] (AG04) | — |
