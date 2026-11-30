### Diseño

Tomado de la versión extendida del material del informe (`informe_etapa5_tabu.md`); las claves de las citas están en la sección Referencias.

#### Idea y clasificación

La búsqueda tabú (TS) es una metaheurística de trayectoria basada en memoria, propuesta por Glover en 1986 [HB pp.37, 40; TA p.140]. Extiende la búsqueda local: en cada iteración se mueve al mejor vecino *admisible* aunque empeore, y una lista tabú de atributos recientes impide deshacer los últimos movimientos [HB pp.40–44; TA pp.140–143]. En el CLRP la usamos con una solución explícita (depósitos abiertos y rutas) y con **penalización adaptativa** como estrategia de restricciones: la búsqueda cruza la región infactible y regresa (oscilación estratégica) [TA pp.51–52, 145; HB p.47].

#### Componentes

| Componente | Diseño en el CLRP | Respaldo |
|---|---|---|
| Solución inicial | Constructiva + VND (línea base de la etapa 2), con la misma semilla | Plan |
| Vecindario | Relocate, swap, 2-opt y 2-opt\* sobre listas de 25 vecinos; se evalúa todo y se elige el mejor admisible. Cada 50 iteraciones, en su lugar, las operaciones de depósito (cerrar, abrir, intercambiar) | Listas de candidatos [HB p.45]; Add/Drop/Swap del CPLP [HB p.42] |
| Lista tabú (rutas) | Atributo (cliente, ruta de origen): prohíbe devolver el cliente a esa ruta | Tabú (v₁, R₁) del CVRP [HB p.43] |
| Lista tabú (depósitos) | Prohíbe cambiar el estado del depósito afectado durante 2–4 rondas | Lista por tipo de movimiento [HB p.43]; duración propia |
| Permanencia | Uniforme en [7, 15] iteraciones (TS robusta) | [TA p.143, ej. 2.28; HB pp.43–44] |
| Aspiración | Se admite un movimiento tabú que lleva a una factible mejor que la mejor factible | [HB p.44; TA p.141] |
| Penalización adaptativa | f′ = f + λ_Q·exc_Q + λ_W·exc_W + λ_V·exc_V; cada μ = 10 iteraciones, ×2 si la restricción se violó en todas, ÷2 si en ninguna; λ inicial 1 | Ej. 1.39 [TA pp.51–52; HB p.47]; μ y piso propios |
| Memoria de largo plazo | Frecuencia con que cada depósito ha estado abierto | [TA p.145; HB p.46] |
| Diversificación | Tras 500 iteraciones sin mejora: reinicio desde la mejor y apertura forzada del depósito menos usado | [TA p.144; HB p.46] |
| Movimientos dentro de una ruta | Solo si mejoran (no los cubre el atributo tabú) | *Propio* |
| Cobertura | No se cierran depósitos si la capacidad abierta no cubre la demanda | *Propio* (condición de P21) |
| Parada | Tiempo o iteraciones, el que llegue primero; reproducible por iteraciones | [HB p.45]; AG03 |

#### Pseudocódigo (formato de Bozorg-Haddad et al.)

```text
Algoritmo: Búsqueda tabú con penalización adaptativa para el CLRP
Entrada: instancia, semilla, tiempo máximo
 1  s ← VND(constructiva);  s* ← s;  λ ← (1, 1, 1);  T ← ∅;  frec ← 0
 2  mientras no se cumpla el criterio de parada:
 3      si t mod 50 = 0:  N ← operaciones de depósito que cubren la demanda
 4      si no:            N ← relocate ∪ swap ∪ 2-opt ∪ 2-opt* (listas de vecinos)
 5      s ← argmin { f(s′) + λ·exceso(s′) : s′ ∈ N, s′ no tabú o aspiración }
 6      registrar en T el atributo (cliente, ruta de origen) por U[7,15] iteraciones
 7      si s es factible y f(s) < f(s*):  s* ← s
 8      cada μ iteraciones, para cada restricción x ∈ {Q, W, V}:
 9          λ_x ← 2λ_x si se violó en las μ últimas;  λ_x ← λ_x / 2 si en ninguna
10      frec ← frec + depósitos abiertos de s
11      si 500 iteraciones sin mejora:  s ← s*;  abrir el depósito menos usado
12  devolver s*   (siempre factible)
```

#### Parámetros

| Parámetro | Valor | Origen |
|---|---|---|
| Permanencia | U[7, 15] | Plan; malla de la etapa 7: [5,10], [7,15], [10,20] |
| Iteraciones sin mejora antes de diversificar | 500 | Plan; malla: 200, 500, 1000 |
| Frecuencia de las operaciones de depósito | 50 iteraciones | Plan |
| Permanencia de depósitos | 2–4 rondas | Propio |
| μ, factor, λ inicial | 10, 2, 1 | Factor e inicial: [TA p.52]; μ propio (candidato a la malla) |
| Listas de vecinos | 25 | D11 |

#### Manejo de restricciones (para la comparación de las cuatro estrategias)

La TS es la única de las cuatro metaheurísticas que visita soluciones infactibles a propósito. La función guía penaliza el exceso de cada restricción con su propio peso, y los pesos se autoajustan con la factibilidad reciente, no con el número de iteración: es penalización adaptativa y no dinámica [TA p.51]. En las instancias de desarrollo la búsqueda pasó entre el 50 % y el 70 % de las iteraciones en la zona infactible, en rachas de unas 15 a 30 iteraciones. La mejor solución factible se guarda aparte y es la única que se reporta.

#### Componente común: recorridos optimizados (nota para la sección de componentes)

Los recorridos de los vecindarios escriben las fórmulas de los deltas dentro del bucle compilado. Cada evaluación cuesta unos 10 ns, frente a 120–160 ns si se llama a una función por movimiento. Los cuatro métodos comparten estos recorridos, así que la comparación no depende de la implementación. El VND da resultados idénticos a la versión anterior y es entre 5,7 y 9,9 veces más rápido.
