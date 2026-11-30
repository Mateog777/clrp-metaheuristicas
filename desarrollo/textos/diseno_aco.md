### Diseño

Tomado de la versión extendida del material del informe (`informe_etapa4_aco.md`); las claves de las citas están en la sección Referencias.

#### Idea y clasificación

La optimización por colonias de hormigas es una metaheurística poblacional y constructiva [TA p.240–241]. Cada hormiga es un procedimiento de construcción aleatorizado. En cada paso agrega un componente de solución con una probabilidad que combina dos fuentes [HB03 p.255–257; DS10 §3]:

- la **feromona** τ, que es la memoria que la colonia adapta durante la búsqueda;
- una **información heurística** η del problema.

Se usó la variante MAX-MIN Ant System (MMAS). En ella solo deposita feromona la mejor hormiga, la feromona se acota entre τ_min y τ_max y se inicializa en τ_max [HB03 p.263; DS10 §4.2.2].

#### Componentes de solución y construcción

El modelo general de ACO asocia una feromona a cada decisión que toma la hormiga, es decir, a cada valor que asigna a una variable [DS10 §3.1; BH p.94–99]. En el CLRP hay tres decisiones y, por tanto, tres feromonas:

| Componente | Feromona | Heurística η | Antecedente en la bibliografía |
|---|---|---|---|
| Abrir o no el depósito i (variable binaria) | τ1_i, τ0_i | capacidad efectiva / costo de apertura (al completar la cobertura) | Formulación por variables [BH p.94–99]; cubrimiento de conjuntos con η = d_i/c_i [HB03 p.266–268; DS10 §5.2] |
| Asignar el cliente j al depósito i | τ_ij | 1/d_ij | Asignación generalizada: pares tarea–agente [HB03 p.265–266] |
| El cliente b sigue al nodo a en la secuencia | τ_ab (solo entre los 25 vecinos más cercanos) | 1/d_ab | TSP [HB03 p.261; TA p.244]; listas de candidatos [HB03 p.275–276] |

**La construcción de una hormiga tiene tres pasos:**

1. **Depósitos.** Cada depósito se abre con probabilidad τ1_i / (τ1_i + τ0_i). Si la capacidad efectiva abierta, min(W_i, V_i·Q), no cubre 1,1 veces la demanda, se agregan depósitos por ruleta con peso τ1_i · capacidad_i / f_i.
2. **Asignación.** Los clientes se recorren del más lejano al más cercano a los depósitos abiertos. Cada uno elige un depósito entre los que tienen capacidad efectiva libre, con la regla de transición (ec. 1).
3. **Secuencia de cada depósito.**
   - Desde el depósito, la hormiga elige el siguiente cliente con la ec. 1 entre sus 25 vecinos; solo si ninguno es factible mira al resto de los clientes del depósito.
   - Un cliente es factible si la secuencia sigue admitiendo un corte con a lo sumo V_i rutas de capacidad Q (lema P14: r_min ≤ V_i).
   - La secuencia se corta en rutas con el corte óptimo por programación dinámica (P04b), el mismo que usan la constructiva y el genético.

**Regla de transición del Ant System** [HB03 p.261, ec. 9.1; DS10 ec. 1]:

$$p_{ab} = \frac{\tau_{ab}^{\alpha}\,\eta_{ab}^{\beta}}{\sum_{l \in N(s_p)} \tau_{al}^{\alpha}\,\eta_{al}^{\beta}}, \qquad b \in N(s_p) \tag{1}$$

N(s_p) es el conjunto de componentes que conservan la factibilidad de la solución parcial s_p [DS10 §3.2].

#### Manejo de restricciones: preservación

Las restricciones se imponen como **duras** dentro de la política de construcción [HB03 p.256–257; DS10 §3.2]: en cada paso solo entran componentes que respetan Q, W_i y V_i. Así, la colonia nunca genera ni evalúa una solución infactible. Es la estrategia de preservación de Talbi: operadores específicos del problema que solo producen soluciones factibles [TA p.53].

**Diferencia con la decodificación del genético.** El genético busca en el espacio de los cromosomas, y el decodificador convierte cada cromosoma en una solución que puede ser infactible y entonces se penaliza. La hormiga, en cambio, construye la solución directamente y descarta lo infactible en cada paso.

**Respaldos.** Cuando el empaque en V_i vehículos deja un cliente sin lugar, la hormiga aplica respaldos que también conservan la factibilidad (reglas propias), en este orden:

- (a) otro depósito abierto que lo reciba al final de su secuencia;
- (b) una ruta con holgura dentro de su secuencia;
- (c) reempacar con FFD el depósito más cercano [TA p.22];
- (d) abrir un depósito cerrado.

#### Actualización de la feromona (MMAS)

Tras construir las soluciones de la iteración, solo deposita la mejor hormiga de la iteración, s_ib [HB03 p.263; DS10 §4.2.2]:

$$\tau \leftarrow \left[(1-\rho)\,\tau + \Delta\right]_{\tau_{\min}}^{\tau_{\max}}, \qquad \Delta = \begin{cases} 1/f(s_{ib}) & \text{si el componente está en } s_{ib} \\ 0 & \text{si no} \end{cases} \tag{2}$$

- **Límites (elementos propios, ACO05).**
  - τ_max = 1/(ρ·f*), donde f* es el costo de la mejor solución encontrada. Es el valor al que converge una componente reforzada en todas las iteraciones según la ec. 2.
  - τ_min = τ_max/(2n). Las fuentes no dan fórmulas para estos límites (el capítulo remite al artículo original del MMAS).
- **Inicialización.** La feromona empieza en τ_max, calculado con el costo de la constructiva [HB03 p.263].

#### Versión con búsqueda local (ablación)

Cada 10 iteraciones, la mejor hormiga de la iteración recibe el VND de la etapa 2, y la feromona se deposita con la solución mejorada (enfoque lamarckiano) [HB03 p.274; DS10 §5.5.3]. Es una hibridación condicional estática, con la misma k = 10 del genético [TA p.390].

Aplicarla en cada iteración, como proponía el plan, deja muy pocas iteraciones a la colonia. En una prueba exploratoria la brecha media fue de 2,8 % aplicándola en cada iteración y de 0,15 % aplicándola cada 10.

#### Pseudocódigo extendido

```text
Entrada: instancia, parámetros (hormigas, α, β, ρ), semilla, límites de tiempo e iteraciones
C0 ← costo de la constructiva;  τ_max ← 1/(ρ·C0);  τ_min ← τ_max/(2n)
inicializar τ1, τ0, τ_ij y τ_ab en τ_max
mejor ← ∅
mientras no se cumpla la parada (tiempo o iteraciones):
    calcular los pesos τ^α · η^β de la iteración
    para cada hormiga:
        abrir depósitos: Bernoulli(τ1/(τ1+τ0)); completar la cobertura por ruleta
        asignar los clientes (del más lejano al más cercano) con la ec. 1 entre los depósitos con capacidad
        para cada depósito: secuencia con la ec. 1 entre vecinos factibles (r_min ≤ V_i)
        aplicar los respaldos (a)–(d) a los clientes sin lugar
        cortar cada secuencia con P04b y evaluar
    s_ib ← mejor hormiga de la iteración
    si la versión es memética y la iteración es múltiplo de 10: s_ib ← VND(s_ib)
    si f(s_ib) < f(mejor): mejor ← s_ib;  actualizar τ_max y τ_min
    evaporar y depositar con s_ib (ec. 2); acotar en [τ_min, τ_max]
    registrar: mejor, media de la colonia, entropía de depósitos
devolver mejor
```

#### Parámetros

| Parámetro | Valor por defecto | Fuente | Malla de la etapa 7 |
|---|---|---|---|
| Hormigas | 20 | [10, 50] [TA p.247] | 10, 20, 30 |
| α, β | 1, 2 | Valores sin respaldo en las fuentes (02, anexo A) | (1, 2), (1, 3), (1, 5) |
| ρ | 0,05 | [0,01; 0,2] [TA p.247] | 0,02; 0,05; 0,1 |
| τ_max / τ_min | 2n | Propio (ACO05, por revisar) | — |
| Margen de cobertura de depósitos | 0,10 | P21 | — |
| Vecinos (listas de candidatos) | 25 | [HB03 p.275–276] | — |
| k (búsqueda local) | 10 | Como AG18 [TA p.390] | — |
| Parada | tiempo o iteraciones, el primero | [TA p.198–199] | — |
