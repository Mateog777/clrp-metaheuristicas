### Diseño

Tomado de la versión extendida del material del informe (`informe_etapa6_vns.md`); las claves de las citas están en la sección Referencias.

#### Idea y clasificación

La búsqueda de vecindario variable (VNS) es una metaheurística de trayectoria propuesta por Mladenović y Hansen (artículo de 1997) [HB pp.152, 183; TA p.150]. Su principio es el cambio sistemático de vecindario: distintos vecindarios tienen distintos óptimos locales, así que cambiar de vecindario permite escapar de ellos [HB pp.145–146; TA p.150]. Usamos la **VNS general**, en la que la búsqueda local es un descenso por vecindarios variables (VND) [TA p.152, Alg. 2.13]; el Handbook la llama VNS/VND y la señala como la combinación de las aplicaciones más exitosas [HB p.148]. Es el contraste de la búsqueda tabú: escapa de los óptimos locales con sacudidas aleatorias y sin memoria. La estrategia de restricciones es el **rechazo**: la VNS nunca acepta ni visita una solución infactible [TA §1.5, p.49; OH-11, diap. 10–11].

#### Componentes

| Componente | Diseño en el CLRP | Respaldo |
|---|---|---|
| Solución inicial | Constructiva + VND (línea base de la etapa 2), con la misma semilla y dentro del tiempo de la corrida | Plan |
| Estructuras de sacudida | Cuatro, de tipos distintos e intensidad creciente: N₁ = s relocates, N₂ = s swaps, N₃ = s intercambios de segmentos de 1 a 3 clientes entre dos rutas, N₄ = una operación de depósito | Conjunto preseleccionado [HB p.146]; vecindarios de tipos distintos, como los nueve del ej. 2.35 [TA p.153]; plan |
| Sacudida | Punto al azar de N_k(x); en N₁–N₃ el cliente se mueve junto a uno de sus 25 vecinos, en otra ruta; s ~ U[1, 3] | Aleatoriedad contra ciclos [HB p.148]; listas de candidatos [HB pp.275–276]; granularidad e intensidad *propias* |
| N₄ (VNS02) | ABRIR j: pasan a j las rutas que ahorran acercándose (D21). CERRAR i: se quitan sus rutas y cada cliente, en orden aleatorio, se reinserta en la posición factible más barata de otro depósito abierto o en una ruta nueva; si alguno no cabe, se rechaza la sacudida. INTERCAMBIAR i → j = ABRIR j y CERRAR i | Búsqueda en el espacio de las localizaciones con reasignación posterior, como en el CPLP [HB pp.39, 41–42]; apertura y cierre en el SPLP [HB p.157]; regla de reinserción *propia* |
| Búsqueda local | VND de la etapa 2: relocate → swap → 2-opt → 2-opt\*, primera mejora, listas de vecinos y operaciones de depósito al agotarse; modo estricto | VND [TA p.151, Alg. 2.11; HB p.147] |
| Mover o no | Si f(x″) < f(x): x ← x″ y k ← 1; si no, k ← k + 1, y tras N₄ se vuelve a N₁ | [HB p.148; TA p.152]; plan |
| Rechazo en la sacudida | Cada movimiento se evalúa con su delta y se descarta si aumenta un exceso sobre Q, W_i o V_i; hasta 50 sorteos por movimiento; si ninguno es factible, la sacudida falla y se pasa a N_{k+1} | Rechazo [TA p.49; OH-11, diap. 10]; cota de 50 intentos *propia* |
| Filtro de N₄ | Se omiten los cierres e intercambios que dejan la capacidad efectiva abierta por debajo de la demanda | Condición necesaria de factibilidad (P21); no cambia qué soluciones se aceptan |
| Parada | Tiempo o iteraciones, el que llegue primero; reproducible por iteraciones | AG03 |

#### Pseudocódigo (formato de Bozorg-Haddad et al.)

```text
Algoritmo: VNS general con rechazo para el CLRP
Entrada: instancia, semilla, tiempo máximo, estructuras N1..N_kmax, intensidad [1, 3]
 1  x ← VND(constructiva);  k ← 1
 2  mientras no se cumpla el criterio de parada:
 3      s ← entero al azar en [1, 3]
 4      x′ ← punto al azar de N_k(x) con s movimientos factibles
            (cada movimiento que viola Q, W_i o V_i se descarta y se sortea otro, hasta 50 veces)
 5      si no se halló ningún movimiento factible:
 6          k ← k mod k_max + 1;  ir a 2                      ▷ sacudida fallida
 7      x″ ← VND(x′)                                          ▷ modo estricto, con operaciones de depósito
 8      si f(x″) < f(x):  x ← x″;  k ← 1                      ▷ mover y volver a N1
 9      si no:            k ← k mod k_max + 1                 ▷ siguiente vecindario; tras N_kmax, N1
10  devolver x                                                ▷ factible en todo momento

N4(x): elegir al azar una operación que conserve la cobertura de la demanda
    ABRIR j:            mover a j las rutas que ahorran, mientras quepan
    CERRAR i:           quitar las rutas de i; reinsertar cada cliente, en orden aleatorio,
                        en la posición factible más barata; si alguno no cabe, rechazar
    INTERCAMBIAR i→j:   ABRIR j y luego CERRAR i
```

#### Parámetros

| Parámetro | Valor por defecto | Origen |
|---|---|---|
| Estructuras (k_max) | N₁–N₄ (k_max = 4) | Plan; malla de la etapa 7: k_max ∈ {3, 4} |
| Intensidad s (N₁–N₃) | U[1, 3] movimientos | *Propio*; malla: [1, 3], [2, 5], [3, 8] |
| Largo de los segmentos (N₃) | 1 a 3 clientes | *Propio* |
| Sorteos antes de dar una sacudida por fallida | 50 | *Propio* |
| Listas de vecinos | 25 | D11 |
| Tiempo | 60 s (pequeñas), 180 s (medianas) | Plan |

Talbi señala que k_max es el único parámetro de la fase de sacudida: con valores grandes la VNS se parece a una búsqueda local con reinicios y con valores pequeños degenera en una búsqueda local simple [TA p.153].

#### Manejo de restricciones (para la comparación de las cuatro estrategias)

La VNS usa **rechazo**: cada solución x′ y x″ se comprueba factible y lo que no cabe se descarta. En los tres pasos del lote se comprobaron factibles 765 842 soluciones durante la búsqueda (282 634 en desarrollo, 224 214 en exploración y 258 994 en diagnóstico), sin ninguna infactible. El operador N₄ por clientes **no es reparación** [OH-11, diap. 12]: solo coloca clientes en posiciones factibles y, si alguno no cabe, la sacudida entera se descarta. La clase advierte que el rechazo sirve si el espacio factible es una parte razonable del espacio y que, si no, conduce a óptimos locales [OH-11, diap. 11; TA p.49]. En la VNS, la sacudida cumple ese papel de escape sin cruzar la zona infactible (ver la discusión).
