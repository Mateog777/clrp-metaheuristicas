# Resumen del lote de la etapa 6 (VNS)

**Códigos de salida del lote**

    Lote etapa 6 - inicio 23/11/2026  2:35:10.75 
    Paso 1 (pruebas_vns.py): codigo 0 
    Paso 2 (instancias de diagnostico): codigo 1 
    Paso 3 (desarrollo): codigo 0 
    Paso 4 (diagnostico): codigo 1 
    Paso 5 (exploracion): codigo 0 
    Paso 6 (tabu en diagnostico, opcional): codigo 1 
    Lote etapa 6 - fin 23/11/2026  3:36:59.26 
     
    Lote etapa 6 (diagnostico) - inicio 26/11/2026 11:02:27.08 
    Paso 2: falta el generador (ver paso2_generar_diagnostico.txt) 
    Lote etapa 6 (diagnostico) - fin 26/11/2026 11:02:29.68 
     
    Lote etapa 6 (diagnostico) - inicio 26/11/2026 11:10:45.13 
    Paso 2 (instancias de diagnostico): codigo 0 
    Paso 4 (diagnostico): codigo 0 
    Paso 6 (tabu en diagnostico, opcional): codigo 0 
    Lote etapa 6 (diagnostico) - fin 26/11/2026 12:07:58.85 

**Pruebas (paso 1)**

       A1: 2000 clientes con candidatos de relocate y swap idénticos a la enumeración
       A2: 1769 intercambios de segmentos (de ellos 1503 infactibles) con delta = recálculo
       A3: 15 cierres reinsertando clientes correctos (220 sin espacio, rechazados)
       A5: 2000 sacudidas (0 fallidas) factibles, coherentes y con delta = recálculo
    A4. Caso diseñado: cerrar d2 con rutas completas (D21) -> exceso de V 1; reinsertando clientes -> factible (delta -59.40); sacudida N4 por rutas: 0 aplicada; por clientes: 1 aplicada
       ajustada_200: 433 iteraciones -> OK, idéntica
       aleatoria_201: 331 iteraciones -> OK, idéntica
       2 corridas de 60 iteraciones: OK, idénticas
    A: OK
    B: OK
    C: OK

**Instancias de diagnóstico (paso 2): huellas frente al entorno de Claude**

    diag_small_tight: generada en data\diagnostico\diag_small_tight.txt -> idéntica a la del entorno de Claude
    diag_small_asym_depot_binding: generada en data\diagnostico\diag_small_asym_depot_binding.txt -> idéntica a la del entorno de Claude
    diag_small_asym_vehicle_binding: generada en data\diagnostico\diag_small_asym_vehicle_binding.txt -> idéntica a la del entorno de Claude
    diag_medium_tight: generada en data\diagnostico\diag_medium_tight.txt -> idéntica a la del entorno de Claude
    Instancias de diagnóstico: OK
    diag_medium_tight.txt: idéntica
    diag_small_asym_depot_binding.txt: idéntica
    diag_small_asym_vehicle_binding.txt: idéntica
    diag_small_tight.txt: idéntica

**Reproducción, soluciones comprobadas y comprobaciones (pasos 3 a 6)**

paso3_desarrollo.txt:
    Soluciones comprobadas factibles durante la búsqueda (x' y x''): 282634
    Reproducción de la primera corrida 'clientes' con 10770 iteraciones: OK, idéntica (45.1 s)
    Comprobaciones: OK
paso4_diagnostico.txt:
    Soluciones comprobadas factibles durante la búsqueda (x' y x''): 258994
    Reproducción de la primera corrida 'clientes' con 2106 iteraciones: OK, idéntica (140.9 s)
    Comprobaciones: OK
paso5_exploracion.txt:
    Soluciones comprobadas factibles durante la búsqueda (x' y x''): 224214
    Reproducción de la primera corrida 'clientes' con 7033 iteraciones: OK, idéntica (299.5 s)
    Comprobaciones: OK
paso6_tabu_diagnostico.txt:
    Comprobaciones: OK

**VNS, desarrollo** (etapa6/vns.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Cambio vs VND % (media) | It./s (media) | Mejoras N1/N2/N3/N4 | % monto N4 | N4 fallida % | Config. vis./acep. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_consolidation | clientes | 3 | 0,20 | -0,02 | 0,31 | 8,84 | 35,84 | 3/3 | 3/3 | -7,88 | 192 | 12/18/26/4 | 1,1 | 0,0 | 4/1 | 12,5 |
| small_consolidation | rutas | 3 | 0,28 | 0,21 | 0,31 | 8,84 | 35,84 | 3/3 | 3/3 | -7,81 | 333 | 12/20/19/6 | 4,3 | 0,0 | 1/1 | 21,7 |
| small_loose | clientes | 3 | -1,28 | -1,77 | -0,91 | 8,25 | 21,15 | 6/7 | 3/3 | -8,80 | 64 | 37/45/41/12 | 19,6 | 0,0 | 10/3 | 33,6 |
| small_loose | rutas | 3 | -1,86 | -2,12 | -1,59 | 8,25 | 21,15 | 6/7 | 3/3 | -9,33 | 197 | 46/47/40/48 | 28,1 | 0,0 | 6/3 | 42,5 |

**VNS, diagnóstico** (etapa6_diagnostico/vns.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Cambio vs VND % (media) | It./s (media) | Mejoras N1/N2/N3/N4 | % monto N4 | N4 fallida % | Config. vis./acep. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diag_medium_tight | clientes | 3 | 66065,91 | 65456,07 | 66837,39 | -- | -- | 23/? | 3/3 | -7,88 | 12 | 130/145/135/18 | 20,4 | 0,0 | 50/6 | 175,4 |
| diag_medium_tight | rutas | 3 | 66721,90 | 66147,53 | 67624,91 | -- | -- | 23/? | 3/3 | -6,96 | 27 | 151/143/157/38 | 21,0 | 0,0 | 14/5 | 174,2 |
| diag_small_asym_depot_binding | clientes | 3 | 39262,16 | 39176,26 | 39320,66 | -- | -- | 10/? | 3/3 | -5,60 | 123 | 31/46/46/10 | 25,0 | 0,0 | 4/3 | 29,5 |
| diag_small_asym_depot_binding | rutas | 3 | 39835,06 | 39773,69 | 39896,29 | -- | -- | 11/? | 3/3 | -4,23 | 121 | 37/47/43/5 | 6,4 | 0,0 | 2/1 | 50,8 |
| diag_small_asym_vehicle_binding | clientes | 3 | 41511,16 | 41386,19 | 41639,71 | -- | -- | 14/? | 3/3 | -3,44 | 79 | 28/75/64/1 | 0,3 | 0,0 | 10/1 | 43,8 |
| diag_small_asym_vehicle_binding | rutas | 3 | 41288,66 | 41052,09 | 41419,29 | -- | -- | 13/? | 3/3 | -3,96 | 126 | 43/59/85/8 | 5,3 | 60,0 | 2/1 | 44,0 |
| diag_small_tight | clientes | 3 | 41772,96 | 41646,83 | 41969,83 | -- | -- | 14/? | 3/3 | -5,70 | 82 | 27/74/55/17 | 24,5 | 0,0 | 7/3 | 42,4 |
| diag_small_tight | rutas | 3 | 41751,92 | 41622,02 | 41820,42 | -- | -- | 14/? | 3/3 | -5,75 | 92 | 42/79/80/4 | 2,4 | 9,5 | 2/2 | 49,3 |

(Sin solución de Hexaly en alguna instancia: las columnas de brecha muestran el costo.)

**VNS, exploración** (etapa6_exploracion/vns.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Cambio vs VND % (media) | It./s (media) | Mejoras N1/N2/N3/N4 | % monto N4 | N4 fallida % | Config. vis./acep. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_loose | clientes | 3 | -2,58 | -2,98 | -2,03 | 5,94 | 34,23 | 12/14 | 3/3 | -8,03 | 30 | 128/123/121/20 | 16,3 | 0,0 | 44/4 | 169,8 |
| medium_moderate | clientes | 3 | -6,51 | -6,88 | -5,97 | 0,52 | 31,08 | 16/21 | 3/3 | -6,98 | 16 | 123/152/114/11 | 3,4 | 0,0 | 45/2 | 178,8 |
| medium_tight | clientes | 3 | -2,74 | -2,80 | -2,68 | 5,77 | 14,43 | 25/26 | 3/3 | -8,04 | 18 | 114/191/136/41 | 43,5 | 0,0 | 38/4 | 174,9 |
| small_asym_depot_binding | clientes | 3 | -0,97 | -1,15 | -0,63 | 3,74 | 12,19 | 12/12 | 3/3 | -4,54 | 87 | 58/56/69/8 | 5,5 | 0,0 | 9/1 | 48,7 |
| small_asym_vehicle_binding | clientes | 3 | -2,23 | -2,47 | -1,95 | 5,30 | 24,42 | 13/14 | 3/3 | -7,15 | 93 | 58/94/82/10 | 9,1 | 0,0 | 5/2 | 51,1 |
| small_loose_clustered | clientes | 3 | 0,42 | -0,14 | 0,88 | 11,73 | 99,63 | 5/5 | 3/3 | -10,10 | 94 | 51/74/58/27 | 50,3 | 0,0 | 4/1 | 52,3 |
| small_moderate | clientes | 3 | -0,36 | -1,22 | 0,23 | 10,60 | 34,68 | 9/11 | 3/3 | -9,90 | 63 | 43/77/45/16 | 28,4 | 0,0 | 20/1 | 51,3 |
| small_tight | clientes | 3 | -0,77 | -1,25 | -0,39 | 5,41 | 17,51 | 13/13 | 3/3 | -5,86 | 91 | 51/76/57/9 | 19,6 | 0,0 | 12/3 | 52,9 |

**Tabú adaptativa, diagnóstico (referencia)** (etapa6_tabu_diagnostico/tabu.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Cambio vs VND % (media) | It./s (media) | Config. dep. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| diag_medium_tight | adaptativa | 3 | 66931,87 | 66837,27 | 67079,27 | -- | -- | 22/? | 3/3 | -6,67 | 119 | 101 | 108,9 |
| diag_small_asym_depot_binding | adaptativa | 3 | 39355,23 | 38911,36 | 39650,36 | -- | -- | 10/? | 3/3 | -5,38 | 409 | 7 | 40,0 |
| diag_small_asym_vehicle_binding | adaptativa | 3 | 42517,71 | 42091,55 | 42777,39 | -- | -- | 13/? | 3/3 | -1,10 | 350 | 36 | 25,4 |
| diag_small_tight | adaptativa | 3 | 42754,50 | 42568,81 | 42853,41 | -- | -- | 14/? | 3/3 | -3,48 | 348 | 19 | 35,8 |

(Sin solución de Hexaly en alguna instancia: las columnas de brecha muestran el costo.)
