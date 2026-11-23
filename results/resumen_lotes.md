# Resumen de los lotes de las etapas 3 y 4

## Etapa 3 (genético)

**Códigos de salida del lote**

    Inicio: 21/11/2026 23:21:11.04 
    Paso 1, pruebas_decodificador_ag: codigo 0 
    Paso 2, pruebas_genetico: codigo 0 
    Paso 3, exploracion pequenas: codigo 0 
    Paso 4, exploracion medianas: codigo 0 
    Fin: 22/11/2026  0:53:11.05 

**vnd_no_cercano** (% de clientes del VND fuera de su depósito abierto más cercano)

medium_loose: 8,59, medium_moderate: 7,68, medium_tight: 3,78, small_asym_depot_binding: 4,67, small_asym_vehicle_binding: 5,88, small_consolidation: 12,22, small_loose: 1,82, small_loose_clustered: 5,42, small_moderate: 13,12, small_tight: 3,89
Rango: 1,82 a 13,12 %

**Exploración del genético, pequeñas** (etapa3_exploracion_pequenas/genetico.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Gen. (mediana) | VND (mediana) | Colapso dep. (gen. mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_asym_depot_binding | puro | 3 | 4,69 | 4,33 | 5,18 | 3,74 | 12,19 | 12/12 | 3/3 | 2081 | 0 | 0 | 59,1 |
| small_asym_depot_binding | memetico | 3 | 1,47 | 1,07 | 2,19 | 3,74 | 12,19 | 11/12 | 3/3 | 50 | 230 | 0 | 41,7 |
| small_asym_vehicle_binding | puro | 3 | 12,35 | 11,44 | 13,76 | 5,30 | 24,42 | 14/14 | 3/3 | 1011 | 0 | 0 | 59,4 |
| small_asym_vehicle_binding | memetico | 3 | 2,82 | 1,75 | 3,74 | 5,30 | 24,42 | 14/14 | 3/3 | 20 | 85 | 0 | 43,2 |
| small_loose_clustered | puro | 3 | 6,24 | 5,41 | 6,85 | 11,73 | 99,63 | 5/5 | 3/3 | 2463 | 0 | 27 | 58,8 |
| small_loose_clustered | memetico | 3 | 1,36 | 1,22 | 1,64 | 11,73 | 99,63 | 5/5 | 3/3 | 100 | 496 | 50 | 59,1 |
| small_moderate | puro | 3 | 9,26 | 7,99 | 9,96 | 10,60 | 34,68 | 11/11 | 3/3 | 1352 | 0 | 114 | 58,9 |
| small_moderate | memetico | 3 | 0,65 | 0,23 | 1,04 | 10,60 | 34,68 | 11/11 | 3/3 | 50 | 244 | -- | 49,4 |
| small_tight | puro | 3 | 10,42 | 9,89 | 10,96 | 5,41 | 17,51 | 14/13 | 3/3 | 990 | 0 | 0 | 59,6 |
| small_tight | memetico | 3 | 4,43 | 4,10 | 4,68 | 5,41 | 17,51 | 15/13 | 3/3 | 30 | 109 | 0 | 52,3 |

**Exploración del genético, medianas** (etapa3_exploracion_medianas/genetico.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | Gen. (mediana) | VND (mediana) | Colapso dep. (gen. mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_loose | puro | 3 | 8,83 | 7,91 | 10,13 | 5,94 | 34,23 | 14/14 | 3/3 | 2463 | 0 | 139 | 179,6 |
| medium_loose | memetico | 3 | -0,30 | -1,47 | 0,34 | 5,94 | 34,23 | 12/14 | 3/3 | 50 | 204 | 54 | 162,5 |
| medium_moderate | puro | 3 | 9,44 | 8,87 | 9,97 | 0,52 | 31,08 | 18/21 | 3/3 | 1337 | 0 | 84 | 178,5 |
| medium_moderate | memetico | 3 | -1,71 | -2,03 | -1,45 | 0,52 | 31,08 | 17/21 | 3/3 | 20 | 75 | -- | 165,8 |
| medium_tight | puro | 3 | 10,27 | 10,04 | 10,52 | 5,77 | 14,43 | 27/26 | 3/3 | 1190 | 0 | 0 | 178,7 |
| medium_tight | memetico | 3 | 3,10 | 2,85 | 3,36 | 5,77 | 14,43 | 26/26 | 3/3 | 10 | 41 | 0 | 142,0 |

## Etapa 4 (ACO)

**Códigos de salida del lote**

    Lote etapa 4 - inicio 22/11/2026  0:43:21.45 
    Paso 1 (pruebas_aco.py): codigo 0 
    Paso 2 (desarrollo): codigo 0 
    Paso 3 (R3 opcion b): codigo 0 
    Paso 4 (exploracion): codigo 0 
    Fin 22/11/2026  2:34:00.86 

**Pruebas sin archivos (paso 1)**

       A4 preservaci�n (reto): OK | 1000 hormigas en 20 instancias; inv�lidas 0, descartadas 0; respaldos {'final_secuencia': 4998, 'ruta_con_holgura': 2, 'ffd': 2, 'apertura': 0}
       A4 preservaci�n (ajustadas): OK | 1000 hormigas en 20 instancias; inv�lidas 0, descartadas 0; respaldos {'final_secuencia': 2552, 'ruta_con_holgura': 86, 'ffd': 92, 'apertura': 0}
       B1-B3: OK | mejora media sobre la constructiva 0.2 % (30 iteraciones, 8 hormigas) | reproducciones: [366, '10+5 VND', 312, '24+12 VND', 357, '18+9 VND', 146, '16+8 VND'] | VND: 34
    A: OK
    B: OK
    C: OK

**Reproducción y comprobaciones (pasos 2 a 4)**

  paso2_desarrollo.txt:
    Comprobaciones: OK
  paso3_r3b.txt:
    Comprobaciones: OK
  paso4_exploracion.txt:
    Comprobaciones: OK

**Desarrollo** (etapa4/aco.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It. (mediana) | ms/it. | VND (mediana) | Entropía<0,2 (it. mediana) | Descartadas | Con respaldo (%) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_consolidation | puro | 3 | 4,24 | 3,78 | 4,50 | 8,84 | 35,84 | 3/3 | 3/3 | 25876 | 2,3 | 0 | 71 | 0 | 7,2 | 28,7 |
| small_consolidation | memetico | 3 | 1,29 | 0,83 | 1,72 | 8,84 | 35,84 | 3/3 | 3/3 | 15740 | 2,4 | 1574 | 70 | 0 | 4,9 | 20,7 |
| small_loose | puro | 3 | 4,30 | 3,26 | 5,65 | 8,25 | 21,15 | 7/7 | 3/3 | 8253 | 7,6 | 0 | 130 | 0 | 7,9 | 43,9 |
| small_loose | memetico | 3 | -0,40 | -1,28 | 0,06 | 8,25 | 21,15 | 6/7 | 3/3 | 6810 | 4,1 | 681 | 89 | 0 | 27,7 | 17,7 |

**Prueba de R3, opción (b)** (etapa4_r3b/aco.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It. (mediana) | ms/it. | VND (mediana) | Entropía<0,2 (it. mediana) | Descartadas | Con respaldo (%) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_consolidation | puro_rd | 3 | 4,77 | 4,40 | 5,12 | 8,84 | 35,84 | 3/3 | 3/3 | 25939 | 2,2 | 0 | 333 | 0 | 1,9 | 31,7 |
| small_consolidation | memetico_rd | 3 | 1,89 | 1,15 | 2,48 | 8,84 | 35,84 | 3/3 | 3/3 | 15210 | 2,3 | 1520 | 322 | 0 | 2,6 | 28,0 |
| small_loose | puro_rd | 3 | 3,29 | 2,85 | 4,01 | 8,25 | 21,15 | 7/7 | 3/3 | 12156 | 4,6 | 0 | 451 | 0 | 3,4 | 31,8 |
| small_loose | memetico_rd | 3 | -0,17 | -0,24 | -0,06 | 8,25 | 21,15 | 6/7 | 3/3 | 7200 | 3,3 | 720 | 385 | 0 | 5,9 | 28,2 |

**Exploración** (etapa4_exploracion/aco.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It. (mediana) | ms/it. | VND (mediana) | Entropía<0,2 (it. mediana) | Descartadas | Con respaldo (%) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_loose | puro | 3 | 3,66 | 3,20 | 4,07 | 5,94 | 34,23 | 11/14 | 3/3 | 14476 | 12,5 | 0 | 118 | 0 | 9,5 | 133,2 |
| medium_loose | memetico | 3 | -2,62 | -2,97 | -2,09 | 5,94 | 34,23 | 11/14 | 3/3 | 2660 | 10,1 | 266 | 103 | 0 | 12,9 | 161,7 |
| medium_moderate | puro | 3 | 3,06 | 2,83 | 3,42 | 0,52 | 31,08 | 19/21 | 3/3 | 11889 | 16,8 | 0 | 107 | 0 | 59,7 | 113,5 |
| medium_moderate | memetico | 3 | -3,17 | -3,25 | -3,05 | 0,52 | 31,08 | 19/21 | 3/3 | 1290 | 15,0 | 129 | 100 | 0 | 90,7 | 140,5 |
| medium_tight | puro | 3 | 8,67 | 8,52 | 8,82 | 5,77 | 14,43 | 28/26 | 3/3 | 8733 | 20,6 | 0 | 64 | 0 | 49,8 | 177,4 |
| medium_tight | memetico | 3 | 4,11 | 3,63 | 4,79 | 5,77 | 14,43 | 27/26 | 3/3 | 940 | 18,6 | 94 | 65 | 0 | 81,0 | 138,9 |
| small_asym_depot_binding | puro | 3 | 3,03 | 2,71 | 3,53 | 3,74 | 12,19 | 12/12 | 3/3 | 10082 | 6,0 | 0 | 62 | 0 | 0,0 | 56,3 |
| small_asym_depot_binding | memetico | 3 | 0,26 | 0,13 | 0,33 | 3,74 | 12,19 | 12/12 | 3/3 | 3960 | 5,6 | 396 | 61 | 0 | 0,0 | 39,3 |
| small_asym_vehicle_binding | puro | 3 | 4,63 | 4,06 | 5,12 | 5,30 | 24,42 | 14/14 | 3/3 | 8202 | 7,5 | 0 | 63 | 0 | 80,4 | 58,4 |
| small_asym_vehicle_binding | memetico | 3 | 0,67 | 0,57 | 0,77 | 5,30 | 24,42 | 14/14 | 3/3 | 2490 | 7,1 | 249 | 62 | 0 | 86,0 | 39,9 |
| small_loose_clustered | puro | 3 | 3,38 | 3,17 | 3,57 | 11,73 | 99,63 | 5/5 | 3/3 | 20934 | 2,9 | 0 | 80 | 0 | 0,5 | 24,5 |
| small_loose_clustered | memetico | 3 | 1,11 | 0,79 | 1,34 | 11,73 | 99,63 | 5/5 | 3/3 | 5700 | 3,6 | 570 | 73 | 0 | 0,9 | 33,0 |
| small_moderate | puro | 3 | 2,53 | 2,17 | 2,80 | 10,60 | 34,68 | 11/11 | 3/3 | 9005 | 7,0 | 0 | 98 | 0 | 21,9 | 40,1 |
| small_moderate | memetico | 3 | -0,46 | -0,70 | -0,26 | 10,60 | 34,68 | 10/11 | 3/3 | 3206 | 6,3 | 320 | 106 | 0 | 25,4 | 42,8 |
| small_tight | puro | 3 | 7,33 | 7,05 | 7,78 | 5,41 | 17,51 | 15/13 | 3/3 | 7752 | 7,7 | 0 | 63 | 0 | 60,8 | 39,1 |
| small_tight | memetico | 3 | 2,57 | 2,37 | 2,70 | 5,41 | 17,51 | 14/13 | 3/3 | 2960 | 5,9 | 296 | 62 | 0 | 73,7 | 46,4 |
