# Resumen del lote de la etapa 5 (búsqueda tabú)

**Códigos de salida del lote**

    Lote etapa 5 - inicio 22/11/2026 18:29:03.06 
    Paso 1 (pruebas_tabu.py): codigo 0 
    Paso 2a (pruebas_movimientos.py): codigo 0 
    Paso 2b (pruebas_vnd.py): codigo 0 
    Paso 3 (desarrollo): codigo 0 
    Paso 4 (exploracion pequenas): codigo 1 
    Paso 5 (exploracion medianas): codigo 0 

**Pruebas (pasos 1 y 2)**

    A1-A2. Recorridos optimizados = referencia (estados factibles e infactibles)
       5120 comparaciones de recorridos compartidos y 640 del núcleo tabú: OK, idénticos
       instancias donde la adaptativa alterna entre factible e infactible: 9 de 9
       aleatoria_200: 1460 iteraciones -> OK, idéntica
       aleatoria_201: 1573 iteraciones -> OK, idéntica
       aleatoria_202: 611 iteraciones -> OK, idéntica
       2 corridas de 120 iteraciones: OK, idénticas
    A: OK
    B: OK
    C: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
        3. recorrido compilado = enumeración: OK
    relocate  aleatorios 10/10 | factibles+oficial 10/10 | recorrido 10/10
    swap      aleatorios 10/10 | factibles+oficial 10/10 | recorrido 10/10
    2opt      aleatorios 10/10 | factibles+oficial 10/10 | recorrido 10/10
    2opt_estrella aleatorios 10/10 | factibles+oficial 10/10 | recorrido 10/10
    deposito  aleatorios 10/10 | factibles+oficial 10/10 | recorrido 10/10
    A: OK
    B: OK
    C: OK

**Línea base, reproducción y comprobaciones (pasos 3 a 5)**

paso3_desarrollo.txt:
    Línea base de la etapa 2: 6 de 6 costos del VND idénticos
    Reproducción de la primera corrida adaptativa con 64668 iteraciones: OK, idéntica (39.9 s)
    Comprobaciones: OK
paso4_exploracion_pequenas.txt:
    Comprobaciones: 1 FALLOS
       - mock_small_asym_depot_binding estricta 2026: no supera al VND
paso5_exploracion_medianas.txt:
    Comprobaciones: OK

**Búsqueda tabú, desarrollo** (etapa5/tabu.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It./s (media) | % infact. | Racha media | λQ/λW/λV (med.) | Config. dep. (mediana) | Divers. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_consolidation | adaptativa | 3 | 1,74 | 1,61 | 1,93 | 8,84 | 35,84 | 3/3 | 3/3 | 1116 | 64,6 | 32,2 | 128/1/1 | 19 | 127 | 24,1 |
| small_consolidation | estricta | 3 | 0,85 | 0,63 | 1,29 | 8,84 | 35,84 | 3/3 | 3/3 | 1173 | 0,0 | 70377,3 | 0/0/0 | 16 | 139 | 33,7 |
| small_loose | adaptativa | 3 | -0,06 | -0,58 | 0,77 | 8,25 | 21,15 | 6/7 | 3/3 | 521 | 56,2 | 16,7 | 64/1/1 | 60 | 54 | 19,6 |
| small_loose | estricta | 3 | 2,00 | 1,49 | 2,54 | 8,25 | 21,15 | 6/7 | 3/3 | 632 | 0,0 | 37953,0 | 0/0/0 | 76 | 64 | 46,5 |

**Búsqueda tabú, exploración, pequeñas** (etapa5_exploracion_pequenas/tabu.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It./s (media) | % infact. | Racha media | λQ/λW/λV (med.) | Config. dep. (mediana) | Divers. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small_asym_depot_binding | adaptativa | 3 | 0,29 | -0,14 | 0,73 | 3,74 | 12,19 | 11/12 | 3/3 | 517 | 70,7 | 18,5 | 64/4/1 | 7 | 56 | 36,2 |
| small_asym_depot_binding | estricta | 3 | 3,56 | 3,36 | 3,83 | 3,74 | 12,19 | 12/12 | 3/3 | 517 | 0,0 | 31043,7 | 0/0/0 | 1 | 61 | 0,0 |
| small_asym_vehicle_binding | adaptativa | 3 | 0,89 | 0,06 | 1,95 | 5,30 | 24,42 | 13/14 | 3/3 | 460 | 78,7 | 50,1 | 244/1/1024 | 14 | 51 | 21,0 |
| small_asym_vehicle_binding | estricta | 3 | 3,12 | 1,89 | 3,87 | 5,30 | 24,42 | 14/14 | 3/3 | 457 | 0,0 | 27430,0 | 0/0/0 | 1 | 51 | 11,4 |
| small_loose_clustered | adaptativa | 3 | 4,48 | 3,69 | 4,97 | 11,73 | 99,63 | 5/5 | 3/3 | 678 | 60,7 | 15,9 | 32/1/1 | 23 | 81 | 18,0 |
| small_loose_clustered | estricta | 3 | 8,49 | 6,93 | 10,94 | 11,73 | 99,63 | 5/5 | 3/3 | 662 | 0,0 | 39736,0 | 0/0/0 | 16 | 77 | 8,4 |
| small_moderate | adaptativa | 3 | -0,29 | -0,48 | -0,12 | 10,60 | 34,68 | 9/11 | 3/3 | 486 | 53,1 | 17,5 | 32/1/1 | 66 | 53 | 33,3 |
| small_moderate | estricta | 3 | 1,71 | -0,14 | 3,15 | 10,60 | 34,68 | 9/11 | 3/3 | 501 | 0,0 | 30065,3 | 0/0/0 | 75 | 52 | 49,4 |
| small_tight | adaptativa | 3 | 0,45 | -0,50 | 1,25 | 5,41 | 17,51 | 12/13 | 3/3 | 416 | 84,2 | 36,8 | 128/32/256 | 31 | 46 | 41,5 |
| small_tight | estricta | 3 | 3,78 | 3,29 | 4,67 | 5,41 | 17,51 | 14/13 | 3/3 | 399 | 0,0 | 23944,3 | 0/0/0 | 4 | 46 | 24,5 |

**Búsqueda tabú, exploración, medianas** (etapa5_exploracion_medianas/tabu.csv)

| Instancia | Variante | Corr. | Brecha media | mín | máx | VND | Constr. | Dep. mejor/Hex. | Factibles | It./s (media) | % infact. | Racha media | λQ/λW/λV (med.) | Config. dep. (mediana) | Divers. (mediana) | Mejor a los s (media) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| medium_loose | adaptativa | 3 | -0,57 | -0,70 | -0,38 | 5,94 | 34,23 | 11/14 | 3/3 | 223 | 64,4 | 20,5 | 64/2/1 | 158 | 71 | 144,7 |
| medium_loose | estricta | 3 | 2,56 | 1,25 | 3,27 | 5,94 | 34,23 | 11/14 | 3/3 | 217 | 0,0 | 39138,7 | 0/0/0 | 39 | 73 | 88,6 |
| medium_moderate | adaptativa | 3 | -5,15 | -5,39 | -4,93 | 0,52 | 31,08 | 16/21 | 3/3 | 150 | 63,8 | 23,4 | 64/1/2 | 172 | 47 | 99,3 |
| medium_moderate | estricta | 3 | -3,80 | -4,28 | -3,23 | 0,52 | 31,08 | 16/21 | 3/3 | 184 | 0,0 | 33148,3 | 0/0/0 | 145 | 56 | 137,5 |
| medium_tight | adaptativa | 3 | -0,45 | -1,27 | 0,63 | 5,77 | 14,43 | 25/26 | 3/3 | 109 | 80,8 | 56,0 | 128/64/1024 | 167 | 34 | 131,3 |
| medium_tight | estricta | 3 | 5,31 | 4,43 | 6,01 | 5,77 | 14,43 | 27/26 | 3/3 | 108 | 0,0 | 19353,7 | 0/0/0 | 2 | 38 | 14,0 |
