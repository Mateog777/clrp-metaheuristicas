@echo off
REM ==========================================================================
REM  etapa4_lote.bat - Ejecucion larga de la etapa 4 (ACO MMAS), unos 115 min.
REM  Ejecutar desde la raiz del proyecto (donde estan src\, data\ y results\).
REM    Paso 1. Pruebas sin archivos (pruebas_aco.py).
REM    Paso 2. Instancias de desarrollo: ACO puro y memetico, 3 semillas, 60 s.
REM    Paso 3. Prueba independiente del riesgo R3, opcion (b): las mismas
REM            corridas con evaporacion propia de la feromona de depositos
REM            (rho = 0,01). No es parte del diseno; solo para decidir R3.
REM    Paso 4. Exploracion en las otras 8 instancias (60 s las pequenas, 180 s
REM            las medianas). Parametros por defecto: NO se usan para ajustar.
REM  Al final, results\etapa4_lote\resumen.txt tiene el codigo de salida de
REM  cada paso (0 = todo bien). Traer ese archivo y los CSV indicados.
REM ==========================================================================
setlocal
set SAL=results\etapa4_lote
if not exist %SAL% mkdir %SAL%
echo Lote etapa 4 - inicio %date% %time% > %SAL%\resumen.txt

echo [1/4] Pruebas sin archivos...
python src\pruebas_aco.py > %SAL%\paso1_pruebas.txt 2>&1
echo Paso 1 (pruebas_aco.py): codigo %errorlevel% >> %SAL%\resumen.txt

echo [2/4] Desarrollo: puro y memetico...
python src\etapa4_aco.py --salida results\etapa4 --semillas 2026,1,2 --tiempo 60 --variantes puro,memetico > %SAL%\paso2_desarrollo.txt 2>&1
echo Paso 2 (desarrollo): codigo %errorlevel% >> %SAL%\resumen.txt

echo [3/4] Prueba R3 (b): evaporacion propia de depositos...
python src\etapa4_aco.py --salida results\etapa4_r3b --semillas 2026,1,2 --tiempo 60 --variantes puro_rd,memetico_rd --rho-depositos 0.01 --sin-reproduccion > %SAL%\paso3_r3b.txt 2>&1
echo Paso 3 (R3 opcion b): codigo %errorlevel% >> %SAL%\resumen.txt

echo [4/4] Exploracion en las otras 8 instancias...
python src\etapa4_aco.py --salida results\etapa4_exploracion --nombres mock_small_loose_clustered,mock_small_asym_depot_binding,mock_small_moderate,mock_small_asym_vehicle_binding,mock_small_tight,mock_medium_loose,mock_medium_moderate,mock_medium_tight --semillas 2026,1,2 --tiempo 60 --tiempo-medianas 180 --variantes puro,memetico --sin-reproduccion > %SAL%\paso4_exploracion.txt 2>&1
echo Paso 4 (exploracion): codigo %errorlevel% >> %SAL%\resumen.txt

echo Fin %date% %time% >> %SAL%\resumen.txt
type %SAL%\resumen.txt
endlocal
