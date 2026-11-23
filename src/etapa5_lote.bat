@echo off
REM ===========================================================================
REM  etapa5_lote.bat - Ejecucion larga de la etapa 5 (busqueda tabu)
REM  Ejecutar desde la raiz del proyecto:  src\etapa5_lote.bat
REM  Duracion estimada: 1 h 45 min a 2 h.
REM    Paso 1: pruebas_tabu.py (nucleos, corridas, compilado = Python)
REM    Paso 2: pruebas de movimientos y del VND (cambio clrp_movimientos.py, T1)
REM    Paso 3: desarrollo (2 instancias, 3 semillas, 60 s) + comparacion con la
REM            linea base de la etapa 2 + reproduccion (AG03)
REM    Paso 4: exploracion, 5 pequenas (60 s, 3 semillas, parametros por defecto)
REM    Paso 5: exploracion, 3 medianas (180 s, 3 semillas, parametros por defecto)
REM    Paso 6: resumen compacto en results\resumen_etapa5.md
REM  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
REM ===========================================================================
setlocal
set PYTHONIOENCODING=utf-8
set L=results\etapa5_lote
if not exist %L% mkdir %L%
echo Lote etapa 5 - inicio %date% %time% > %L%\resumen.txt

python src\pruebas_tabu.py > %L%\paso1_pruebas_tabu.txt 2>&1
echo Paso 1 (pruebas_tabu.py): codigo %errorlevel% >> %L%\resumen.txt

python src\pruebas_movimientos.py --instancias data\instances --hexaly data\hexaly > %L%\paso2_pruebas_base.txt 2>&1
echo Paso 2a (pruebas_movimientos.py): codigo %errorlevel% >> %L%\resumen.txt
python src\pruebas_vnd.py >> %L%\paso2_pruebas_base.txt 2>&1
echo Paso 2b (pruebas_vnd.py): codigo %errorlevel% >> %L%\resumen.txt

python src\etapa5_tabu.py --instancias data\instances --hexaly data\hexaly --salida results\etapa5 --semillas 2026,1,2 --tiempo 60 --linea-base results\etapa2\linea_base.csv > %L%\paso3_desarrollo.txt 2>&1
echo Paso 3 (desarrollo): codigo %errorlevel% >> %L%\resumen.txt

python src\etapa5_tabu.py --instancias data\instances --hexaly data\hexaly --salida results\etapa5_exploracion_pequenas --nombres mock_small_loose_clustered,mock_small_asym_depot_binding,mock_small_moderate,mock_small_asym_vehicle_binding,mock_small_tight --semillas 2026,1,2 --tiempo 60 --sin-reproduccion > %L%\paso4_exploracion_pequenas.txt 2>&1
echo Paso 4 (exploracion pequenas): codigo %errorlevel% >> %L%\resumen.txt

python src\etapa5_tabu.py --instancias data\instances --hexaly data\hexaly --salida results\etapa5_exploracion_medianas --nombres mock_medium_loose,mock_medium_moderate,mock_medium_tight --semillas 2026,1,2 --tiempo 180 --sin-reproduccion > %L%\paso5_exploracion_medianas.txt 2>&1
echo Paso 5 (exploracion medianas): codigo %errorlevel% >> %L%\resumen.txt

python src\resumen_etapa5.py >> %L%\resumen.txt 2>&1
echo Fin %date% %time% >> %L%\resumen.txt
type %L%\resumen.txt
endlocal
