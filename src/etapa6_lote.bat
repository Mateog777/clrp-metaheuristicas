@echo off
REM =============================================================================
REM  etapa6_lote.bat - Lote de la etapa 6 (VNS) para el equipo del autor
REM
REM  Ejecutar desde la raiz del proyecto. Duracion estimada: unas 2 horas
REM  (los tiempos de las corridas son fijos: 60 s en las pequenas y 180 s en
REM  las medianas). El paso 6 es opcional (referencia de la tabu en las
REM  instancias de diagnostico, unos 18 min): se puede borrar.
REM    Paso 1  pruebas_vns.py (A, B, C)
REM    Paso 2  genera las instancias de diagnostico en data\diagnostico
REM            (requiere el generador: pip install -e "<repositorio>[generator]")
REM    Paso 3  desarrollo: 2 instancias, 3 semillas, variantes clientes y rutas
REM    Paso 4  diagnostico: 4 hermanas ajustadas, 3 semillas, clientes y rutas
REM    Paso 5  exploracion: las 8 instancias que no son de desarrollo, 3 semillas,
REM            solo la variante clientes (no se usan para ajustar parametros)
REM    Paso 6  (opcional) tabu adaptativa en las instancias de diagnostico
REM  Al final: python src\resumen_etapa6.py -> results\resumen_etapa6.md
REM
REM  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
REM =============================================================================
setlocal
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set L=results\etapa6_lote
if not exist %L% mkdir %L%
echo Lote etapa 6 - inicio %date% %time% > %L%\resumen.txt

python src\pruebas_vns.py > %L%\paso1_pruebas_vns.txt 2>&1
echo Paso 1 (pruebas_vns.py): codigo %ERRORLEVEL% >> %L%\resumen.txt

python -m smio_clrp.cli --config src\instancias_diagnostico.yaml --out data\diagnostico --skip-full-matrix > %L%\paso2_generar_diagnostico.txt 2>&1
echo Paso 2 (instancias de diagnostico): codigo %ERRORLEVEL% >> %L%\resumen.txt

python src\etapa6_vns.py --instancias data\instances --hexaly data\hexaly --salida results\etapa6 --variantes clientes,rutas > %L%\paso3_desarrollo.txt 2>&1
echo Paso 3 (desarrollo): codigo %ERRORLEVEL% >> %L%\resumen.txt

python src\etapa6_vns.py --instancias data\diagnostico --hexaly data\hexaly --nombres todas --tiempo 60 --tiempo-medianas 180 --variantes clientes,rutas --salida results\etapa6_diagnostico > %L%\paso4_diagnostico.txt 2>&1
echo Paso 4 (diagnostico): codigo %ERRORLEVEL% >> %L%\resumen.txt

python src\etapa6_vns.py --instancias data\instances --hexaly data\hexaly --nombres mock_small_loose_clustered,mock_small_asym_depot_binding,mock_small_moderate,mock_small_asym_vehicle_binding,mock_small_tight,mock_medium_loose,mock_medium_moderate,mock_medium_tight --tiempo 60 --tiempo-medianas 180 --variantes clientes --salida results\etapa6_exploracion > %L%\paso5_exploracion.txt 2>&1
echo Paso 5 (exploracion): codigo %ERRORLEVEL% >> %L%\resumen.txt

python src\etapa5_tabu.py --instancias data\diagnostico --hexaly data\hexaly --nombres todas --tiempo 60 --tiempo-medianas 180 --variantes adaptativa --sin-reproduccion --salida results\etapa6_tabu_diagnostico > %L%\paso6_tabu_diagnostico.txt 2>&1
echo Paso 6 (tabu en diagnostico, opcional): codigo %ERRORLEVEL% >> %L%\resumen.txt

echo Lote etapa 6 - fin %date% %time% >> %L%\resumen.txt
python src\resumen_etapa6.py
type %L%\resumen.txt
endlocal
