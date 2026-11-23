@echo off
REM ===========================================================================
REM  etapa3_lote.bat - Ejecucion larga de la etapa 3 (unos 95 minutos)
REM
REM  Copialo en la raiz del proyecto (junto a src, data y results) y ejecutalo:
REM      etapa3_lote.bat        (en cmd)
REM      .\etapa3_lote.bat      (en PowerShell)
REM  Antes: desactiva la suspension del equipo y dejalo conectado a la corriente;
REM  no uses el equipo para tareas pesadas mientras corre (afecta los tiempos).
REM
REM  Pasos (todos con codigo ya probado; solo cambia el numero de corridas):
REM   1. pruebas_decodificador_ag.py: repite las pruebas del paso 1 y agrega la
REM      columna vnd_no_cercano (cifra pendiente del informe). 1-3 min.
REM   2. pruebas_genetico.py: pruebas sin archivos del genetico. 1-2 min.
REM   3. etapa3_genetico.py en las 5 instancias pequenas que no son de
REM      desarrollo: 3 semillas, 60 s por corrida, puro y memetico. Unos 32 min.
REM   4. etapa3_genetico.py en las 3 medianas: 3 semillas, 180 s. Unos 60 min.
REM  Los pasos 3 y 4 son EXPLORATORIOS (parametros por defecto): sirven para
REM  detectar problemas antes de las etapas 7 y 8, no para ajustar parametros.
REM
REM  Resultado: results\etapa3_lote\resumen.txt (codigo 0 = OK en cada paso) y
REM  la consola de cada paso en results\etapa3_lote\*.txt.
REM ===========================================================================
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set LOTE=results\etapa3_lote
if not exist data\instances (
    echo No encuentro data\instances. Copia este archivo en la raiz del proyecto.
    exit /b 1
)
if not exist %LOTE% mkdir %LOTE%
set PEQ=mock_small_asym_depot_binding,mock_small_asym_vehicle_binding,mock_small_loose_clustered,mock_small_moderate,mock_small_tight
set MED=mock_medium_loose,mock_medium_moderate,mock_medium_tight
echo Inicio: %date% %time% > %LOTE%\resumen.txt

echo [1/4] %time% Pruebas del decodificador (1-3 min)
python src\pruebas_decodificador_ag.py --instancias data\instances --hexaly data\hexaly --salida results\etapa3 > %LOTE%\1_pruebas_decodificador.txt 2>&1
echo Paso 1, pruebas_decodificador_ag: codigo %errorlevel% >> %LOTE%\resumen.txt

echo [2/4] %time% Pruebas del genetico (1-2 min)
python src\pruebas_genetico.py > %LOTE%\2_pruebas_genetico.txt 2>&1
echo Paso 2, pruebas_genetico: codigo %errorlevel% >> %LOTE%\resumen.txt

echo [3/4] %time% Genetico en 5 instancias pequenas, 60 s por corrida (unos 32 min)
python src\etapa3_genetico.py --instancias data\instances --hexaly data\hexaly --salida results\etapa3_exploracion_pequenas --nombres "%PEQ%" --semillas 2026,1,2 --tiempo 60 > %LOTE%\3_exploracion_pequenas.txt 2>&1
echo Paso 3, exploracion pequenas: codigo %errorlevel% >> %LOTE%\resumen.txt

echo [4/4] %time% Genetico en 3 instancias medianas, 180 s por corrida (unos 60 min)
python src\etapa3_genetico.py --instancias data\instances --hexaly data\hexaly --salida results\etapa3_exploracion_medianas --nombres "%MED%" --semillas 2026,1,2 --tiempo 180 > %LOTE%\4_exploracion_medianas.txt 2>&1
echo Paso 4, exploracion medianas: codigo %errorlevel% >> %LOTE%\resumen.txt

echo Fin: %date% %time% >> %LOTE%\resumen.txt
echo.
echo ===== Resumen (codigo 0 = OK) =====
type %LOTE%\resumen.txt
echo.
findstr /C:"Comprobaciones" /C:"A: " /C:"B: " /C:"C: " /C:"D: " %LOTE%\*.txt
endlocal
