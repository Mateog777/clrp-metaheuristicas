@echo off
REM =============================================================================
REM  etapa6_diagnostico.bat - Repite los pasos de diagnostico de la etapa 6
REM
REM  Va en la RAIZ del proyecto (como los lotes anteriores) y se ejecuta desde
REM  ahi, con doble clic. Usa el generador del reto que ya tienes en tu
REM  repositorio (paquete smio_clrp), el mismo con el que corre el verificador.
REM  No necesita archivos YAML ni instalar nada nuevo.
REM  Antes de ejecutarlo, copia src\generar_diagnostico.py a la carpeta src.
REM  Pasos (unos 55 min; el paso 6 es opcional, unos 18 min):
REM    Paso 2  genera las 4 instancias de diagnostico en data\diagnostico
REM    Paso 4  VNS en las instancias de diagnostico (clientes y rutas, 3 semillas)
REM    Paso 6  tabu adaptativa en las mismas instancias (referencia)
REM  Las salidas reemplazan las del lote del 23 de noviembre en
REM  results\etapa6_lote, y al final se regenera results\resumen_etapa6.md.
REM
REM  Uso de IA: generado con asistencia de Claude (Anthropic, Claude Opus 5.5).
REM =============================================================================
setlocal
chcp 65001 > nul
set PYTHONIOENCODING=utf-8
set L=results\etapa6_lote
if not exist %L% mkdir %L%
echo. >> %L%\resumen.txt
echo Lote etapa 6 (diagnostico) - inicio %date% %time% >> %L%\resumen.txt

python src\generar_diagnostico.py --salida data\diagnostico > %L%\paso2_generar_diagnostico.txt 2>&1
set COD=%ERRORLEVEL%
echo Paso 2 (instancias de diagnostico): codigo %COD% >> %L%\resumen.txt
type %L%\paso2_generar_diagnostico.txt
if not "%COD%"=="0" (
    echo.
    echo El paso 2 fallo: arriba esta el mensaje. No se corren los pasos 4 y 6.
    goto fin
)

python src\etapa6_vns.py --instancias data\diagnostico --hexaly data\hexaly --nombres todas --tiempo 60 --tiempo-medianas 180 --variantes clientes,rutas --salida results\etapa6_diagnostico > %L%\paso4_diagnostico.txt 2>&1
echo Paso 4 (diagnostico): codigo %ERRORLEVEL% >> %L%\resumen.txt

python src\etapa5_tabu.py --instancias data\diagnostico --hexaly data\hexaly --nombres todas --tiempo 60 --tiempo-medianas 180 --variantes adaptativa --sin-reproduccion --salida results\etapa6_tabu_diagnostico > %L%\paso6_tabu_diagnostico.txt 2>&1
echo Paso 6 (tabu en diagnostico, opcional): codigo %ERRORLEVEL% >> %L%\resumen.txt

:fin
echo Lote etapa 6 (diagnostico) - fin %date% %time% >> %L%\resumen.txt
python src\resumen_etapa6.py
type %L%\resumen.txt
pause
endlocal
