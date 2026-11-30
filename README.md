# CLRP del reto SMIO × Hexaly 2026 con cuatro metaheurísticas

Trabajo final de Optimización Heurística, Universidad Nacional de Colombia, sede Medellín, 2026-2. Autor: Mateo Giraldo Gómez.

Algoritmo genético memético, colonia de hormigas MAX-MIN, búsqueda tabú y VNS para el problema de localización y ruteo con capacidades (CLRP) del reto SMIO × Hexaly 2026, comparados con las soluciones de Hexaly en las 10 instancias de práctica.

[![Abrir en Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Mateog777/clrp-metaheuristicas/blob/main/CLRP_metaheuristicas.ipynb)

## Qué hay en el repositorio

```
CLRP_metaheuristicas.ipynb   entregable: base común, movimientos, constructiva, VND, las cuatro
                             metaheurísticas y la ejecución de los experimentos y del análisis
clrp_apoyo/                  lo que no es parte de los algoritmos y el cuaderno importa:
  entorno.py                   versiones y equipo, huellas de las instancias, instancias de ajuste
  banco.py                     banco de experimentos, puntos de control y medidor de avance
  visor.py                     visor en vivo de la mejor solución y su convergencia
  analisis.py                  tablas, figuras y pruebas de Friedman y Wilcoxon
data/instances/              las 10 instancias de práctica (CC0, del repositorio oficial del reto)
data/ajuste/                 las 5 instancias de ajuste (generadas con el generador oficial)
data/hexaly/                 las soluciones de Hexaly de la página de práctica (para comparar depósitos)
resultados/                  CSV de corridas, soluciones, convergencias, tablas y figuras
puntos_control/              un archivo por corrida terminada (para reanudar y volver a recopilar)
desarrollo/                  herramientas de desarrollo, fuera del entregable:
  modulos/                     módulos de las etapas 1 a 6, de los que sale el código del cuaderno
  ensamblar_cuaderno.py        arma el cuaderno a partir de modulos/ y textos/
  equivalencia.py              comprueba que el cuaderno da los mismos resultados que los módulos
                               (requiere `pip install nbclient`, solo para esa prueba)
  textos/                      celdas de texto y de código nuevo del cuaderno
requirements.txt             versiones exactas
```

El estado del proyecto al cerrar las etapas 1 a 6 (scripts de cada etapa, pruebas y resultados de los lotes) se conserva en la etiqueta `etapas-1-a-6` del repositorio.

Las metaheurísticas están completas en el cuaderno, como piden las pautas del curso. El paquete `clrp_apoyo` recibe del cuaderno las funciones que necesita (leer, correr, verificar), así que no duplica código de los algoritmos.

## Cómo ejecutar

**En Colab.** Abrir el cuaderno con el botón de arriba y ejecutar todo. La sección 1 clona este repositorio e instala las versiones exactas; si cambia alguna, la sesión se reinicia sola y basta volver a ejecutar todo. Para que Colab pueda clonarlo, el repositorio debe ser público.

**En el equipo local (VS Code).**

```
git clone https://github.com/Mateog777/clrp-metaheuristicas.git
cd clrp-metaheuristicas
pip install -r requirements.txt
```

Abrir `CLRP_metaheuristicas.ipynb` desde la raíz del repositorio y elegir el intérprete de Python donde se instaló `requirements.txt` (VS Code pide instalar `ipykernel` la primera vez). El modo se elige en la sección 1 (`MODO`): `demo` (corrida corta de cada metaheurística con el visor), `ajuste` (etapa 7), `final` (etapa 8), `analisis` (rehace tablas y figuras desde los puntos de control) o `reproducir` (repite corridas guardadas con su semilla y sus iteraciones).

Para las ejecuciones largas: desactivar la suspensión y la hibernación, pausar las actualizaciones automáticas y dejar el equipo conectado.

## Puntos de control y resultados

Cada corrida es la combinación (metaheurística, configuración, instancia, semilla). Al terminar, el banco de experimentos:

1. verifica la solución con el verificador propio y con el oficial;
2. escribe su punto de control en `puntos_control/<experimento>/`, un archivo por corrida con todos sus datos;
3. agrega su fila a `resultados/<experimento>/corridas.csv` y guarda la solución en el formato del reto en `resultados/<experimento>/soluciones/`.

La curva de convergencia de cada corrida (iteración, segundos y mejor costo cada vez que mejora) queda en su punto de control. Mientras corre, un medidor muestra el avance y lo copia en `resultados/<experimento>/progreso.txt`; si no cambia en más de dos minutos, la ejecución se detuvo.

Si la ejecución se interrumpe, al volver a ejecutar se saltan las corridas que ya tienen punto de control. El CSV se puede volver a recopilar en cualquier momento desde los puntos de control, y las tablas y figuras se generan siempre desde el CSV.

## Fuentes

- Generador y verificador oficial del reto (MIT; instancias CC0): https://github.com/eduardosalaz/smio_hexaly_challenge_26_generator, commit `450520c`, sin modificaciones.
- Soluciones de Hexaly: página de práctica del reto (https://app.smiochallenge.com/practice).
- NumPy, Numba, SciPy y Matplotlib, en las versiones de `requirements.txt`, sin modificaciones.
- Uso de IA: código generado con asistencia de Claude (Anthropic, modelo Claude Opus 5.5); NotebookLM (Google) para organizar la bibliografía del curso. Detalle en la portada del cuaderno.
