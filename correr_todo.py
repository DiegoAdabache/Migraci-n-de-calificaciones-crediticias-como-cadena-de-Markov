# -*- coding: utf-8 -*-
"""
Corre todos los scripts del proyecto en orden (01 a 06) y se detiene si alguno falla.

markov_credito.py no lleva número: es la biblioteca de funciones que importan los demás
(Python no permite importar un archivo cuyo nombre empieza con un dígito).
Se corre desde la carpeta del proyecto. Tarda menos de un minuto.
"""

import subprocess
import sys

scripts = ["01_paso1_chapman_kolmogorov.py",   # paso 1: prueba de Chapman-Kolmogorov (tablas)
           "02_paso1_figuras.py",              # paso 1: figuras
           "03_paso2_matriz_fundamental.py",   # paso 2: cadena absorbente (tablas)
           "04_paso2_figuras.py",              # paso 2: figuras
           "05_paso3_tiempo_continuo.py",      # paso 3: tiempo continuo (tablas)
           "06_paso3_figuras.py"]              # paso 3: figuras

for s in scripts:
    print("=" * 70, flush=True)
    print("Corriendo", s, flush=True)
    print("=" * 70, flush=True)
    resultado = subprocess.run([sys.executable, s])   # el mismo Python con el que se abrió este archivo
    if resultado.returncode != 0:
        print("Falló", s, "- se detiene aquí")
        sys.exit(1)
print("Listo: tablas en resultados/tablas y figuras en resultados/figuras")
