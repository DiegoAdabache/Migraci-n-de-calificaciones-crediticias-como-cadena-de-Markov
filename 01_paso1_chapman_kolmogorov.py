# -*- coding: utf-8 -*-
"""
Paso 1 del proyecto: prueba de Chapman-Kolmogorov.

Pregunta: ¿la matriz observada a n años es igual a P^n (P = matriz a 1 año)?
Si la cadena es de Markov y homogénea, P^(n) = P^n (ejercicio 4). Si los datos no
lo cumplen, falla la propiedad de Markov, la homogeneidad, o ambas.

Casos:
    Global 1981-2024 (principal, NR absorbente), n = 2, 3, 5, 7, 10, 15, 20
    Global con NR repartido (alternativo), mismos horizontes
    México 1997-2022 y México 1998-2020, n = 3, 5

Guarda en resultados/tablas:
    ck_detalle.csv        una fila por celda comparada
    ck_resumen.csv        error absoluto medio (MAE) por caso y horizonte
    ck_resumen.tex        la misma tabla para el reporte
    ck_default_global.tex default acumulado, modelo contra observado

Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 01 (el primero).
Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
"""

import numpy as np
import markov_credito as mc
import os

os.makedirs("resultados/tablas", exist_ok=True)   # crea la carpeta de salida si no existe

# Datos: diccionarios {n: matriz a n años}; la de n = 1 es P
glob = mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")
mx22 = mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)
mx20 = mc.leerMexico("datos/sp_mexico_transiciones.csv", 2020)

# Tratamiento alternativo: NR repartido en AMBOS lados (en P y en las observadas)
globRep = {}
for n in glob:
    globRep[n] = mc.repartirNR(glob[n])

# Cada caso: [nombre, matrices, horizontes que se comparan]
casos = [["Global 1981-2024", glob, [2, 3, 5, 7, 10, 15, 20]],
         ["Global (NR repartido)", globRep, [2, 3, 5, 7, 10, 15, 20]],
         ["México 1997-2022", mx22, [3, 5]],
         ["México 1998-2020", mx20, [3, 5]]]

# Todas las matrices deben ser estocásticas
for caso in casos:
    for n in caso[1]:
        if not mc.esEstocastica(caso[1][n]):
            print("Aviso: no es estocástica", caso[0], n)

# ---------------------------------------------------------------------------
# Comparación celda por celda y resumen
# ---------------------------------------------------------------------------
detalle = open("resultados/tablas/ck_detalle.csv", "w", encoding="utf-8")
detalle.write("fuente,horizonte_anios,de,a,modelo_pct,observado_pct,diferencia_pp\n")
filas = []      # cada fila: [fuente, n, todas, permanencia, default, NR, máximo, celda]

for caso in casos:
    nombre = caso[0]
    matrices = caso[1]
    P = matrices[1]
    for n in caso[2]:
        Pn = mc.potencia(P, n)
        d = mc.diferencias(P, matrices[n], n)
        for i in range(7):
            for j in range(len(P)):
                detalle.write(f"{nombre},{n},{mc.vivos[i]},{mc.estados[j]},"
                              f"{100*Pn[i, j]:.3f},{100*matrices[n][i, j]:.3f},{d[i, j]:.3f}\n")
        filas.append([nombre, n] + mc.resumen(d) + [mc.celdaMaxima(d)])
detalle.close()

# Resumen en CSV y en pantalla
salida = open("resultados/tablas/ck_resumen.csv", "w", encoding="utf-8")
salida.write("fuente,horizonte_anios,mae_todas_pp,mae_permanencia_pp,mae_default_pp,mae_nr_pp,max_abs_pp,celda_max\n")
print(f"{'Datos':24}{'n':>4}{'Todas':>8}{'Perm.':>8}{'Default':>9}{'NR':>8}{'Máx.':>8}  Celda")
for f in filas:
    salida.write(f"{f[0]},{f[1]},{f[2]:.2f},{f[3]:.2f},{f[4]:.2f},{f[5]:.2f},{f[6]:.2f},{f[7]}\n")
    print(f"{f[0]:24}{f[1]:>4}{f[2]:8.2f}{f[3]:8.2f}{f[4]:9.2f}{f[5]:8.2f}{f[6]:8.2f}  {f[7]}")
salida.close()
print("*********************")

# ---------------------------------------------------------------------------
# Tablas en LaTeX (paquete booktabs)
# ---------------------------------------------------------------------------
tex = open("resultados/tablas/ck_resumen.tex", "w", encoding="utf-8")
tex.write("\\begin{table}[htbp]\n")
tex.write("\\caption{Error absoluto medio (puntos porcentuales) entre $P^n$ y la matriz observada "
          "a $n$ años. Salvo en la fila ``NR repartido'', NR se modela como estado absorbente.}\n")
tex.write("\\label{tab:ck_resumen}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n")
tex.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n")
tex.write("Datos & $n$ (años) & Todas & Permanencia & Default & NR & Máx. \\\\\n\\midrule\n")
for f in filas:
    nombre = f[0].replace("-", "--")             # guion largo para los años en LaTeX
    if np.isnan(f[5]):
        nr = "--"
    else:
        nr = f"{f[5]:.2f}"
    tex.write(f"{nombre} & {f[1]} & {f[2]:.2f} & {f[3]:.2f} & {f[4]:.2f} & {nr} & {f[6]:.2f} \\\\\n")
tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
tex.close()

# Default acumulado global (columna D): modelo P^n contra observado
horizontes = [3, 5, 10, 20]
tex = open("resultados/tablas/ck_default_global.tex", "w", encoding="utf-8")
tex.write("\\begin{table}[htbp]\n")
tex.write("\\caption{Probabilidad de default acumulada (\\%): modelo de Markov ($P^n$) contra matriz "
          "observada, S\\&P global 1981--2024.}\n")
tex.write("\\label{tab:ck_default_global}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n")
tex.write("\\begin{tabular}{lrrrrrrrr}\n\\toprule\n")
tex.write("Calificación")
for n in horizontes:
    tex.write(f" & $P^{{{n}}}$ & Obs. {n}a")
tex.write(" \\\\\n\\midrule\n")
print("Default acumulado (%), global, modelo / observado")
for i in range(7):
    tex.write(mc.vivos[i])
    texto = f"{mc.vivos[i]:6}"
    for n in horizontes:
        modelo = 100 * mc.potencia(glob[1], n)[i, 7]
        observado = 100 * glob[n][i, 7]
        tex.write(f" & {modelo:.2f} & {observado:.2f}")
        texto = texto + f"   {n:>2}a: {modelo:6.2f} / {observado:6.2f}"
    tex.write(" \\\\\n")
    print(texto)
tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
tex.close()
