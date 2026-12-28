# -*- coding: utf-8 -*-
"""
Paso 2 del proyecto: cadenas absorbentes con datos reales (matriz fundamental).

Para cada calificación inicial i responde:
    ¿Cuántos años sigue calificada, en promedio, hasta caer en D o salir a NR?     t = N 1
    ¿Con qué probabilidad termina en D y con cuál en NR?                           B = N R
    Si SÍ cae en default, ¿cuánto tarda en promedio?                cadena condicionada a terminar en D
    ¿Cómo crece la probabilidad de default con el horizonte?        P(tau_D <= n) = columna D de P^n

Tres tratamientos de NR:
    1. NR absorbente (principal): D y NR compiten. Da t, B y el tiempo condicional.
    2. NR repartido (alternativo): un solo absorbente (D), así que todas caen tarde o temprano y
       t = N 1 es el "tiempo al default". Se reporta para mostrar que no es realista.
    3. Condicionada a terminar en D: solo para el tiempo al default dado que la empresa cae.

Casos: Global 1981-2024 (principal), México 1997-2022 (comparación) y México 1998-2020
(verificación de estabilidad).

Guarda en resultados/tablas:
    paso2_resumen.csv          una fila por caso y calificación
    paso2_curvas.csv           P(tau_D <= n), n = 1..30
    paso2_N_global.csv         la matriz fundamental global (para el apéndice)
    paso2_cuasi.csv            distribución cuasi-estacionaria (opcional)
    paso2_global.tex, paso2_mexico.tex, paso2_cuasi.tex   tablas para el reporte

Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 03 (no depende de los anteriores).
Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
"""

import numpy as np
import markov_credito as mc
import os

os.makedirs("resultados/tablas", exist_ok=True)   # crea la carpeta de salida si no existe
nMax = 30                                          # horizonte máximo de la curva de default

# Matrices P a 1 año (9 x 9, D y NR absorbentes). Cada caso: [nombre, P]
casos = [["Global 1981-2024", mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")[1]],
         ["México 1997-2022", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)[1]],
         ["México 1998-2020", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2020)[1]]]

resumen = {}       # resumen[nombre] = lista de 7 filas: [t, de, pD, pNR, tCae, deCae, tRep, deRep]
cuasi = {}         # cuasi[nombre] = [rho, nu]
curvas = {}        # curvas[nombre] = matriz de 30 x 7

for caso in casos:
    nombre = caso[0]
    P = caso[1]

    # ---------------- Tratamiento 1: NR absorbente (principal) ----------------
    Q = P[0:7, 0:7]                       # de viva a viva
    R = P[0:7, 7:9]                       # de viva a D (columna 0) y a NR (columna 1)
    N = mc.matrizFundamental(Q)           # N = (I - Q)^(-1)
    t, de = mc.tiempoAbsorcion(N)         # años esperados calificada y su desviación estándar
    B = mc.probAbsorcion(N, R)            # probabilidad de terminar en D y en NR

    # ---------------- Tratamiento 3: condicionada a terminar en D ----------------
    Qc = mc.cadenaCondicionada(Q, R)      # q~_ij = q_ij h_j / h_i
    tCae, deCae = mc.tiempoAbsorcion(mc.matrizFundamental(Qc))   # años al default dado que cae

    # ---------------- Tratamiento 2: NR repartido (alternativo) ----------------
    Prep = mc.repartirNR(P)               # 8 x 8, solo D es absorbente
    tRep, deRep = mc.tiempoAbsorcion(mc.matrizFundamental(Prep[0:7, 0:7]))   # todas caen en D

    filas = []
    for i in range(7):
        filas.append([t[i], de[i], 100 * B[i, 0], 100 * B[i, 1], tCae[i], deCae[i], tRep[i], deRep[i]])
    resumen[nombre] = filas
    curvas[nombre] = 100 * mc.curvaDefault(P, nMax)
    cuasi[nombre] = mc.cuasiEstacionaria(Q)

    # ---------------- Verificaciones de la teoría (deben dar casi 0) ----------------
    h = B[:, 0]
    P500 = mc.potencia(P, 500)            # n muy grande: P^n ya es [[0, B], [0, I]]
    pi = np.zeros(9)
    pi[7], pi[8] = 0.3, 0.7               # cualquier (0, ..., 0, a, 1 - a) es estacionaria
    rho, nu = cuasi[nombre]
    print(nombre, "- verificaciones:")
    print("   filas de B suman 1:              ", np.max(np.abs(B[:, 0] + B[:, 1] - 1)))
    print("   tiempo condicional = (N h)_i/h_i:", np.max(np.abs(tCae - (N @ h) / h)))
    print("   P^500 (vivos -> D, NR) = B:      ", np.max(np.abs(P500[0:7, 7:9] - B)))
    print("   P^500 (vivos -> vivos) = 0:      ", np.max(P500[0:7, 0:7]))
    print("   pi P = pi con pi = (0,..,0.3,0.7):", np.max(np.abs(pi @ P - pi)))
    print("   nu Q = rho nu:                   ", np.max(np.abs(nu @ Q - rho * nu)))

    if nombre == "Global 1981-2024":      # la matriz N global, para el apéndice del reporte
        salida = open("resultados/tablas/paso2_N_global.csv", "w", encoding="utf-8")
        salida.write("de," + ",".join(mc.vivos) + "\n")
        for i in range(7):
            salida.write(mc.vivos[i])
            for j in range(7):
                salida.write(f",{N[i, j]:.3f}")
            salida.write("\n")
        salida.close()
print("*********************")

# ---------------------------------------------------------------------------
# Resultados en CSV y en pantalla
# ---------------------------------------------------------------------------
salida = open("resultados/tablas/paso2_resumen.csv", "w", encoding="utf-8")
salida.write("fuente,calificacion,anios_calificada,desv_est,prob_termina_D_pct,prob_termina_NR_pct,"
             "anios_al_default_si_cae,desv_est_si_cae,anios_al_default_NR_repartido,desv_est_NR_repartido\n")
for caso in casos:
    nombre = caso[0]
    print(nombre)
    print(f"{'Calif.':8}{'t':>7}{'D.E.':>7}{'D (%)':>8}{'NR (%)':>8}{'Si cae':>8}{'NR rep.':>9}")
    for i in range(7):
        f = resumen[nombre][i]
        salida.write(f"{nombre},{mc.vivos[i]}")
        for x in f:
            salida.write(f",{x:.3f}")
        salida.write("\n")
        print(f"{mc.vivos[i]:8}{f[0]:7.1f}{f[1]:7.1f}{f[2]:8.1f}{f[3]:8.1f}{f[4]:8.1f}{f[6]:9.1f}")
    rho, nu = cuasi[nombre]
    print(f"Cuasi-estacionaria: rho = {rho:.3f}, vida media = {np.log(0.5) / np.log(rho):.1f} años")
    print("*********************")
salida.close()

salida = open("resultados/tablas/paso2_curvas.csv", "w", encoding="utf-8")
salida.write("fuente,n,calificacion,prob_default_pct\n")
for caso in casos:
    for n in range(nMax):
        for i in range(7):
            salida.write(f"{caso[0]},{n + 1},{mc.vivos[i]},{curvas[caso[0]][n, i]:.4f}\n")
salida.close()

salida = open("resultados/tablas/paso2_cuasi.csv", "w", encoding="utf-8")
salida.write("fuente,rho,vida_media_anios,calificacion,proporcion_pct\n")
for caso in casos:
    rho, nu = cuasi[caso[0]]
    for i in range(7):
        salida.write(f"{caso[0]},{rho:.4f},{np.log(0.5) / np.log(rho):.4f},{mc.vivos[i]},{100 * nu[i]:.4f}\n")
salida.close()

# ---------------------------------------------------------------------------
# Tablas en LaTeX (paquete booktabs)
# ---------------------------------------------------------------------------
for nombre, archivo, titulo in [["Global 1981-2024", "paso2_global", "S\\&P global 1981--2024"],
                                ["México 1997-2022", "paso2_mexico", "S\\&P México 1997--2022"]]:
    tex = open("resultados/tablas/" + archivo + ".tex", "w", encoding="utf-8")
    tex.write("\\begin{table}[htbp]\n")
    tex.write("\\caption{Cadena absorbente, " + titulo + ". $t_i$: años esperados calificada (hasta D o NR) "
              "y su desviación estándar (D.E.); $B_{i,\\mathrm{D}}$ y $B_{i,\\mathrm{NR}}$: probabilidad de "
              "terminar en D o en NR ($B = NR$); $\\tilde t_i$: años al default dado que la empresa cae "
              "(cadena condicionada); $t_i'$: años al default con NR repartido (tratamiento alternativo).}\n")
    tex.write("\\label{tab:" + archivo + "}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n")
    tex.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n")
    tex.write("Calif. & $t_i$ & D.E. & $B_{i,\\mathrm{D}}$ (\\%) & $B_{i,\\mathrm{NR}}$ (\\%) & "
              "$\\tilde t_i$ & $t_i'$ \\\\\n\\midrule\n")
    for i in range(7):
        f = resumen[nombre][i]
        tex.write(f"{mc.vivos[i]} & {f[0]:.1f} & {f[1]:.1f} & {f[2]:.1f} & {f[3]:.1f} & {f[4]:.1f} & {f[6]:.1f} \\\\\n")
    tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    tex.close()

tex = open("resultados/tablas/paso2_cuasi.tex", "w", encoding="utf-8")
tex.write("\\begin{table}[htbp]\n")
tex.write("\\caption{Distribución cuasi-estacionaria: proporción de empresas en cada calificación, a largo "
          "plazo, entre las que siguen calificadas.}\n")
tex.write("\\label{tab:cuasi}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n")
tex.write("\\begin{tabular}{lrr}\n\\toprule\nCalificación & Global (\\%) & México (\\%) \\\\\n\\midrule\n")
for i in range(7):
    tex.write(f"{mc.vivos[i]} & {100 * cuasi['Global 1981-2024'][1][i]:.1f} & "
              f"{100 * cuasi['México 1997-2022'][1][i]:.1f} \\\\\n")
tex.write("\\midrule\n")
tex.write(f"$\\rho$ & {cuasi['Global 1981-2024'][0]:.3f} & {cuasi['México 1997-2022'][0]:.3f} \\\\\n")
tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
tex.close()
print("Tablas guardadas en resultados/tablas")
