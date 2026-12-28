# -*- coding: utf-8 -*-
"""
Paso 3 del proyecto: cadena de Markov en tiempo continuo.

S&P publica P a un año. En tiempo continuo el modelo es un generador G (tasas por año) con
P(t) = e^(tG) para cualquier t real. El paso 3 responde:
    1. ¿Existe G válido con e^G = P?  (problema de inmersión)  Se prueba G = log P.
    2. Si log P tiene tasas negativas, ¿cómo se corrige y cuánto cambia P?  (dos correcciones)
    3. ¿Qué dice G?  Tiempo medio en cada calificación (1/q_i), tasas hacia D y NR.
    4. Horizontes no enteros: default a 3 meses, P(0.25), y a 2.5 años, P(2.5), contra las
       aproximaciones ingenuas (P/4 y el promedio de P^2 y P^3).
    5. ¿Arregla el tiempo continuo la falla de Chapman-Kolmogorov del paso 1?  (e^(nG) contra lo observado)
    6. Verificaciones: e^(log P) = P, uniformización = serie de Taylor, P(0.25)^4 = P(1),
       B continuo = B discreto, y una simulación con exponenciales que compiten.

P(t) se calcula por uniformización (proceso de Poisson, sección 2), ver markov_credito.uniformizacion.

Casos: Global 1981-2024 (principal), México 1997-2022 (comparación) y México 1998-2020 (estabilidad).

Guarda en resultados/tablas:
    paso3_inmersion.csv        determinante, eigenvalores, número y suma de tasas negativas
    paso3_negativos.csv        cada tasa negativa de log P
    paso3_ajustes.csv          distancia entre e^G corregido y P, para cada corrección
    paso3_generador_global.csv G global corregido (para el apéndice)
    paso3_resumen.csv          una fila por caso y calificación
    paso3_ck.csv               Chapman-Kolmogorov: e^(nG) y P^n contra lo observado
    paso3_simulacion.csv       simulación contra P(2.5)
    paso3_global.tex, paso3_mexico.tex, paso3_ajustes.tex   tablas para el reporte

Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 05 (no depende de los anteriores;
el 06 hace sus figuras). Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
La simulación tarda unos segundos (50,000 empresas por calificación).
"""

import numpy as np
import markov_credito as mc
import os

os.makedirs("resultados/tablas", exist_ok=True)   # crea la carpeta de salida si no existe
rng = np.random.default_rng(2026)                 # semilla fija: la simulación sale igual cada vez
nSim = 50000                                       # empresas simuladas por calificación inicial
tSim = 2.5                                         # horizonte de la simulación (años)

# Matrices a 1 año (modelo) y observadas a n años (para Chapman-Kolmogorov). Cada caso: [nombre, matrices]
casos = [["Global 1981-2024", mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")],
         ["México 1997-2022", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)],
         ["México 1998-2020", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2020)]]

inmersion = {}     # inmersion[nombre] = [det, # eigenvalores complejos, radio de P - I, # negativos, suma negativos]
listaNeg = {}      # listaNeg[nombre] = lista de [i, j, g_ij] negativos de log P
ajustes = {}       # ajustes[nombre] = [[método, lam, MAE, máximo, celda], ...]
resumen = {}       # resumen[nombre] = 7 filas con los resultados por calificación
ck = {}            # ck[nombre] = [[n, MAE discreto, MAE continuo], ...]
generadores = {}   # generadores[nombre] = G corregido (ajuste diagonal)

for caso in casos:
    nombre = caso[0]
    matrices = caso[1]
    P = matrices[1]

    # ---------------- 1. Problema de inmersión: G = log P ----------------
    eig = np.linalg.eigvals(P)                       # eigenvalores de P
    complejos = 0
    for x in eig:
        if abs(x.imag) > 1e-12:
            complejos = complejos + 1
    radio = np.max(np.abs(np.linalg.eigvals(P - np.eye(9))))   # < 1: la serie de log P converge
    G = mc.logMatriz(P)                              # generador candidato
    neg = mc.negativos(G)                            # tasas negativas: lo que impide que sea generador
    sumaNeg = 0.0
    for x in neg:
        sumaNeg = sumaNeg + x[2]
    inmersion[nombre] = [np.linalg.det(P), complejos, radio, len(neg), sumaNeg]
    listaNeg[nombre] = neg

    # ---------------- 2. Correcciones y distancia a P ----------------
    filas = []
    for metodo, H in [["ajuste diagonal", mc.ajusteDiagonal(G)], ["ajuste ponderado", mc.ajustePonderado(G)]]:
        P1, lam, K = mc.uniformizacion(H, 1)         # e^H, la P a un año que implica el generador corregido
        d = mc.diferencias(P1, P, 1)                 # 100 (e^H - P), solo filas vivas
        filas.append([metodo, lam, np.mean(np.abs(d)), np.max(np.abs(d)), mc.celdaMaxima(d), mc.esGenerador(H)])
    ajustes[nombre] = filas
    Gc = mc.ajusteDiagonal(G)                        # el generador que se usa de aquí en adelante
    generadores[nombre] = Gc

    # ---------------- 3 y 4. Lo que dice G y horizontes no enteros ----------------
    T, Bc = mc.tiemposContinuos(Gc)                  # años hasta D o NR y prob. de terminar en D (continuo)
    N = mc.matrizFundamental(P[0:7, 0:7])            # paso 2 (discreto), para comparar
    t, de = mc.tiempoAbsorcion(N)
    B = mc.probAbsorcion(N, P[0:7, 7:9])
    P025, lam, K = mc.uniformizacion(Gc, 0.25)       # P(3 meses)
    P25, lam, K = mc.uniformizacion(Gc, 2.5)         # P(2.5 años)
    P2 = mc.potencia(P, 2)
    P3 = mc.potencia(P, 3)
    filas = []
    for i in range(7):
        q = -Gc[i, i]                                # tasa total de salida de i
        filas.append([100 * q,                       # % por año
                      1 / q,                         # tiempo medio en i (años): exponencial de tasa q_i
                      100 * Gc[i, 7],                # tasa hacia D (% por año)
                      100 * Gc[i, 8],                # tasa hacia NR (% por año)
                      T[i], t[i],                    # años hasta D o NR: continuo y discreto (paso 2)
                      100 * Bc[i, 0], 100 * B[i, 0], # prob. de terminar en D: continuo y discreto
                      100 * P025[i, 7],              # default a 3 meses (modelo continuo)
                      100 * P[i, 7] / 4,             # aproximación ingenua: la cuarta parte del anual
                      100 * P25[i, 7],               # default a 2.5 años (modelo continuo)
                      100 * (P2[i, 7] + P3[i, 7]) / 2])   # aproximación ingenua: promedio de 2 y 3 años
    resumen[nombre] = filas

    # ---------------- 5. Chapman-Kolmogorov en tiempo continuo ----------------
    filas = []
    for n in sorted(matrices):
        if n == 1:
            continue
        Pn, lam, K = mc.uniformizacion(Gc, n)        # e^(nG)
        dCont = mc.diferencias(Pn, matrices[n], 1)   # 100 (e^(nG) - observada)
        dDisc = mc.diferencias(P, matrices[n], n)    # 100 (P^n - observada), como en el paso 1
        filas.append([n, mc.resumen(dDisc)[0], mc.resumen(dCont)[0]])
    ck[nombre] = filas

    # ---------------- 6. Verificaciones de la teoría (deben dar casi 0) ----------------
    Tlog, Blog = mc.tiemposContinuos(G)              # con log P sin corregir
    P1, lam, K = mc.uniformizacion(Gc, 1)
    print(nombre, "- verificaciones:")
    print("   e^(log P) = P:                        ", np.max(np.abs(mc.expMatriz(G) - P)))
    print("   filas de log P suman 0:               ", np.max(np.abs(np.sum(G, axis=1))))
    print("   uniformización = serie de Taylor:     ", np.max(np.abs(P1 - mc.expMatriz(Gc))))
    print("   P(0.25)^4 = P(1) (Chapman-Kolmogorov):", np.max(np.abs(mc.potencia(P025, 4) - P1)))
    print("   B con log P = B discreto (paso 2):    ", np.max(np.abs(Blog - B)))
    print("   G corregido es generador:             ", mc.esGenerador(Gc))
print("*********************")

# ---------------------------------------------------------------------------
# Simulación (solo global): exponenciales que compiten contra P(2.5) por uniformización
# ---------------------------------------------------------------------------
Gg = generadores["Global 1981-2024"]
P25, lam, K = mc.uniformizacion(Gg, tSim)
simulacion = []
print(f"Simulación global, {nSim} empresas por calificación, t = {tSim} años")
print(f"{'Calif.':8}{'D sim.':>9}{'D exacto':>10}{'error est.':>12}{'máx. fila':>11}")
for i in range(7):
    filaSim = mc.simularPt(Gg, i, tSim, nSim, rng)
    pD = filaSim[7]
    errorEst = np.sqrt(pD * (1 - pD) / nSim)        # error estándar de una proporción (binomial)
    maxFila = np.max(np.abs(filaSim - P25[i, :]))   # peor diferencia en toda la fila
    simulacion.append([100 * pD, 100 * P25[i, 7], 100 * errorEst, 100 * maxFila])
    print(f"{mc.vivos[i]:8}{100 * pD:9.2f}{100 * P25[i, 7]:10.2f}{100 * errorEst:12.2f}{100 * maxFila:11.2f}")
print("*********************")

# ---------------------------------------------------------------------------
# Resultados en pantalla y en CSV
# ---------------------------------------------------------------------------
salida = open("resultados/tablas/paso3_inmersion.csv", "w", encoding="utf-8")
salida.write("fuente,determinante,eigenvalores_complejos,radio_P_menos_I,tasas_negativas,suma_tasas_negativas\n")
for caso in casos:
    x = inmersion[caso[0]]
    salida.write(f"{caso[0]},{x[0]:.5f},{x[1]},{x[2]:.4f},{x[3]},{x[4]:.6f}\n")
    print(f"{caso[0]}: det P = {x[0]:.4f}, eigenvalores complejos = {x[1]}, tasas negativas en log P = {x[3]} "
          f"(suman {100 * x[4]:.2f} % por año)")
salida.close()

salida = open("resultados/tablas/paso3_negativos.csv", "w", encoding="utf-8")
salida.write("fuente,de,a,tasa_pct_anual\n")
for caso in casos:
    for x in listaNeg[caso[0]]:
        salida.write(f"{caso[0]},{mc.estados[x[0]]},{mc.estados[x[1]]},{100 * x[2]:.5f}\n")
salida.close()

salida = open("resultados/tablas/paso3_ajustes.csv", "w", encoding="utf-8")
salida.write("fuente,metodo,lambda,mae_pp,max_pp,celda_max,es_generador\n")
for caso in casos:
    print(caso[0], "- distancia entre e^G corregido y P (pp):")
    for f in ajustes[caso[0]]:
        salida.write(f"{caso[0]},{f[0]},{f[1]:.4f},{f[2]:.4f},{f[3]:.4f},{f[4]},{f[5]}\n")
        print(f"   {f[0]:18} MAE = {f[2]:.3f}, máximo = {f[3]:.2f} en {f[4]}")
salida.close()
print("*********************")

salida = open("resultados/tablas/paso3_generador_global.csv", "w", encoding="utf-8")
salida.write("de," + ",".join(mc.estados) + "\n")
for i in range(9):
    salida.write(mc.estados[i])
    for j in range(9):
        salida.write(f",{Gg[i, j]:.6f}")
    salida.write("\n")
salida.close()

salida = open("resultados/tablas/paso3_resumen.csv", "w", encoding="utf-8")
salida.write("fuente,calificacion,tasa_salida_pct,anios_en_calificacion,tasa_D_pct,tasa_NR_pct,"
             "anios_calificada_continuo,anios_calificada_discreto,prob_termina_D_continuo_pct,"
             "prob_termina_D_discreto_pct,default_3m_pct,default_3m_ingenuo_pct,default_2_5a_pct,"
             "default_2_5a_ingenuo_pct\n")
for caso in casos:
    nombre = caso[0]
    print(nombre)
    print(f"{'Calif.':8}{'1/q':>6}{'tasa D':>8}{'tasa NR':>8}{'T':>6}{'t':>6}{'B_D':>7}"
          f"{'D 3m':>7}{'P/4':>7}{'D 2.5a':>8}{'ingenuo':>8}")
    for i in range(7):
        f = resumen[nombre][i]
        salida.write(f"{nombre},{mc.vivos[i]}")
        for x in f:
            salida.write(f",{x:.4f}")
        salida.write("\n")
        print(f"{mc.vivos[i]:8}{f[1]:6.1f}{f[2]:8.2f}{f[3]:8.2f}{f[4]:6.1f}{f[5]:6.1f}{f[6]:7.1f}"
              f"{f[8]:7.2f}{f[9]:7.2f}{f[10]:8.2f}{f[11]:8.2f}")
    print("*********************")
salida.close()

salida = open("resultados/tablas/paso3_ck.csv", "w", encoding="utf-8")
salida.write("fuente,n,mae_discreto_pp,mae_continuo_pp\n")
for caso in casos:
    texto = caso[0] + " - MAE (pp) P^n / e^(nG):"
    for f in ck[caso[0]]:
        salida.write(f"{caso[0]},{f[0]},{f[1]:.4f},{f[2]:.4f}\n")
        texto = texto + f"  n={f[0]}: {f[1]:.2f} / {f[2]:.2f}"
    print(texto)
salida.close()

salida = open("resultados/tablas/paso3_simulacion.csv", "w", encoding="utf-8")
salida.write("calificacion,default_simulado_pct,default_exacto_pct,error_estandar_pct,max_dif_fila_pp\n")
for i in range(7):
    f = simulacion[i]
    salida.write(f"{mc.vivos[i]},{f[0]:.4f},{f[1]:.4f},{f[2]:.4f},{f[3]:.4f}\n")
salida.close()

# ---------------------------------------------------------------------------
# Tablas en LaTeX (paquete booktabs)
# ---------------------------------------------------------------------------
for nombre, archivo, titulo in [["Global 1981-2024", "paso3_global", "S\\&P global 1981--2024"],
                                ["México 1997-2022", "paso3_mexico", "S\\&P México 1997--2022"]]:
    tex = open("resultados/tablas/" + archivo + ".tex", "w", encoding="utf-8")
    tex.write("\\begin{table}[htbp]\n")
    tex.write("\\caption{Tiempo continuo, " + titulo + " (generador con ajuste diagonal). $1/q_i$: años "
              "promedio en la calificación antes de cambiar; $g_{i,\\mathrm{D}}$ y $g_{i,\\mathrm{NR}}$: tasas "
              "por año hacia D y NR; $T_i$: años calificada (tiempo continuo) y $t_i$: el mismo dato en tiempo "
              "discreto (paso 2); default a 3 meses con el modelo y con la aproximación $p_{i,\\mathrm{D}}/4$; "
              "default a 2.5 años con el modelo y con el promedio de $P^2$ y $P^3$.}\n")
    tex.write("\\label{tab:" + archivo + "}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{3.5pt}\n")
    tex.write("\\begin{tabular}{lrrrrrrrrr}\n\\toprule\n")
    tex.write(" & & \\multicolumn{2}{c}{Tasa (\\% anual)} & \\multicolumn{2}{c}{Años calificada} & "
              "\\multicolumn{2}{c}{Default 3 meses (\\%)} & \\multicolumn{2}{c}{Default 2.5 años (\\%)} \\\\\n")
    tex.write("\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}\n")
    tex.write("Calif. & $1/q_i$ & $g_{i,\\mathrm{D}}$ & $g_{i,\\mathrm{NR}}$ & $T_i$ & $t_i$ & "
              "modelo & $p_{i,\\mathrm{D}}/4$ & modelo & ingenuo \\\\\n\\midrule\n")
    for i in range(7):
        f = resumen[nombre][i]
        tex.write(f"{mc.vivos[i]} & {f[1]:.1f} & {f[2]:.2f} & {f[3]:.2f} & {f[4]:.1f} & {f[5]:.1f} & "
                  f"{f[8]:.2f} & {f[9]:.2f} & {f[10]:.2f} & {f[11]:.2f} \\\\\n")
    tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    tex.close()

tex = open("resultados/tablas/paso3_ajustes.tex", "w", encoding="utf-8")
tex.write("\\begin{table}[htbp]\n")
tex.write("\\caption{Problema de inmersión. Tasas negativas fuera de la diagonal en $\\log P$ y distancia entre "
          "$e^{G}$ (con $G$ corregido) y la $P$ publicada, en puntos porcentuales.}\n")
tex.write("\\label{tab:paso3_ajustes}\n\\centering\n\\small\n\\setlength{\\tabcolsep}{4pt}\n")
tex.write("\\begin{tabular}{lrrrrrr}\n\\toprule\n")
tex.write(" & \\multicolumn{2}{c}{Tasas negativas} & \\multicolumn{2}{c}{Ajuste diagonal} & "
          "\\multicolumn{2}{c}{Ajuste ponderado} \\\\\n")
tex.write("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n")
tex.write("Fuente & núm. & suma (\\% anual) & MAE & máx. & MAE & máx. \\\\\n\\midrule\n")
for caso in casos:
    x = inmersion[caso[0]]
    a = ajustes[caso[0]]
    tex.write(f"{caso[0].replace('-', '--')} & {x[3]} & {100 * x[4]:.2f} & {a[0][2]:.3f} & {a[0][3]:.2f} & "
              f"{a[1][2]:.3f} & {a[1][3]:.2f} \\\\\n")
tex.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")
tex.close()
print("Tablas guardadas en resultados/tablas")
