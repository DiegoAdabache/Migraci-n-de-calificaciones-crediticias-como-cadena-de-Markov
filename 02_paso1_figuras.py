# -*- coding: utf-8 -*-
"""
Figuras del paso 1 (prueba de Chapman-Kolmogorov).

Guarda en resultados/figuras, cada una en PDF (para LaTeX) y PNG (para la presentación):
    fig_ck_default_global       columna D: default acumulado a n años
    fig_ck_nr_global            columna NR: haber dejado de estar calificada
    fig_ck_permanencia_global   diagonal: seguir en la misma calificación
    fig_ck_default_mexico       como la primera, con datos de México (hasta 5 años)
    fig_ck_error_por_horizonte  error absoluto medio (MAE) por horizonte

En todas: azul con puntos = observado; naranja punteado = modelo (P^n).
Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 02 (calcula todo lo que necesita, no lee las tablas del 01).
Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
"""

import numpy as np
import matplotlib.pyplot as plt
import markov_credito as mc
import os

os.makedirs("resultados/figuras", exist_ok=True)   # crea la carpeta de salida si no existe

azul = "#257de0"        # observado
naranja = "#f47230"     # modelo

glob = mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")
mx22 = mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)


def guardar(nombre):
    plt.savefig("resultados/figuras/" + nombre + ".pdf", bbox_inches="tight")
    plt.savefig("resultados/figuras/" + nombre + ".png", bbox_inches="tight", dpi=200)
    plt.close()


def paneles(matrices, j, titulo, etiquetaY, nombre, nMax):
    # Un panel por calificación inicial i: (P^n)_ij del modelo contra el observado.
    # j = 7: columna D;  j = 8: columna NR;  j = -1: diagonal (j = i, permanencia).
    P = matrices[1]
    nModelo = list(range(1, nMax + 1))
    nObs = sorted(matrices)                  # horizontes que publica S&P
    plt.figure(figsize=(10, 5))
    for i in range(7):
        if j == -1:
            col = i
        else:
            col = j
        modelo = []
        for n in nModelo:
            modelo.append(100 * mc.potencia(P, n)[i, col])
        observado = []
        for n in nObs:
            observado.append(100 * matrices[n][i, col])
        plt.subplot(2, 4, i + 1)
        plt.plot(nModelo, modelo, "--", color=naranja)
        plt.plot(nObs, observado, "o-", color=azul, markersize=4)
        plt.title(mc.vivos[i], loc="left", fontsize=10)
        plt.grid(alpha=0.3)
        plt.ylim(bottom=0)
        if j == 7 and plt.ylim()[1] < 0.5:   # escala mínima de 0.5% en default
            plt.ylim(0, 0.5)
        if i >= 3:
            plt.xlabel("n (años)")
        if i % 4 == 0:
            plt.ylabel(etiquetaY)
    # El octavo espacio lleva la leyenda
    plt.subplot(2, 4, 8)
    plt.plot([], [], "--", color=naranja, label="Modelo de Markov ($P^n$)")
    plt.plot([], [], "o-", color=azul, label="Observado (matriz a $n$ años)")
    plt.legend(loc="center", frameon=False)
    plt.axis("off")
    plt.suptitle(titulo, fontweight="bold")
    plt.tight_layout()
    guardar(nombre)


paneles(glob, 7, "Probabilidad de default acumulada: modelo contra observado (S&P global 1981–2024)",
        "Default (%)", "fig_ck_default_global", 20)
paneles(glob, 8, "Probabilidad de quedar sin calificación (NR): modelo contra observado",
        "NR (%)", "fig_ck_nr_global", 20)
paneles(glob, -1, "Probabilidad de estar en la misma calificación tras $n$ años",
        "Misma calificación (%)", "fig_ck_permanencia_global", 20)
paneles(mx22, 7, "México (escala CaVal, 1997–2022): default acumulado, modelo contra observado",
        "Default (%)", "fig_ck_default_mexico", 5)

# ---------------------------------------------------------------------------
# Error absoluto medio por horizonte
# ---------------------------------------------------------------------------
globRep = {}
for n in glob:
    globRep[n] = mc.repartirNR(glob[n])

casos = [["Global (NR absorbente)", glob, azul, "o"],
         ["Global (NR repartido)", globRep, naranja, "s"],
         ["México 1997–2022", mx22, "#00b894", "D"]]

plt.figure(figsize=(6.2, 3.4))
for caso in casos:
    matrices = caso[1]
    horizontes = []
    errores = []
    for n in sorted(matrices):
        if n == 1:
            continue
        d = mc.diferencias(matrices[1], matrices[n], n)
        horizontes.append(n)
        errores.append(np.mean(np.abs(d)))
    plt.plot(horizontes, errores, "-", marker=caso[3], color=caso[2], label=caso[0])
plt.xticks([2, 3, 5, 7, 10, 15, 20])
plt.xlabel("Horizonte n (años)")
plt.ylabel("Error absoluto medio (pp)")
plt.ylim(bottom=0)
plt.grid(alpha=0.3)
plt.title("Qué tanto se aleja $P^n$ de la matriz observada", loc="left")
plt.legend(frameon=False)
plt.tight_layout()
guardar("fig_ck_error_por_horizonte")
print("Figuras guardadas en resultados/figuras")
