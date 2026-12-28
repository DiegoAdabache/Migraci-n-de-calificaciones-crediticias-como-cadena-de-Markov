# -*- coding: utf-8 -*-
"""
Figuras del paso 2 (cadena absorbente).

Guarda en resultados/figuras, cada una en PDF (para LaTeX) y PNG (para la presentación):
    fig_p2_destino_final   probabilidad de terminar en default (B = N R) por calificación,
                           global contra México; el resto termina sin calificación (NR)
    fig_p2_curva_default   P(tau_D <= n) = columna D de P^n, n = 1..30, por calificación; la línea
                           punteada es el límite B[i, 0] al que se acerca la curva

Colores: global = azul, México = aqua (los mismos que en fig_ck_error_por_horizonte).
Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 04 (calcula todo lo que necesita, no lee las tablas del 03).
Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
"""

import numpy as np
import matplotlib.pyplot as plt
import markov_credito as mc
import os

os.makedirs("resultados/figuras", exist_ok=True)   # crea la carpeta de salida si no existe

azul = "#257de0"        # global
aqua = "#00b894"        # México
nMax = 30

# Matrices P a 1 año (9 x 9, D y NR absorbentes)
casos = [["Global 1981–2024", mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")[1], azul],
         ["México 1997–2022", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)[1], aqua]]


def guardar(nombre):
    plt.savefig("resultados/figuras/" + nombre + ".pdf", bbox_inches="tight")
    plt.savefig("resultados/figuras/" + nombre + ".png", bbox_inches="tight", dpi=200)
    plt.close()


# Probabilidad de terminar en D para cada caso: B = N R, columna 0
terminaD = []
for caso in casos:
    P = caso[1]
    N = mc.matrizFundamental(P[0:7, 0:7])
    B = mc.probAbsorcion(N, P[0:7, 7:9])
    terminaD.append(100 * B[:, 0])

# ---------------------------------------------------------------------------
# Figura 1: destino final (barras horizontales, global arriba y México abajo)
# ---------------------------------------------------------------------------
plt.figure(figsize=(6.6, 4.2))
y = np.arange(7)                           # una posición por calificación
alto = 0.38
for k in range(2):
    posiciones = y - alto / 2 + k * alto
    plt.barh(posiciones, terminaD[k], height=alto - 0.04, color=casos[k][2], label=casos[k][0])
    for i in range(7):                     # el valor al final de cada barra
        plt.text(terminaD[k][i] + 0.8, posiciones[i], f"{terminaD[k][i]:.1f}%", va="center", fontsize=7.5)
plt.yticks(y, mc.vivos)
plt.gca().invert_yaxis()                   # AAA arriba
plt.xlim(0, 62)
plt.xlabel("Probabilidad de terminar en default (%)  ·  el resto termina sin calificación (NR)")
plt.grid(axis="x", alpha=0.3)
plt.title("¿En qué termina una empresa? Probabilidad de terminar en default", loc="left")
plt.legend(loc="center right", frameon=False)
plt.tight_layout()
guardar("fig_p2_destino_final")

# ---------------------------------------------------------------------------
# Figura 2: curva P(tau_D <= n), un panel por calificación
# ---------------------------------------------------------------------------
n = list(range(1, nMax + 1))
plt.figure(figsize=(10, 5.2))
for i in range(7):
    plt.subplot(2, 4, i + 1)
    for k in range(2):
        curva = 100 * mc.curvaDefault(casos[k][1], nMax)          # columna D de P^n
        plt.plot(n, curva[:, i], color=casos[k][2])
        plt.axhline(terminaD[k][i], color=casos[k][2], linestyle=":", linewidth=1)   # límite B[i, 0]
    plt.title(mc.vivos[i], loc="left", fontsize=10)
    plt.grid(alpha=0.3)
    plt.ylim(bottom=0)
    if i >= 3:
        plt.xlabel("n (años)")
    if i % 4 == 0:
        plt.ylabel("P(default antes de n) (%)")
# El octavo espacio lleva la leyenda
plt.subplot(2, 4, 8)
plt.plot([], [], color=azul, label=casos[0][0])
plt.plot([], [], color=aqua, label=casos[1][0])
plt.plot([], [], color="gray", linestyle=":", label="Límite $B_{iD}$ (n → ∞)")
plt.legend(loc="center", frameon=False)
plt.axis("off")
plt.suptitle("Probabilidad de haber caído en default antes de n años (modelo, NR absorbente)", fontweight="bold")
plt.tight_layout()
guardar("fig_p2_curva_default")
print("Figuras guardadas en resultados/figuras")
