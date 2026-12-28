# -*- coding: utf-8 -*-
"""
Figuras del paso 3 (tiempo continuo).

Guarda en resultados/figuras, cada una en PDF (para LaTeX) y PNG (para la presentación):
    fig_p3_negativos        suma de las tasas negativas de log P en cada fila: dónde falla la inmersión
                            (global contra México)
    fig_p3_curva_continua   P(default antes de t) = columna D de e^(tG) para t entre 0 y 5 años, contra
                            los puntos P^n del paso 2 en los años enteros. Donde la curva no pasa por
                            los puntos (AAA y, en México, CCC/C) se ve el costo de corregir las tasas
                            negativas: en AAA, log P tenía una tasa AAA -> D negativa que compensaba los
                            caminos indirectos; al volverla 0 el default de AAA sube unas centésimas
    fig_p3_trayectorias     seis empresas simuladas que empiezan en BB (global): tiempos exponenciales en
                            cada calificación y saltos en cualquier momento del año

Colores: global = azul, México = aqua (los mismos que en los pasos 1 y 2).
Orden de ejecución: 01 -> 02 -> 03 -> 04 -> 05 -> 06. Este es el 06 (calcula todo lo que necesita,
no lee las tablas del 05). Se corre desde la carpeta del proyecto (la que tiene markov_credito.py).
"""

import numpy as np
import matplotlib.pyplot as plt
import markov_credito as mc
import os

os.makedirs("resultados/figuras", exist_ok=True)   # crea la carpeta de salida si no existe

azul = "#257de0"        # global
aqua = "#00b894"        # México
rng = np.random.default_rng(7)                     # semilla fija para las trayectorias

# Matriz P a 1 año, log P sin corregir y G corregido (ajuste diagonal) para cada caso
casos = []
for nombre, P, color in [["Global 1981–2024", mc.leerGlobal("datos/sp_global_multianual_1981_2024.csv")[1], azul],
                         ["México 1997–2022", mc.leerMexico("datos/sp_mexico_transiciones.csv", 2022)[1], aqua]]:
    G = mc.logMatriz(P)
    casos.append([nombre, P, G, mc.ajusteDiagonal(G), color])


def guardar(nombre):
    plt.savefig("resultados/figuras/" + nombre + ".pdf", bbox_inches="tight")
    plt.savefig("resultados/figuras/" + nombre + ".png", bbox_inches="tight", dpi=200)
    plt.close()


# ---------------------------------------------------------------------------
# Figura 1: suma de tasas negativas de log P por fila (en % por año, en valor absoluto)
# ---------------------------------------------------------------------------
sumas = []
for caso in casos:
    s = np.zeros(7)
    for x in mc.negativos(caso[2]):
        s[x[0]] = s[x[0]] - 100 * x[2]          # se suma |g_ij| de las negativas de la fila i
    sumas.append(s)

plt.figure(figsize=(6.6, 4.2))
y = np.arange(7)
alto = 0.38
for k in range(2):
    posiciones = y - alto / 2 + k * alto
    plt.barh(posiciones, sumas[k], height=alto - 0.04, color=casos[k][4], label=casos[k][0])
    for i in range(7):
        if sumas[k][i] >= 0.005:             # solo se etiquetan las barras que se ven
            plt.text(sumas[k][i] + 0.1, posiciones[i], f"{sumas[k][i]:.2f}", va="center", fontsize=7.5)
plt.yticks(y, mc.vivos)
plt.gca().invert_yaxis()                         # AAA arriba
plt.xlim(0, 7.2)
plt.xlabel("Suma de las tasas negativas de log P en la fila (% por año, valor absoluto)")
plt.grid(axis="x", alpha=0.3)
plt.title("¿Dónde log P deja de ser un generador válido?", loc="left")
plt.legend(loc="center right", frameon=False)
plt.tight_layout()
guardar("fig_p3_negativos")

# ---------------------------------------------------------------------------
# Figura 2: curva de default en tiempo continuo, un panel por calificación
# ---------------------------------------------------------------------------
tMax = 5
tiempos = np.linspace(0, tMax, 101)              # cada 0.05 años
plt.figure(figsize=(10, 5.2))
curvas = []
for caso in casos:
    c = np.zeros((len(tiempos), 7))
    for k in range(len(tiempos)):
        Pt, lam, K = mc.uniformizacion(caso[3], tiempos[k])   # e^(tG)
        c[k, :] = 100 * Pt[0:7, 7]                            # columna D
    curvas.append(c)
puntos = [100 * mc.curvaDefault(caso[1], tMax) for caso in casos]   # P^n, n = 1..5 (paso 2)

for i in range(7):
    plt.subplot(2, 4, i + 1)
    for k in range(2):
        plt.plot(tiempos, curvas[k][:, i], color=casos[k][4], linewidth=1.8)
        plt.plot(range(1, tMax + 1), puntos[k][:, i], "o", color=casos[k][4], markersize=5,
                 markerfacecolor="white", markeredgewidth=1.5)
    plt.title(mc.vivos[i], loc="left", fontsize=10)
    plt.grid(alpha=0.3)
    plt.ylim(bottom=0)
    plt.xticks(range(0, tMax + 1))
    if i >= 3:
        plt.xlabel("t (años)")
    if i % 4 == 0:
        plt.ylabel("P(default antes de t) (%)")
plt.subplot(2, 4, 8)
plt.plot([], [], color=azul, linewidth=1.8, label=casos[0][0] + ", $e^{tG}$")
plt.plot([], [], color=aqua, linewidth=1.8, label=casos[1][0] + ", $e^{tG}$")
plt.plot([], [], "o", color="gray", markerfacecolor="white", label="$P^n$ (años enteros, paso 2)")
plt.legend(loc="center", frameon=False)
plt.axis("off")
plt.suptitle("Probabilidad de default antes de t años: tiempo continuo contra tiempo discreto", fontweight="bold")
plt.tight_layout()
guardar("fig_p3_curva_continua")

# ---------------------------------------------------------------------------
# Figura 3: trayectorias simuladas (global, empiezan en BB)
# ---------------------------------------------------------------------------
Gg = casos[0][3]
tFinal = 10
plt.figure(figsize=(8, 4.4))
desfase = [-0.15, -0.09, -0.03, 0.03, 0.09, 0.15]  # para que las trayectorias no se encimen
for e in range(6):
    tray = mc.simularTrayectoria(Gg, 4, tFinal, rng)   # estado 4 = BB
    tt = [x[0] for x in tray] + [tFinal]
    ee = [x[1] + desfase[e] for x in tray]
    ee = ee + [ee[-1]]
    plt.step(tt, ee, where="post", color=azul, alpha=0.75, linewidth=1.6)
    plt.plot(tt[1:-1], ee[1:-1], "o", color=azul, markersize=4)   # los saltos
plt.yticks(range(9), mc.estados)
plt.gca().invert_yaxis()                          # AAA arriba, D y NR abajo
plt.xlim(0, tFinal)
plt.xlabel("t (años)")
plt.grid(alpha=0.3)
plt.title("Seis empresas simuladas que empiezan en BB (generador global): cambian en cualquier momento",
          loc="left", fontsize=10)
plt.tight_layout()
guardar("fig_p3_trayectorias")
print("Figuras guardadas en resultados/figuras")
