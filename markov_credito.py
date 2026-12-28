# -*- coding: utf-8 -*-
"""
Funciones del proyecto: migración de calificaciones crediticias como cadena de Markov.

La calificación de una empresa al inicio de cada año, X_n, se modela como una
cadena de Markov homogénea con matriz de transición P de 9 x 9 y estados
    0: AAA   1: AA   2: A   3: BBB   4: BB   5: B   6: CCC/C   7: D   8: NR
Los 7 primeros son calificaciones vivas (transitorios); D (default) y NR (calificación
retirada) son absorbentes. Con este orden P queda en forma canónica:
    P = | Q  R |     Q: 7 x 7 (de viva a viva)
        | 0  I |     R: 7 x 2 (de viva a D o a NR)
Las matrices se guardan como probabilidades (0 a 1); los CSV vienen en porcentaje (0 a 100).
"""

import numpy as np

estados = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D", "NR"]
vivos = ["AAA", "AA", "A", "BBB", "BB", "B", "CCC/C"]


def agregarAbsorbentes(M):
    # M: las 7 filas que publica S&P (7 x 9, en porcentaje).
    # Regresa P de 9 x 9: divide cada fila entre su suma (así suma exactamente 1,
    # S&P redondea a 100 +- 0.1) y agrega las filas de D y NR, que son absorbentes.
    P = np.zeros((9, 9))
    for i in range(7):
        P[i, :] = M[i, :] / np.sum(M[i, :])
    P[7, 7] = 1.0      # p_DD = 1
    P[8, 8] = 1.0      # p_NR,NR = 1
    return P


def esEstocastica(P):
    # Revisa que p_ij >= 0 y que cada fila sume 1.
    m = len(P)
    for i in range(m):
        if abs(np.sum(P[i, :]) - 1) > 1e-9:
            return False
        for j in range(m):
            if P[i, j] < 0:
                return False
    return True


def leerGlobal(ruta):
    # Lee las matrices de S&P global 1981-2024 (tablas 33 a 40).
    # Regresa un diccionario {n: matriz a n años}, n = 1, 2, 3, 5, 7, 10, 15, 20.
    # La de n = 1 es P (el modelo); las demás son las observadas.
    archivo = open(ruta, encoding="utf-8")
    lineas = archivo.readlines()
    archivo.close()
    datos = {}
    for linea in lineas[1:]:                 # la primera línea son los nombres de las columnas
        partes = linea.strip().split(",")    # horizonte, de, AAA, AA, ..., D, NR
        n = int(partes[0])
        i = vivos.index(partes[1])
        if n not in datos:
            datos[n] = np.zeros((7, 9))
        for j in range(9):
            datos[n][i, j] = float(partes[j + 2])
    matrices = {}
    for n in datos:
        matrices[n] = agregarAbsorbentes(datos[n])
    return matrices


def leerMexico(ruta, estudio):
    # Lee las matrices promedio de S&P México (tablas 10 a 12), corporativos y financieras.
    # estudio = 2022 (datos 1997-2022) o 2020 (datos 1998-2020).
    # Regresa un diccionario {n: matriz a n años}, n = 1, 3, 5.
    archivo = open(ruta, encoding="utf-8")
    lineas = archivo.readlines()
    archivo.close()
    datos = {}
    for linea in lineas[1:]:
        # columnas: estudio, tabla, tipo, horizonte_meses, sector, de, a, porcentaje, nr_calculado
        partes = linea.strip().split(",")
        if int(partes[0]) != estudio or partes[2] != "promedio" or partes[4] != "corporativos_y_financieras":
            continue
        n = int(partes[3]) // 12             # meses a años
        i = vivos.index(partes[5])
        j = estados.index(partes[6])
        if n not in datos:
            datos[n] = np.zeros((7, 9))
        datos[n][i, j] = float(partes[7])
    matrices = {}
    for n in datos:
        for i in range(7):
            if np.sum(datos[n][i, :]) == 0:
                # Una fila vacía (ninguna empresa empezó en esa calificación) dividiría entre 0.
                # Para no inventar transiciones se marca como NR = 100%.
                print("Aviso: México", estudio, n, "años, sin empresas en", vivos[i], "-> se marca NR = 100%")
                datos[n][i, 8] = 100.0
        matrices[n] = agregarAbsorbentes(datos[n])
    return matrices


def repartirNR(P):
    # Tratamiento alternativo de NR ("retiro no informativo"): se quita el estado NR
    # y su probabilidad se reparte proporcionalmente en el resto de la fila:
    #     p'_ij = p_ij / (1 - p_i,NR)
    # Regresa una matriz de 8 x 8 (7 vivos + D).
    Pr = np.zeros((8, 8))
    for i in range(8):
        for j in range(8):
            Pr[i, j] = P[i, j] / (1 - P[i, 8])
    return Pr


def potencia(P, n):
    # Chapman-Kolmogorov (ejercicio 4): P^(m+n) = P^(m) P^(n), así que P^(n) = P^n.
    # Se multiplica P por sí misma n veces.
    Pn = np.eye(len(P))
    for k in range(n):
        Pn = Pn @ P
    return Pn


def diferencias(P, Pobs, n):
    # d_ij(n) = 100 * ((P^n)_ij - Pobs_ij), en puntos porcentuales, solo filas vivas.
    # d > 0: el modelo exagera esa transición; d < 0: la subestima.
    Pn = potencia(P, n)
    d = 100 * (Pn[0:7, :] - Pobs[0:7, :])
    return d


def resumen(d):
    # Error absoluto medio (MAE) de las diferencias, en total y por tipo de celda.
    # Regresa [todas, permanencia, default, NR, máximo]. Si no hay columna NR
    # (tratamiento repartido), el MAE de NR se regresa como nan.
    m = d.shape[1]
    todas = np.mean(np.abs(d))
    perm = 0.0
    for i in range(7):
        perm = perm + abs(d[i, i])           # diagonal: seguir en la misma calificación
    perm = perm / 7
    default = np.mean(np.abs(d[:, 7]))       # columna D
    if m == 9:
        nr = np.mean(np.abs(d[:, 8]))        # columna NR
    else:
        nr = np.nan
    maximo = np.max(np.abs(d))
    return [todas, perm, default, nr, maximo]


def celdaMaxima(d):
    # Nombre de la celda con el error más grande, por ejemplo "BB→NR".
    imax, jmax = 0, 0
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            if abs(d[i, j]) > abs(d[imax, jmax]):
                imax, jmax = i, j
    return vivos[imax] + "→" + estados[jmax]


# ===========================================================================
# PASO 2: cadenas absorbentes (explicación del proyecto, sección 5)
# ===========================================================================
# Con P en forma canónica, Q = P[0:7, 0:7] (de viva a viva) y R = P[0:7, 7:9] (de viva a D o NR).
# Por análisis de primer paso (como en los ejercicios 23, 32-35 y 37):
#     t = 1 + Q t      ->  (I - Q) t = 1      ->  t = N 1      años esperados hasta salir (a D o NR)
#     h = R_D + Q h    ->  (I - Q) h = R_D    ->  h = N R_D    probabilidad de terminar en D
# con la matriz fundamental N = (I - Q)^(-1) = I + Q + Q^2 + ...

def matrizFundamental(Q):
    # N = (I - Q)^(-1). N_ij = años esperados que una empresa que empieza en i pasa en j
    # antes de caer en D o salir a NR. I - Q es invertible porque los estados de Q son
    # transitorios (Q^n -> 0). Invertir es lo mismo que resolver los sistemas lineales de
    # los ejercicios 32-35, pero para todos los estados iniciales a la vez.
    m = len(Q)
    return np.linalg.inv(np.eye(m) - Q)


def tiempoAbsorcion(N):
    # Media y desviación estándar del tiempo hasta la absorción, para cada estado inicial.
    #     t = N 1                         (suma de cada fila de N)
    #     Var = (2N - I) t - t^2          (t^2: cada t_i al cuadrado)
    m = len(N)
    t = np.zeros(m)
    for i in range(m):
        t[i] = np.sum(N[i, :])
    var = (2 * N - np.eye(m)) @ t - t ** 2
    return t, np.sqrt(var)


def probAbsorcion(N, R):
    # B = N R. B[i, 0] = P(terminar en D), B[i, 1] = P(terminar en NR), empezando en i.
    # Cada fila de B suma 1: tarde o temprano la empresa termina en D o en NR.
    return N @ R


def cadenaCondicionada(Q, R):
    # Cadena condicionada a terminar en D (explicación, sección 5.4). Con h_i = P(terminar en D):
    #     P(X_1 = j | X_0 = i, termina en D) = p_ij h_j / h_i
    # Sigue siendo de Markov. Hacia NR la probabilidad es 0 (h_NR = 0) y hacia D es r_iD / h_i
    # (h_D = 1). Regresa la Q de la cadena condicionada.
    h = probAbsorcion(matrizFundamental(Q), R)[:, 0]
    m = len(Q)
    Qc = np.zeros((m, m))
    for i in range(m):
        for j in range(m):
            Qc[i, j] = Q[i, j] * h[j] / h[i]
    return Qc


def curvaDefault(P, nMax):
    # P(tau_D <= n) para n = 1, ..., nMax: la columna D de P^n (ejercicio 15). Como de D no se
    # sale, estar en D en el año n es haber caído en algún momento hasta n. Cuando n crece,
    # P^n se acerca a [[0, B], [0, I]] y la curva se acerca a B[i, 0].
    # Regresa una matriz de nMax x 7 (fila n-1 = año n).
    curva = np.zeros((nMax, 7))
    Pn = np.eye(len(P))
    for n in range(nMax):
        Pn = Pn @ P                        # P^(n+1) = P^n P  (Chapman-Kolmogorov)
        for i in range(7):
            curva[n, i] = Pn[i, 7]
    return curva


def cuasiEstacionaria(Q, iteraciones=5000):
    # Distribución cuasi-estacionaria (opcional, herramienta nueva): el vector nu con
    #     nu Q = rho nu,   sum(nu) = 1,   rho < 1.
    # Es como pi P = pi (ejercicios 36-40), pero con Q: a largo plazo, ENTRE LAS EMPRESAS QUE
    # SIGUEN CALIFICADAS, nu dice qué proporción hay en cada calificación, y cada año sale
    # una fracción 1 - rho de las que quedan.
    # Se calcula como pi(n) = pi(0) P^n (ejercicio 28): se multiplica por Q muchas veces,
    # normalizando cada vez para quedarse solo con las que siguen calificadas.
    m = len(Q)
    nu = np.ones(m) / m                    # empieza repartido por igual
    for k in range(iteraciones):
        siguiente = nu @ Q                 # un año más
        rho = np.sum(siguiente)            # fracción que sigue calificada
        nu = siguiente / rho               # se vuelve a normalizar
    return rho, nu


# ===========================================================================
# PASO 3: tiempo continuo (generador, problema de inmersión, uniformización)
# ===========================================================================
# En tiempo continuo la calificación X(t) cambia en cualquier instante, no solo cada año.
# La cadena se describe con un GENERADOR G (matriz de tasas), no con una matriz P:
#     g_ij >= 0 (i != j): tasa por año de saltar de i a j          (reloj exponencial de tasa g_ij)
#     g_ii = -(suma de g_ij, j != i) = -q_i                         (cada fila de G suma 0)
# Mientras está en i, cada destino j tiene su propio reloj exponencial de tasa g_ij; gana el que
# suena primero (exponenciales que compiten, sección 2, ejercicios 2 y 4b). Por eso el tiempo en i
# es exponencial de tasa q_i (media 1/q_i años) y salta a j con probabilidad g_ij / q_i.
# La matriz a t años es P(t) = e^(tG) = I + tG + (tG)^2/2! + ...  y cumple Chapman-Kolmogorov en
# tiempo continuo: P(s + t) = P(s) P(t), para s y t reales, no solo enteros.
# Problema de inmersión: dada la P a un año de S&P, ¿existe G válido con e^G = P? El candidato es
# G = log P. Si log P tiene alguna entrada negativa fuera de la diagonal, no es un generador.

def logMatriz(P, tol=1e-16, maxTerminos=10000):
    # Logaritmo de P con la serie de Taylor de log(1 + x) aplicada a A = P - I:
    #     log P = A - A^2/2 + A^3/3 - A^4/4 + ...
    # Converge si todos los eigenvalores de P están a distancia menor que 1 del 1 (se revisa).
    # Es el logaritmo "principal", el estándar (Israel, Rosenthal y Wei, 2001).
    m = len(P)
    A = P - np.eye(m)
    radio = np.max(np.abs(np.linalg.eigvals(A)))
    if radio >= 1:
        print("Aviso: la serie de log P no converge (radio espectral de P - I =", radio, ")")
    L = np.zeros((m, m))
    Ak = np.eye(m)
    for k in range(1, maxTerminos + 1):
        Ak = Ak @ A                             # A^k
        L = L + (-1) ** (k + 1) * Ak / k        # término k de la serie
        if np.max(np.abs(Ak)) / k < tol:        # el término ya es despreciable
            break
    return L


def expMatriz(A, terminos=30):
    # e^A con la serie de Taylor, I + A + A^2/2! + ... Para que la serie sea precisa, primero se
    # divide A entre 2^s hasta que sus entradas sean chicas y al final se eleva al cuadrado s veces:
    #     e^A = (e^(A / 2^s))^(2^s)      (Chapman-Kolmogorov: P(2t) = P(t) P(t))
    # Se usa para VERIFICAR la uniformización.
    m = len(A)
    s = 0
    while np.max(np.abs(A)) / 2 ** s > 0.5:
        s = s + 1
    B = A / 2 ** s
    E = np.eye(m)
    termino = np.eye(m)
    for k in range(1, terminos + 1):
        termino = termino @ B / k               # B^k / k!
        E = E + termino
    for k in range(s):
        E = E @ E
    return E


def negativos(G):
    # Lista de las entradas negativas fuera de la diagonal: [i, j, g_ij].
    # Si la lista está vacía (y las filas suman 0), G es un generador válido.
    lista = []
    m = len(G)
    for i in range(m):
        for j in range(m):
            if i != j and G[i, j] < 0:
                lista.append([i, j, G[i, j]])
    return lista


def ajusteDiagonal(G):
    # Corrección 1 (Israel, Rosenthal y Wei, 2001): las tasas negativas se vuelven 0 y la diagonal
    # se recalcula para que la fila sume 0. Toda la corrección cae en la diagonal: la empresa se
    # queda un poco más tiempo en su calificación.
    m = len(G)
    H = G.copy()
    for i in range(m):
        for j in range(m):
            if i != j and H[i, j] < 0:
                H[i, j] = 0.0
        H[i, i] = 0.0
        H[i, i] = -np.sum(H[i, :])              # g_ii = -(suma del resto de la fila)
    return H


def ajustePonderado(G):
    # Corrección 2 (Israel, Rosenthal y Wei, 2001): las tasas negativas se vuelven 0 y su suma, b_i,
    # se descuenta de las demás entradas de la fila (diagonal incluida) en proporción a su valor
    # absoluto:   h_ij = g_ij - b_i |g_ij| / c_i,   con c_i = |g_ii| + (suma de g_ij > 0, j != i).
    # La fila sigue sumando 0 y ninguna entrada positiva se vuelve negativa (b_i < c_i).
    m = len(G)
    H = G.copy()
    for i in range(m):
        b = 0.0
        c = abs(G[i, i])
        for j in range(m):
            if j != i and G[i, j] < 0:
                b = b - G[i, j]
            if j != i and G[i, j] > 0:
                c = c + G[i, j]
        if b == 0:
            continue                            # la fila ya era válida
        for j in range(m):
            if j != i and G[i, j] < 0:
                H[i, j] = 0.0
            else:
                H[i, j] = G[i, j] - b * abs(G[i, j]) / c
    return H


def esGenerador(G, tol=1e-12):
    # g_ij >= 0 fuera de la diagonal y cada fila suma 0.
    m = len(G)
    for i in range(m):
        if abs(np.sum(G[i, :])) > tol:
            return False
    return len(negativos(G)) == 0


def uniformizacion(G, t, tol=1e-14):
    # P(t) = e^(tG) usando un proceso de Poisson (sección 2). Se elige lam >= q_i para toda i y
    #     U = I + G / lam                      (es una matriz estocástica: la cadena "uniformizada")
    # Los "intentos de salto" llegan como un proceso de Poisson de tasa lam; en cada intento la
    # cadena se mueve con U (y con probabilidad 1 - q_i/lam se queda donde estaba). Entonces
    #     P(t) = suma sobre k de  P(K = k) U^k,     K ~ Poisson(lam t)
    # (probabilidad total: condicionar en el número de intentos hasta t, y P^(k) = U^k por
    # Chapman-Kolmogorov). Se suman términos hasta acumular 1 - tol de la probabilidad de Poisson.
    # Regresa P(t), lam y el número de términos usados.
    m = len(G)
    lam = 0.0
    for i in range(m):
        lam = max(lam, -G[i, i])
    if lam == 0:
        return np.eye(m), 0.0, 0
    U = np.eye(m) + G / lam
    pk = np.exp(-lam * t)                       # P(K = 0)
    acumulada = pk
    Pt = pk * np.eye(m)
    Uk = np.eye(m)
    k = 0
    while acumulada < 1 - tol:
        k = k + 1
        Uk = Uk @ U                             # U^k
        pk = pk * lam * t / k                   # P(K = k) = P(K = k-1) lam t / k
        acumulada = acumulada + pk
        Pt = Pt + pk * Uk
    return Pt, lam, k


def tiemposContinuos(G):
    # Análogo continuo del paso 2. Con G en forma canónica, G_Q = G[0:7, 0:7] y G_R = G[0:7, 7:9]:
    #     T = (-G_Q)^(-1) 1          años esperados (tiempo real) hasta caer en D o salir a NR
    #     B = (-G_Q)^(-1) G_R        probabilidad de terminar en D y en NR
    # (análisis de primer paso: en i se espera 1/q_i años y luego se salta a j con prob. g_ij/q_i).
    M = np.linalg.inv(-G[0:7, 0:7])
    T = np.zeros(7)
    for i in range(7):
        T[i] = np.sum(M[i, :])
    B = M @ G[0:7, 7:9]
    return T, B


def simularTrayectoria(G, i0, tFinal, rng):
    # Simula una empresa en tiempo continuo con exponenciales que compiten (sección 2): en el estado
    # i, cada destino j tiene un reloj Exponencial(g_ij); el primero que suena decide a dónde salta
    # y cuándo. D y NR no tienen relojes (absorbentes).
    # Regresa la lista de [tiempo, estado], empezando en [0, i0].
    m = len(G)
    tray = [[0.0, i0]]
    t = 0.0
    i = i0
    while True:
        tMin = np.inf
        jMin = -1
        for j in range(m):
            if j != i and G[i, j] > 0:
                reloj = rng.exponential(1 / G[i, j])     # media 1 / g_ij
                if reloj < tMin:
                    tMin, jMin = reloj, j
        if jMin == -1 or t + tMin > tFinal:     # absorbente, o el siguiente salto pasa de tFinal
            break
        t = t + tMin
        i = jMin
        tray.append([t, i])
    return tray


def simularPt(G, i0, t, nEmpresas, rng):
    # Estima la fila i0 de P(t) simulando nEmpresas trayectorias: fracción en cada estado en t.
    m = len(G)
    conteo = np.zeros(m)
    for e in range(nEmpresas):
        tray = simularTrayectoria(G, i0, t, rng)
        conteo[tray[-1][1]] += 1                # estado en el que está a tiempo t
    return conteo / nEmpresas


# Ejemplo de juguete (explicación del proyecto): S = {B, R, D}
if __name__ == "__main__":
    P = np.array([[0.90, 0.08, 0.02],
                  [0.20, 0.70, 0.10],
                  [0.00, 0.00, 1.00]])
    print(potencia(P, 2))      # P^2(B,D) = 0.046
    print("*********************")
    print(potencia(P, 3))      # P^3(B,D) = 0.0753
    print("*********************")
    Q = P[0:2, 0:2]            # transitorios: B y R
    N = matrizFundamental(Q)
    t, de = tiempoAbsorcion(N)
    print(N)                   # [[21.43, 5.71], [14.29, 7.14]]
    print(t)                   # [27.14, 21.43] años hasta el default
    print("*********************")
    G = logMatriz(P)           # generador candidato del ejemplo
    print(G)
    print(expMatriz(G))        # debe regresar P
