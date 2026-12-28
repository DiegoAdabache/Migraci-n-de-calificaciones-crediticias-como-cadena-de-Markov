# Migraci-n-de-calificaciones-crediticias-como-cadena-de-Markov
Repositorio para almacenar los archivos del proyecto Migración de calificaciones crediticias como cadena de Markov para la clase de Procesos estocásticos.


La industria financiera modela la calificación crediticia de una empresa como una cadena de Markov
homogénea: con una matriz de transición anual P, la probabilidad de incumplimiento (default) a
n años se obtiene de Pn. Probamos este supuesto con las matrices que publica S&P para empresas
de todo el mundo (1981–2024) y para México en escala nacional (1997–2022 y 1998–2020). Primero
comparamos Pn con las matrices observadas a n años (ecuaciones de Chapman–Kolmogorov):
el modelo acierta a 2–3 años (error medio de 0.19–0.35 puntos porcentuales por celda), pero a
horizontes largos subestima sistemáticamente el default y la permanencia y exagera los retiros de
calificación. Después usamos la teoría de cadenas absorbentes para obtener cantidades que los
datos no dan directamente: la mayoría de las empresas termina sin calificación y no en default,
una empresa BBB permanece calificada 15. 6 años en promedio y, si cae en default, tarda 18.2
años. Por último, pasamos a tiempo continuo resolviendo el problema de inmersióne G=P: la
matriz global es prácticamente inmersible y la mexicana no; el modelo continuo da probabilidades
a plazos no enteros y muestra que la regla “anual entre cuatro” falla en las calificaciones más
riesgosas, pero no corrige la falla de Chapman–Kolmogorov. Concluimos que la falla proviene de
suponer una sola matriz para todos los años y todas las empresas.

Requiere Python 3 con `numpy` y `matplotlib`. Desde esta carpeta:

```
python correr_todo.py
```

Corre los seis scripts en orden (unos 10 segundos) y se detiene si alguno falla. También se puede correr cada script por separado, desde esta misma carpeta:

| Script | Qué hace |
|---|---|
| `01_paso1_chapman_kolmogorov.py` | Paso 1: compara Pⁿ con las matrices observadas a n años (prueba de Chapman–Kolmogorov) |
| `02_paso1_figuras.py` | Figuras del paso 1 |
| `03_paso2_matriz_fundamental.py` | Paso 2: cadena absorbente; matriz fundamental, tiempos, probabilidades de absorción, cuasi-estacionaria |
| `04_paso2_figuras.py` | Figuras del paso 2 |
| `05_paso3_tiempo_continuo.py` | Paso 3: generador (log P), correcciones de Israel–Rosenthal–Wei, uniformización, simulación |
| `06_paso3_figuras.py` | Figuras del paso 3 |

`markov_credito.py` contiene las funciones que usan todos los scripts (no lleva número porque Python no permite importar un módulo cuyo nombre empieza con un dígito). Si se corre solo, resuelve un ejemplo pequeño de prueba.

Las salidas se guardan en `resultados/tablas` (CSV y `.tex`) y `resultados/figuras` (PDF y PNG). Las carpetas se crean solas.

## Modelo

- Estados: AAA, AA, A, BBB, BB, B, CCC/C (categorías completas, sin modificadores +/−), D (default) y NR (calificación retirada). D y NR son absorbentes.
- Tratamiento principal de NR: absorbente. Alternativo (paso 1): NR repartido proporcionalmente en cada fila.
- Cada fila publicada se normaliza para sumar exactamente 1.



