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
