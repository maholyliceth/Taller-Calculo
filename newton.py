import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

pd.set_option('display.float_format', lambda v: f'{v:.9f}')


def f(x):
    return np.exp(-x) - x


def df(x):
    return -np.exp(-x) - 1


print(f'f(0)  = {f(0):.4f}')
print(f"f'(0) = {df(0):.4f}")

x = np.linspace(-0.5, 1.5, 300)
plt.figure(figsize=(7, 4))
plt.plot(x, f(x), label=r'$f(x)=e^{-x}-x$')
plt.axhline(0, color='k', lw=0.8)
plt.grid(alpha=0.3)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('La raíz está cerca de x ≈ 0.57')
plt.legend()
plt.show()


# Literal 2: se detiene cuando εa < εs (con εs = 0.0001 %) en vez de un número fijo de iteraciones
def newton_raphson(f, df, x0, es=0.0001, max_iter=100, valor_real=None):
    """Aplica Newton-Raphson desde x0 hasta que εa < es (%).
    Devuelve (raíz, filas) donde filas es una lista de diccionarios."""
    xi = float(x0)
    filas = [{
        'i': 0,
        'x_i': xi,
        'f(x_i)': f(xi),
        "f'(x_i)": df(xi),
        'εa (%)': np.nan,
        'εt (%)': abs((valor_real - xi) / valor_real) * 100 if valor_real else np.nan
    }]

    for i in range(1, max_iter + 1):
        dfx = df(xi)
        if dfx == 0:
            print(f"f'(x) = 0 en x = {xi}: el método no puede continuar.")
            break
        x_nuevo = xi - f(xi) / dfx
        ea = abs((x_nuevo - xi) / x_nuevo) * 100 if x_nuevo != 0 else np.inf
        et = abs((valor_real - x_nuevo) / valor_real) * 100 if valor_real else np.nan
        filas.append({
            'i': i,
            'x_i': x_nuevo,
            'f(x_i)': f(x_nuevo),
            "f'(x_i)": df(x_nuevo),
            'εa (%)': ea,
            'εt (%)': et
        })
        xi = x_nuevo
        if ea < es:
            break

    return xi, filas


VALOR_REAL = 0.56714329

# Literal 1: prueba con x0 = 1 y x0 = -1 (y también x0 = 0 para referencia)
for x0_val in [0, 1, -1]:
    raiz_k, filas_k = newton_raphson(f, df, x0=x0_val, es=0.0001, valor_real=VALOR_REAL)
    tabla_k = pd.DataFrame(filas_k).set_index('i')
    print(f'\n--- Newton-Raphson con x0 = {x0_val} ---')
    print(tabla_k)
    print(f'Raíz aproximada con x0 = {x0_val}: x = {raiz_k:.9f} en {len(tabla_k) - 1} iteraciones')

# Mantenemos x0 = 0 para las gráficas originales
raiz, filas = newton_raphson(f, df, x0=0, es=0.0001, valor_real=VALOR_REAL)
tabla = pd.DataFrame(filas).set_index('i')

x = np.linspace(-0.1, 1.0, 300)
plt.figure(figsize=(8, 5))
plt.plot(x, f(x), 'b', lw=2, label=r'$f(x)=e^{-x}-x$')
plt.axhline(0, color='k', lw=0.8)

colores = ['tab:red', 'tab:orange', 'tab:green', 'tab:purple']
for k in range(len(filas) - 1):
    xi, xs = filas[k]['x_i'], filas[k + 1]['x_i']
    xt = np.linspace(min(xi, xs) - 0.05, max(xi, xs) + 0.05, 50)
    plt.plot(xt, f(xi) + df(xi) * (xt - xi), '--', color=colores[k % len(colores)], label=f'Tangente en $x_{k}$')
    plt.plot([xi, xi], [0, f(xi)], ':', color='gray')
    plt.plot(xi, f(xi), 'o', color=colores[k % len(colores)])
    plt.plot(xs, 0, 'x', color=colores[k % len(colores)], ms=9)

plt.ylim(-0.6, 1.1)
plt.grid(alpha=0.3)
plt.xlabel('x')
plt.ylabel('f(x)')
plt.title('Newton-Raphson: cada tangente corta al eje x en la siguiente aproximación')
plt.legend()
plt.show()

it = tabla.index[1:]
plt.figure(figsize=(7, 4))
plt.semilogy(it, tabla['εt (%)'][1:].clip(lower=1e-14), 'o-', label='εt (%) verdadero')
plt.semilogy(it, tabla['εa (%)'][1:], 's--', label='εa (%) aproximado')
plt.xticks(it)
plt.grid(alpha=0.3, which='both')
plt.xlabel('Iteración')
plt.ylabel('Error (%) — escala log')
plt.title('Convergencia cuadrática de Newton-Raphson')
plt.legend()
plt.show()


# Literal 3: falsa posición en [0, 1] y comparación con Newton-Raphson
def falsa_posicion(f, xl, xu, es=0.0001, max_iter=100, valor_real=None):
    """Aplica el método de falsa posición en [xl, xu] hasta que εa < es (%)."""
    xl, xu = float(xl), float(xu)
    filas_fp = []
    xr_anterior = None

    for i in range(1, max_iter + 1):
        fl, fu = f(xl), f(xu)
        xr = xu - (fu * (xl - xu)) / (fl - fu)
        fr = f(xr)
        ea = abs((xr - xr_anterior) / xr) * 100 if xr_anterior is not None and xr != 0 else np.nan
        et = abs((valor_real - xr) / valor_real) * 100 if valor_real else np.nan
        filas_fp.append({
            'i': i,
            'xl': xl,
            'xu': xu,
            'xr': xr,
            'f(xr)': fr,
            'εa (%)': ea,
            'εt (%)': et
        })
        if xr_anterior is not None and ea < es:
            break
        if fl * fr < 0:
            xu = xr
        elif fl * fr > 0:
            xl = xr
        else:
            break
        xr_anterior = xr

    return xr, pd.DataFrame(filas_fp).set_index('i')


raiz_fp, tabla_fp = falsa_posicion(f, xl=0, xu=1, es=0.0001, valor_real=VALOR_REAL)
print('\n--- Falsa Posición en [0, 1] ---')
print(tabla_fp)
print(f'Falsa Posición [0, 1]: x = {raiz_fp:.9f} en {len(tabla_fp)} iteraciones')

_, filas_nr1 = newton_raphson(f, df, x0=1, es=0.0001, valor_real=VALOR_REAL)
tabla_nr1 = pd.DataFrame(filas_nr1).set_index('i')

print('\n--- Comparación de iteraciones (εs = 0.0001 %) ---')
print(f'Newton-Raphson (x0 = 0): {len(tabla) - 1} iteraciones')
print(f'Newton-Raphson (x0 = 1): {len(tabla_nr1) - 1} iteraciones')
print(f'Falsa Posición [0, 1]   : {len(tabla_fp)} iteraciones')
print('Conclusión: Newton-Raphson converge más rápido que falsa posición.')

