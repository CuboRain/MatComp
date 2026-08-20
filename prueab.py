# -*- coding: utf-8 -*-
"""
Created on Thu Aug 20 16:12:00 2026
Análisis Numérico
ITAM 
Otoño 2026
20 de agosto de 2026

@author: 000216523
Factorización LU de una matriz de orden nxn
"""
# Definimos el nombre de la función y la variable de entrada
# Siempre recordar la entrada y salida del programa A, L U

def lu(A):
    import numpy as np
    import copy
    # variables, verificamos si A es una mtz. cuadrada
    (n,m)=np.shape(A)
    # Hay que formar las variables de salida
    L=np.eye(n)
    # Hay que tomar una copua de A y hacerla U para
    # Manipularla
    U=copy.copy(A)
    # Parte iterativa
    # desde 0 hasta n-1
    for k in range(n):
        k1 = k + 1 
        # vector columna desde k+1 hasta n (lo que queremos en cero)
        # dividido entre el a, osea el elemento de hasta arriba
        alfa = U[k1:n,k]/U[k,k]
        # vector fila beta T
        beta = U[k, k1:n]
        
        L[k1:n,k]=alfa
        # Seccion B, lo que queda de modificar de U
        # outer es un producto de vectores de manera q forme una matriz
        # Seccion B= ella misma - alfa x beta
        U[k1:n, k1:n]= U[k1:n, k1:n]-np.multiply.outer(alfa,beta)
        # para evitar "casi ceros", asignamos a 0
        U[k1:n,k]=np.zeros(len(alfa))
        
    return L,U
    
#Ejemplo:
    
import numpy as np        
A=np.array([[2, 3, -1, 4], [4, 7, -3, 11], [2, 0, 5, -4], [4, 5, 8, 12]])
b=np.array([10.0, -15.0, 25.0, -33.0])
(L,U)=lu(A)
import scipy as sp

y=sp.linalg.solve_triangular(L,b, lower=True)
x=sp.linalg.solve_triangular(U,y)
z=A@x -b
print("Debe acercarse a 0")
print(z)

# Inversa
(n, m) = np.shape(A)
X = np.zeros((n, n))
e=np.zeros(n)
for i in range(n):
    e[i]=1.0
    y=sp.linalg.solve_triangular(L,e, lower=True)
    X[0:n,i]=sp.linalg.solve_triangular(U,y)
    e[i]=0

Y=A@X -np.eye(n)
print("Inversa")
print(X)
W=np.linalg.inv(A)
Error=X-W
print("Inversa con python")
print(W)
print("Error")
print(Error)

