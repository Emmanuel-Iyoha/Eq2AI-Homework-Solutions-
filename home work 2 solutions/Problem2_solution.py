import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d import Axes3D 
from scipy.integrate import solve_ivp



L = 0.01
N = 50 
dx = dy = L/(N-1)
rho = 2330
cp= 700
k = 130 
qdot = 5e8
alpha = k/(rho*cp)  # 
beta = qdot/(rho*cp)



def ODE_solver(t,T_flat,alpha, beta, L, N, dx,dy):

    T = T_flat.reshape((N, N))
    dTdt = np.zeros_like(T)

    
    x = np.linspace(0, L, N)
    y = np.linspace(0, L, N)
    X, Y = np.meshgrid(x, y)
    #Defining the core region (Mask)
    core1_mask = (X >= 0.2*L) & (X <= 0.4*L) & (Y >= 0.2*L) & (Y <= 0.4*L)
    core2_mask = (X >=0.6 *L) & (X<= 0.8*L) & (Y >= 0.6*L) & (Y <= 0.8*L)
    for i in range(1, N-2):
        for j in range (1, N-2):
            
            
            dTdt[i,j] = alpha*((T[i+1,j] -2*T[i,j] + T[i-1,j])/dx**2 + 
                          (T[i,j+1] -2*T[i,j] + T[i,j-1])/dy**2)
            
            if t < 0.05:
                if core1_mask[i, j]:
                    dTdt[i,j] += beta
                else:
                    dTdt[i,j] += 0
            else:
                if core2_mask[i, j]:
                    dTdt[i,j] += beta
                else:
                    dTdt[i,j] += 0

            
    return dTdt.flatten()
            
#simulation
# initial conditions
Tsink = 25 * np.ones((N, N))
T = Tsink.flatten()       
t_final = 0.1
#Solve using solve ivp 
sol = solve_ivp(ODE_solver, [0, t_final],T , method='RK45', 
                t_eval=np.linspace(0, t_final, 3),
                args=(alpha,beta, L, N, dx, dy))

#plot visualization
x = np.linspace(0, L, N)
y = np.linspace(0, L, N)

for i, t in enumerate(sol.t):
    plt.figure(figsize=(5, 4))
    # Reshape the 1D solution back to 2D for plotting
    T_plot = sol.y[:, i].reshape((N, N))
    
    cp = plt.contourf(x, y, T_plot, levels=50, cmap='magma')
    plt.colorbar(cp, label='Temp (K)')
    plt.title(f"2D heat map @ t = {t:.3f}s")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.show()






