#import the required python libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
def V_values(t):
    if 0 <= t < 6:
        return 1.0
    elif 6 <= t < 11:
        return 0.5
    else:
        return 1.5
def DC_motor_model(t, y, params):
   
    #unpack the state variables
    Ia, thetaDot= y 
    #unpack the parameters
    J,b,K,R,L,= params.values()
    #calling the v values
    V = V_values(t)
    #---- system of 2 ordinary Differential Equations---
    dIa_dt = (V-K*thetaDot-R*Ia)/L
    dthetaDot_dt = (K*Ia-b*thetaDot)/J
    return [dIa_dt, dthetaDot_dt]
#--- simulation and plotting---
# Assigning Parameters 
params = {
   'J':0.1,     #kgm^2
   'b':0.1,     #Nms/rad
   'K':0.01,    #Nm/A or Vs/rad
   'R':1,       #ampre
   'L':0.5      #H
    }

#initial conditions
Ia0 = 0
thetaDot0 = 0 
# Initial condition must be a vector of same size as the derivatives
y0 = [Ia0, thetaDot0]
# Time span for the simulation
t_span = (0, 15)
t_eval = np.linspace(t_span[0],t_span[1], 200)

# Solve the ODE system 
# Default method is the Runge-kutta 4 ('RK45'). 
sol = solve_ivp(
    fun=DC_motor_model,
    t_span = t_span,
    y0=y0, 
    args = (params,),
    t_eval=t_eval,
    method = 'BDF')
y = sol.y
t = sol.t
Ia = y[0,:]
thetaDot = y[1,:]
for t in t: 
    v_plot = V_values(t)

# Plotting the results
plt.style.use('seaborn-v0_8-whitegrid')
fig, axs = plt.subplots(2,2,figsize=(14,10))   

# speed plot
axs[0,0].plot(sol.t, thetaDot, label=r'$W(t)$')
axs[0,0].set_title('Motor Speed', fontsize=20)
axs[0,0].set_xlabel('Time(s)', fontsize=20)
axs[0,0].set_ylabel(r'Angular Velocity$(rad/s)$', fontsize=20)
axs[0,0].grid(True)
axs[0,0].legend(fontsize=20)
axs[0,0].set_xlim(left=0)

# Armature current
axs[0,1].plot(sol.t, Ia, 'r-', label=r'$ia(t)$')
axs[0,1].set_title('Armature Current', fontsize=20)
axs[0,1].set_xlabel('Time(s)', fontsize=20)
axs[0,1].set_ylabel(r'Amarture Current$(A)$', fontsize=20)
axs[0,1].grid(True)
axs[0,1].legend(fontsize=20)
axs[0,1].set_xlim(left=0)


# voltage plot
axs[1,0].plot(sol.t,v_plot, 'm-', label=r'$V(t)$')
axs[1,0].set_title('Input Voltage Signal', fontsize=20)
axs[1,0].set_xlabel('Time(s)', fontsize=20)
axs[1,0].set_ylabel(r'Input Voltage$V$', fontsize=20)
axs[1,0].grid(True)
axs[1,0].legend(fontsize=20)
axs[1,0].set_xlim(left=0)
plt.tight_layout()
plt.show()