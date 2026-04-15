#import the required python libraries
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
def cstr_model(t, y, params):
    '''
    Define the system of 4 ODEs for the CSTR with variable volume.
    y = [CA,TR, Tj, VR ]
    '''
    #unpack the state variables
    CA, TR, Tj, VR= y 
    #unpack the parameters
    Ko, E, R, rho, cp, lam, U, AJ, Cao, To, Fj, Tcin, Vj, rhoj, Cj, Fo, Kv = params.values()
    #outlet flow rate is equal to inlet flow rate since volume is constant
    F = Fo
    # Reaction rate
    K = Ko * np.exp(-E/ (R * TR))
    rA = K * CA
    # Heat transfer rate
    Q = U* AJ *(TR - Tj)
    #---- system of 4 ordinary Differential Equations---
    dCA_dt = (Fo * Cao - Fo * CA - VR * rA)/VR
    dTR_dt= (Fo*rho*cp*To - Fo*rho*cp*TR - lam*VR*rA - Q )/(VR*rho*cp)
    dTj_dt = (Fj*rhoj*Cj*Tcin - Fj*rhoj*Cj*Tj + Q)/( Vj*rhoj*Cj)
    dVR_dt = Fo -F 
    return [dCA_dt, dTR_dt, dTj_dt,dVR_dt]
#--- simulation and plotting---
# Parameters 
params = {
    'Ko': 20.75e5,  #s^-1
    'E': 69.71e6,   #J/kmol
    'R': 8314,      #J/(kmol*k)
    'rho': 801,     #kg/m^3
    'cp': 3137,     #J/(kg*k)
    'lam': -69.71e6, #J/kmol(exothermic)
    'U': 851,       #W/(m^2*k)
    'AJ': 101,      #m^2
    'Cao': 5,       #kmol/m^3
    'To': 350,      #k
    'Fj': 0.015,    #m^3/5(A reasonable steady state values)
    'Tcin':294,     #k
    'Vj':10.1,      #m^3 
    'rhoj': 1000,   #kg/m^3 
    'cj': 4183,    #J/(kg*k)
    'Fo': 0.05,   # constant inlet flow 
    'Kv': 0.000425, # outflow constant s^-1
    }
#initial conditions
CA0 = params['Cao'] #inlet flowrate
TR0 = 350.0 
Tj0 = 350
VR0 = 102.0 # so the constant volume is 102.0
# Initial condition must be a vector of same size as the derivatives
y0 = [CA0, TR0, Tj0, VR0]
# Time span for the simulation
t_span = (0, 10800)
t_eval = np.linspace(t_span[0],t_span[1], 10800)
# Solve the ODE system 
# Default method is the Runge-kutta 4 ('RK45').
sol = solve_ivp(
    fun=cstr_model,
    t_span = t_span,
    y0=y0, 
    args = (params,),
    t_eval=t_eval,
    method = 'BDF')
y = sol.y
t = sol.t/3600
CA = y[0,:]
TR = y[1,:]
Tj = y[2,:]
VR = y[3,:]
conversion = (CA0 - CA)/CA0 * 100

plt.figure()
plt.plot(t, conversion, label = 'conversion')
plt.xlabel('Time(hr)', fontsize = 20)
plt.ylabel('conversion(%)', fontsize = 20)
plt.grid(True)
plt.legend(fontsize = 20)
plt.xlim(left = 0)
plt.title(f'conversion final value = {conversion[-1]:.2f}%')
plt.show()
# Plotting the results
plt.style.use('seaborn-v0_8-whitegrid')
fig, axs = plt.subplots(2,2,figsize=(14,10))   

# Concentration plot
axs[0,0].plot(t, CA, label=r'$c_A(t)$')
axs[0,0].plot(t, CA0-CA, label='$c_B(t)$')
axs[0,0].set_title('Reactant Concentration', fontsize=20)
axs[0,0].set_xlabel('Time(hr)', fontsize=20)
axs[0,0].set_ylabel(r'Concentration $(kmol/m^3)$', fontsize=20)
axs[0,0].grid(True)
axs[0,0].legend(fontsize=20)
axs[0,0].set_xlim(left=0)

# Reactor Temprature plot
axs[0,1].plot(t,TR, 'r-', label=r'$T_R(t)$')
axs[0,1].set_title('Reactor Temperature', fontsize=20)
axs[0,1].set_xlabel('Time(hr)', fontsize=20)
axs[0,1].set_ylabel(r'Temperature $T_R(k)$', fontsize=20)
axs[0,1].grid(True)
axs[0,1].legend(fontsize=20)
axs[0,1].set_xlim(left=0)

# Jacket Temperature plot
axs[1,0].plot(t,Tj, 'g-', label=r'$T_j(t)$')
axs[1,0].set_title('Jacket Temperature', fontsize=20)
axs[1,0].set_xlabel('Time(hr)', fontsize=20)
axs[1,0].set_ylabel(r'Temperature $T_j(k)$', fontsize=20)
axs[1,0].grid(True)
axs[1,0].legend(fontsize=20)
axs[1,0].set_xlim(left=0)

#Reactor Volume plot
axs[1,1].plot(t,VR, 'm-', label=r'$V_R(t)$')
axs[1,1].set_title('Reactor Volume', fontsize=20)
axs[1,1].set_xlabel('Time(hr)', fontsize=20)
axs[1,1].set_ylabel(r'Volume $V_R (m^3)$', fontsize=20)
axs[1,1].grid(True)
axs[1,1].legend(fontsize=20)
axs[1,1].set_xlim(left=0)
plt.tight_layout()
plt.show()