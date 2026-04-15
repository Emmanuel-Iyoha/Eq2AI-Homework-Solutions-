# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 13:00:02 2026

@author: HP
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

# --- Global Constants ---
P_total = 101000.0  # Pa

# DIPPR Constants for Vapor Pressure (Pa) and Temperature (K)
# Col 1: MeOH (A), Col 2: FAME (B), Col 3:Glycerol (C), Col 4:TG (D), Col 5:DG (E), Col 6:MG (F)
DIPPR = np.array([
    [82.718, 187.49, 99.986, 231.05, 211.13, 136.56],                       # A
    [-6904.5, -19153, -13808, -34387, -30743, -19205],                      # B
    [-8.8622, -22.989, -10.088, -26.765, -24.273, -4.922],                 # C
    [7.47e-6, 7.28e-6, 3.57e-19, 1.53e-18, 1.58e-18, 1.57e-18],             # D
    [2, 2, 6, 6, 6, 6]                                                      # E
])

def calc_psat_dippr(T):
    """Calculates Saturation Pressure for A,B,C,D,E,F given Temperature T (K)."""
    # Vectorized for A,B,C,D,E,F
    Psat = np.exp(
        DIPPR[0, :] + 
        DIPPR[1, :] / T + 
        DIPPR[2, :] * np.log(T) + 
        DIPPR[3, :] * (T ** DIPPR[4, :])
    )
    return Psat # Returns [PsatA, PsatB, PsatC, PsatD, PsatE, PsatF]

params = {
     "n_tray":10,
     "n_comp":6,
     'Feed':2.56, #feed florate (mol/min)
     'rr':2.0,
     'M_tray':0.25,  # Molar Holdup on Trays (mol)
     'M_cond':0.3, # Molar Holdup in Condenser (mol)
     'M_reb':0.6, # Molar Holdup in Reboiler (mol)
     'feed_stage_idx': 4, #index of feed stage at stage 5
     'P_total':101000.0, #p
     'x_feed': [0.46, 0.32, 0.10, 0.02, 0.02,]
     
       }

def bubble_point_error(T_guess, params):
    #unpacking the parameters
    n_tray, n_comp, Feed,rr,M_tray,M_cond,M_reb,feed_stage_idx,P_total,x_Feed = params.values()
    
    x_Feed=np.array([0.46, 0.32, 0.10, 0.02, 0.02,])
    
    Psats = calc_psat_dippr(T_guess)
    
    sum_x_Feed = x_Feed.sum()
    last_x_Feed = 1- sum_x_Feed
    
    P_calc =(
    x_feed[0] * Psats[0]+
    x_feed[1] * Psats[1]+
    x_feed[2] * Psats[2]+
    x_feed[3] * Psats[3]+
    x_feed[4] * Psats[4]+
    last_x_feed* Psats[5]
    )
    
    return P_calc - P_total

def solve_algebraic_variables(x_vector, T_guess_vector, P_total):
    """
    Newton Solver to find T for all 10 stages simultaneously and to cal the last component.
    Since stages are independent for Bubble Point, we can loop or map.
    """
    
    x_last_comp = 1.0 - np.sum(x_vector, axis=1)
    # Combine to get full composition matrix (Stages x 6 components)
    x_full = np.column_stack([x_vector, x_last_comp])
    
    T_solve = np.zeros_like(x_vector)
    
    # We iterate through each stage to solve for its Temperature
    for i in range(len(x_vector)):
        T_solve[i] = fsolve(bubble_point_error, T_guess_vector[i], args=(x_vector[i]), xtol=1e-6)[0]
    
    return x_last_comp, T_solve

# Global variable to store T for plotting later (since solve_ivp only returns x)
T_history = []
t_history = []

def distill_dae_system(t, x_flat, params, T_guess):
    
    #unpacking the parameters
    n_tray, n_comp,Feed,rr,M_tray,M_cond,M_reb,feed_stage_idx,P_total, x_Feed = params.values()
    
    ntray = n_tray
    ncomp = n_comp 
    n_diff = ncomp - 1 
    
    x_liquid = x_flat.reshape((ntray, n_diff))
    
    x_last_comp, T_stage = solve_algebraic_variables(x_liquid, T_guess, P_total)
    
    
    # Update the guess for the next step (basic stateful hack for ODE solvers)
    prev_T[:] = T_stage 
    
    
    
    # Store for visualization
    T_history.append(T_current.copy())
    t_history.append(t)

    D = x_Feed*Feed           # Distillate Flowrate (fixed split for this model)
    L = rr * D               # Liquid Flow in Rectifying Section
    V = L + D                # Vapor Flow Calculation
    FL = Feed + L            # Liquid Flow in Stripping Section
    W = Feed - D               # Bottom flowrate

    Psat = calc_psat_dippr(T_stage) # Vectorized P_sat calculation
    
    y_full = (x_full * Psat) / params.P_total


    # Material Balances (Differential Equations)
    dxdt = np.zeros((ntray, n_diff)) # Initialize derivative matrix
    
    # Condenser (0)
    dxdt[0, :] = (1/params.M_cond) * V * (y_full[1, :n_diff] - x_liquid[0, :])

    #Rectifying Section (Stages 2 to Feed-1)
    for i in range(1, params.feed_stage_idx):
        dxdt[i, :] = (1/M_tray) * (
        L * x_liquid[i-1, :] # Liquid from above
        + V * y_full[i+1, :n_diff] # Vapor from below
        - L * x_liquid[i, :] # Liquid leaving
        - V * y_full[i, :n_diff] # Vapor leaving
        )

      # feed stage
    dxdt[4, :] = (1/M_tray) * (
        Feed*x_Feed[:5] 
        + L*x_liquid[3, :] 
        + V*y_full[5, :5] 
        - FL*x_liquid[4, :] 
        - V*y_full[4, :5])

    # General stripping sections
    for i in range(5, 9):
        dxdt[i, :] = (1/M_tray) * (FL*x_liquid[i-1, :] + V*y_full[i+1, :5] - FL*x_liquid[i, :] - V*y_full[i, :5])

    # Reboiler (10)
    dxdt[9, :] = (1/M_reb) * (FL*x_liquid[8, :] - V*y_full[9, :5] - W*x_liquid[9, :])

    return dxdt


n_tray, n_comp,Feed,rr,M_tray,M_cond,M_reb,feed_stage_idx,P_total, x_Feed = params.values()
n_diff = n_comp-1
final_time = 60
x_initial = np.zeros(n_tray * n_diff )

# Initial Temperature Guess (DAE Initialization)
T_guess = np.full(n_tray, 350.0) # Start guessing 350K everywhere


# Clear history
T_history = []
t_history = []

# Wrapper function
fun = lambda t, x_flat: distill_dae_system(t, x_flat, params, T_guess)

print("Solving DAE System (this may take a moment due to internal algebraic loops)...")
sol = solve_ivp(fun, [0, final_time], x_initial, method='BDF', t_eval=np.linspace(0, final_time, 200))
print("Solution Complete.")



'my apologies sir for an incomplete assignment, this was the best i could do. Thank you sir '