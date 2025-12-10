import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# --------------------------
# params
# --------------------------
eps = 2
n0  = 0.8

alpha = 0.13    
beta  = 5* alpha    # beta/alpha = 5 and should be lees than 1
mu    = 0.0
eta   = 1.0

#payoff A1
A1 = np.array([[0.5, 1.0],
               [1.0, 1.25]])

# payoff matrices A0 used in the paper (fig3)
A0_list = [
    np.array([[3.9, 1.0],
              [2.0, 0.25]]),

    np.array([[2.7, 1.0],
              [2.0, 1.25]]),

    np.array([[3.0, 1.0],
              [3.2, 1.25]]),

    np.array([[3.0, 1.0],
              [3.2, 0.25]]),

    np.array([[2.5, 1.0],
              [2.0, 0.25]])
]

# Initial conditions for the dynamic
z0 = [0.99, 0.01, 0.0, 0.0, 0.7] 


def dynamics(t, z, A0):
    s, e, i, r, x = z

    # environment
    n = n0 - eps * i
    n = np.clip(n, 0, 1)

    # A(n) = (1-n)A0 + n A1
    A = (1-n)*A0 + n*A1
    Rn, Sn = A[0,0], A[0,1]
    Tn, Pn = A[1,0], A[1,1]

    # payoffs
    fC = Rn * x + Sn * (1-x)
    fD = Tn * x + Pn * (1-x)
    dx = x * (1-x) * (fC - fD)

    # transmission
    beta_eff = beta * (1 - x)

    ds = -beta_eff * s * i + mu * r
    de =  beta_eff * s * i - eta * e
    di =  eta * e - alpha * i
    dr =  alpha * i - mu * r

    return [ds, de, di, dr, dx]


def simulate(A0, T=200):
    sol = solve_ivp(
        fun=lambda t,z: dynamics(t,z,A0),
        t_span=(0,T),
        y0=z0,
        t_eval=np.linspace(0,T,2000)
    )
    return sol


# Plot 1: Quadrant I (two slope cases)


fig1, axes1 = plt.subplots(1, 2, figsize=(10, 4))

titles_Q1 = [
    "Q1 (large slope / Oscillating TOC)",     # A0_list[0]
    "Q1 (small slope / Diminishing TOC)"      # A0_list[4]
]

A0_idx_Q1 = [0, 4]  

for k, idx in enumerate(A0_idx_Q1):
    A0 = A0_list[idx]
    sol = simulate(A0)
    i = sol.y[2]
    x = sol.y[4]
    
    axes1[k].plot(x, i, 'b')
    axes1[k].set_title(titles_Q1[k])
    axes1[k].set_xlabel("x")
    axes1[k].set_ylabel("i")

plt.tight_layout()
plt.show()



# --------------------------
# Plot 2: Quadrants II, III, IV 

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 4))

titles_rest = [
    "Quadrant II (Anti-coordination)",
    "Quadrant III (Coordination Game)",
    "Quadrant IV (Defection-dominant)"
]

A0_idx_rest = [1, 2, 3]  # indices for Quadrants II–IV

for k, idx in enumerate(A0_idx_rest):
    A0 = A0_list[idx]
    sol = simulate(A0)
    i = sol.y[2]
    x = sol.y[4]
    
    axes2[k].plot(x, i, 'b')
    axes2[k].set_title(titles_rest[k])
    axes2[k].set_xlabel("x")
    axes2[k].set_ylabel("i")

plt.tight_layout()
plt.show()
