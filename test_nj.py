import numpy as np
import scipy.linalg

def exact_foh(omega, zeta, dt):
    # A = [[0, 1], [-omega**2, -2*zeta*omega]]
    # B = [[0], [-1]]
    A = np.array([[0, 1], [-omega**2, -2*zeta*omega]])
    B = np.array([[0], [-1]])
    
    # Augmented matrix for state [x, v, u, u_dot]
    # du/dt = u_dot
    # du_dot/dt = 0
    # dx/dt = v
    # dv/dt = -omega**2 x - 2*zeta*omega v - u
    
    M = np.zeros((4, 4))
    M[0:2, 0:2] = A
    M[0:2, 2:3] = B
    M[2, 3] = 1
    
    M_exp = scipy.linalg.expm(M * dt)
    
    # x(t+dt) = M_exp[0:2, 0:2] x(t) + M_exp[0:2, 2] u(t) + M_exp[0:2, 3] u_dot(t)
    # u_dot(t) = (u(t+dt) - u(t)) / dt
    
    A_d = M_exp[0:2, 0:2]
    # Coeff for u(t): M_exp[0:2, 2] - M_exp[0:2, 3] / dt
    B_d0 = M_exp[0:2, 2] - M_exp[0:2, 3] / dt
    # Coeff for u(t+dt): M_exp[0:2, 3] / dt
    B_d1 = M_exp[0:2, 3] / dt
    
    return A_d, B_d0, B_d1

def nigam_jennings_explicit(omega, zeta, dt):
    omega_d = omega * np.sqrt(1 - zeta**2)
    E = np.exp(-zeta * omega * dt)
    S = np.sin(omega_d * dt)
    C = np.cos(omega_d * dt)
    
    A11 = E * (zeta / np.sqrt(1 - zeta**2) * S + C)
    A12 = E / omega_d * S
    A21 = -omega * E / np.sqrt(1 - zeta**2) * S
    A22 = E * (C - zeta / np.sqrt(1 - zeta**2) * S)
    A = np.array([[A11, A12], [A21, A22]])
    
    # from typical NJ formulas
    B11 = E * (((2*zeta**2 - 1)/(omega**2 * dt) + zeta/omega)*S/omega_d + (2*zeta/(omega**3 * dt) + 1/omega**2)*C) - 2*zeta/(omega**3 * dt)
    B12 = -E * ((2*zeta**2 - 1)/(omega**2 * dt)*S/omega_d + 2*zeta/(omega**3 * dt)*C) - 1/omega**2 + 2*zeta/(omega**3 * dt)
    
    B21 = E * (((2*zeta**2 - 1)/(omega**2 * dt) + zeta/omega)*(C - zeta/np.sqrt(1 - zeta**2)*S) - (2*zeta/(omega**3 * dt) + 1/omega**2)*(omega_d*S + zeta*omega*C)) + 1/(omega**2 * dt)
    B22 = -E * ((2*zeta**2 - 1)/(omega**2 * dt)*(C - zeta/np.sqrt(1 - zeta**2)*S) - 2*zeta/(omega**3 * dt)*(omega_d*S + zeta*omega*C)) - 1/(omega**2 * dt)
    
    B0 = np.array([B11, B21])
    B1 = np.array([B12, B22])
    return A, B0, B1

omega = 2 * np.pi / 1.0
zeta = 0.05
dt = 0.01

A_d, B_d0, B_d1 = exact_foh(omega, zeta, dt)
A, B0, B1 = nigam_jennings_explicit(omega, zeta, dt)

print("A exact:")
print(A_d)
print("A NJ:")
print(A)

print("B0 exact:")
print(B_d0)
print("B0 NJ:")
print(B0)

print("B1 exact:")
print(B_d1)
print("B1 NJ:")
print(B1)
