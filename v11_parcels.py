import numpy as np

class Parcels:
    def __init__(self, n_iterations:int = 1000, n_parcels:int = 100):
        
        self.n = n_parcels

        # Positional values:
        self.r = np.zeros(shape=(n_iterations, n_parcels))
        self.z = np.zeros(shape=(n_iterations, n_parcels))

        # Velocity & mechanics
        self.vr = np.zeros(shape=(n_iterations, n_parcels))     # Radial velocity [m/s]
        self.vz = np.zeros(shape=(n_iterations, n_parcels))     # Vertical velocity [m/s]
        self.vt = np.zeros(shape=(n_iterations, n_parcels))     # Azimuthal velocity [m/s]
        self.angularmomentum = np.ones(shape=(n_iterations, n_parcels))            # Angular momentum of parcels as they enter in r = 200e3

        # Thermodynamics:
        self.mass = np.ones(shape=(n_iterations, n_parcels))      # Mass of parcels
        self.P = np.zeros(shape=(n_iterations, n_parcels))        # Pressure
        self.T = np.zeros(shape=(n_iterations, n_parcels))        # Temperature
        self.rho = np.zeros(shape=(n_iterations, n_parcels))      # Density
        self.V = np.zeros(shape=(n_iterations, n_parcels))        # Volume
        self.e = np.zeros(shape=(n_iterations, n_parcels))        # Vapor pressure
        self.es = np.zeros(shape=(n_iterations, n_parcels))       # Saturation pressure
        self.mu = np.zeros(shape=(n_iterations, n_parcels))       # Mass ratio of vapor
        self.mus = np.zeros(shape=(n_iterations, n_parcels))      # Saturation mass ratio
        self.q = np.zeros(shape=(n_iterations, n_parcels))        # Condensed water
        self.Tv = np.zeros(shape=(n_iterations, n_parcels))        # Virtual Temperature

        self.ar = np.zeros(shape=(n_iterations, n_parcels))        # Radial force
        self.az = np.zeros(shape=(n_iterations, n_parcels))        # Vertical force
        self.dQ = np.zeros(shape=(n_iterations, n_parcels))        # Latent heat
        # self.rhov = np.zeros(shape=(n_iterations, n_parcels))      # Virtual Density

    def update_positions(self, ar, az, t, dt):
        # Update vertical velocity and position (simple explicit Euler)
        # Vertical
        self.vz[t+1, :] = self.vz[t, :] + az * dt
        self.z[t+1, :]  = self.z[t, :]  + self.vz[t+1, :] * dt

        # Radial
        self.vr[t+1, :] = self.vr[t, :] + ar * dt
        self.r[t+1, :]  = self.r[t, :]  + self.vr[t+1, :] * dt

        # Angular momentum:
        # self.angularmomentum[t+1, :] = self.angularmomentum[t, :] + (at * dt)

        # Simple reflecting boundaries, radially:
        parcels_across_r0 = np.argwhere(self.r[t+1, :] < 0.0)
        self.r[t+1, parcels_across_r0] *= -1.0
        self.vr[t+1, parcels_across_r0] *= -1.0

        # Simple reflecting boundaries, vertically:
        parcels_across_z0 = np.argwhere(self.z[t+1, :] < 0.0)
        self.z[t+1, parcels_across_z0] *= -1.0
        self.vz[t+1, parcels_across_z0] *= -0.1

    def heat_saturated(self, epsilon, t, cp_v, cp_d, L, g):
        # Teten's formula for saturation pressure:
        T_c = self.T[t+1, :] - 273.15  # Convert to celsius for formula
        self.es[t+1, :] = 610.78*np.exp(17.27*T_c/(T_c + 237.3))     # Pa

        # self.e[t, :] = self.mu[t, :]*self.P[t, :] / epsilon



        self.mus[t+1, :] = epsilon * self.es[t+1, :] / self.P[t+1, :] 


        dq_cond = np.maximum(self.mu[t+1, :] - self.mus[t+1, :], 0.0)

        dm = self.mass[t, :] * dq_cond / (1 + self.mu[t, :])

        parcels_saturated = np.argwhere(dq_cond > 0)
        # compute moist specific heat (per kg dry air):
        self.mass[t+1, parcels_saturated] = self.mass[t, parcels_saturated] - dm[parcels_saturated]
        cp_m = cp_d + self.mu[t+1, parcels_saturated] * cp_v   # J/(kg dry-air K), approximate
        # latent heat released per kg dry air:
        dQ = L * dq_cond[parcels_saturated]   # J per kg dry air
        # dz = self.z[t, parcels_saturated] - self.z[t-1, parcels_saturated]
        # dT = (dQ - dz*g) / cp_m
        dT = dQ / cp_m
        self.dQ[t+1, parcels_saturated] = dQ
        self.T[t+1, parcels_saturated] = self.T[t+1, parcels_saturated] + dT
        self.mu[t+1, parcels_saturated] = self.mus[t+1, parcels_saturated]
    

    def reset_parcels(self, height, radius, t):

        mask = (self.r[t+1, :] > radius) | (self.z[t+1, :] > height) | (t <= 480*np.arange(self.n))
        
        #reset positions
        self.r[t+1, mask] = self.r[0, mask]
        self.z[t+1, mask] = np.random.rand(np.sum(mask))*250/2
        
        #reset velocity & angular momentum
        self.angularmomentum[t+1, mask] = self.angularmomentum[0, mask]
        
        # Velocity & mechanics
        self.vr[t+1, mask] = self.vr[0, mask]
        self.vz[t+1, mask] = self.vz[0, mask]
        self.vt[t+1, mask] = self.vt[0, mask]
        self.angularmomentum[t+1, mask] = self.angularmomentum[0, mask]
        self.mass[t+1, mask] = self.mass[0, mask]

        # Thermodynamics:
        self.mu[t+1, mask] = 0
        self.mu[t, mask] = 0
        self.P[t+1, mask] = self.P[0, mask]
        self.T[t+1, mask] = self.T[0, mask]
        self.rho[t+1, mask] = self.rho[0, mask]
        self.V[t+1, mask] = self.V[0, mask]
        self.e[t+1, mask] = self.e[0, mask]
        self.es[t+1, mask] = self.es[0, mask]
        self.mus[t+1, mask] = self.mus[0, mask]
        self.q[t+1, mask] = self.q[0, mask]
        self.Tv[t+1, mask] = self.Tv[0, mask]

        self.ar[t+1, mask] = self.ar[0, mask]
        self.az[t+1, mask] = self.az[0, mask]
        self.dQ[t+1, mask] = self.dQ[0, mask]
        # self.rhov[t+1, mask] = self.rhov[0, mask]



