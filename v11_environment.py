import matplotlib.pyplot as plt

from scipy.interpolate import RegularGridInterpolator
from scipy.stats import binned_statistic_2d

import numpy as np


class Environment:
    def __init__(self, nr, nz, radius, height, z0_boundarylayer, z1_tropopause, T_out=140, T_b = 300):
        self.radius = radius
        self.height = height
        self.boundary_layer_height = z0_boundarylayer
        self.tropopause_height = z1_tropopause
        # cell edges
        self.r_edge = np.linspace(0, radius, nr + 1)
        self.z_edge = np.linspace(0, height, nz + 1)

        # cell centers
        self.r = 0.5 * (self.r_edge[:-1] + self.r_edge[1:])
        self.z = 0.5 * (self.z_edge[:-1] + self.z_edge[1:])

        self.dr = self.r_edge[1] - self.r_edge[0]
        self.dz = self.z_edge[1] - self.z_edge[0]
        self.R, self.Z = np.meshgrid(self.r, self.z, indexing='ij')  # shapes (nr, nz)

        self.T = np.zeros_like(self.R)
        self.T_initial = np.zeros_like(self.R)
        self.Tv = np.zeros_like(self.R)
        self.P = np.zeros_like(self.R)
        self.mu = np.zeros_like(self.R)
        self.rho = np.zeros_like(self.R)
        self.dPdr = np.zeros_like(self.R)

        # constants / base temps
        self.T_out = T_out          # K (troposphere above warm core)
        self.T_b   = T_b            # K (boundary layer temperature)


    def initialize_fields(self):

        g = 9.80
        R_d = 287.05
        lapse_rate = (self.T_b - self.T_out) / (self.boundary_layer_height - self.tropopause_height)
        intercept = self.T_b - lapse_rate*self.boundary_layer_height

        z_BL = self.z <= self.boundary_layer_height
        z_tropopause = self.z >= self.tropopause_height
        z_bulk = (self.z > self.boundary_layer_height) & (self.z < self.tropopause_height)

        self.T[:, z_BL] = self.T_b
        self.T[:, z_tropopause] = self.T_out
        self.T[:, z_bulk] = intercept + lapse_rate*self.z[z_bulk]
        self.T_initial = np.copy(self.T)
        radial_profile = 0.025 * (1 - self.r / self.r[-1])  # (nr,)

        # self.mu[:, 0:2] = radial_profile[:, None]
        self.Tv = self.T*(1 + 0.61*self.mu)
        # self.mu[:, z_BL] = 1e-2

        self.update_pressure()


    def update_interpolator(self):
        # self.T_interp  = RegularGridInterpolator((self.r, self.z), self.T, bounds_error=False, fill_value=None)
        self.Tv_interp  = RegularGridInterpolator((self.r, self.z), self.Tv, bounds_error=False, fill_value=None)
        self.P_interp  = RegularGridInterpolator((self.r, self.z), self.P, bounds_error=False, fill_value=None)
        self.dPdr_interp = RegularGridInterpolator((self.r, self.z), self.dPdr, bounds_error=False, fill_value=None)


    # def update_pressure(self):
    #     g = 9.80
    #     R_d = 287.05
    #     P0 = 101325.0

    #     nz = self.z.size
    #     dz = np.diff(self.z)  # (nz-1,)

    #     # -------------------------------------------------
    #     # 1) Compute top pressure from reference column
    #     # -------------------------------------------------
    #     # exponent = -np.sum(g * dz / (R_d * Tv_ref))
    #     P_top = 7025

    #     # -------------------------------------------------
    #     # 2) Downward hydrostatic integration
    #     # -------------------------------------------------
    #     T_mid = 0.5 * (self.Tv[:, :-1] + self.Tv[:, 1:])  # (nr, nz-1)
    #     factors = np.exp(g * dz / (R_d * T_mid))          # (nr, nz-1)

    #     P = np.zeros_like(self.Tv)
    #     P[:, -1] = P_top

    #     # stack downward
    #     for k in range(nz - 1, 0, -1):
    #         P[:, k-1] = P[:, k] * factors[:, k-1]

    #     self.P = P
    #     self.dPdr = np.gradient(self.P, self.r, axis=0)

    def update_pressure(self):
        deltaP0 = 5_000.0          # Pa central pressure deficit (e.g. 50 hPa)
        # r_core = 10e3             # m, radial e-folding of core
                # -------------------------
        # 3) impose a surface pressure perturbation (stacked upward hydrostatically)
        #    choose an inward pressure deficit profile (e.g. Gaussian/Holland-like)
        # -------------------------
        # surface reference
        P0 = 101325.0
        # radial pressure deficit (positive inward); so surface pressure is P0 - deltaP(r)
        deltaP_r = deltaP0 * (1- self.r / self.r[-1])       # shape (nr,)
        P_surf = P0 - deltaP_r                              # shape (nr,)

        g = 9.80
        R_d = 287.05
        dz = np.diff(self.z)  # length nz-1
        T_mid = 0.5 * (self.Tv[:, :-1] + self.Tv[:, 1:])                 # shape (nr, nz-1)
        exponents = - (g * dz) / (R_d * T_mid)               # shape (nz-1,) broadcasts over nr
        P_exp = np.exp(exponents)                            # shape (nr, nz-1) after broadcasting
        # cumulative product along vertical (axis=1) for each radius
        P_cumulative = np.cumprod(P_exp, axis=1)            # shape (nr, nz-1)
        P = np.zeros_like(self.Tv)
        P[:, 0] = P_surf
        P[:, 1:] = (P_surf[:, None] * P_cumulative)
        self.P = P
        self.dPdr = np.gradient(self.P, self.r, axis=0)

    def update_from_parcels(self, parcels, t, alpha=0.9):

        T_mean, _, _, _ = binned_statistic_2d(
            parcels.r[t], parcels.z[t], parcels.T[t],
            statistic="mean",
            bins=[len(self.r), len(self.z)],
            range=[[self.r_edge[0], self.r_edge[-1]],
                [self.z_edge[0], self.z_edge[-1]]]
        )

        mu_mean, _, _, _ = binned_statistic_2d(
            parcels.r[t], parcels.z[t], parcels.mu[t],
            statistic="mean",
            bins=[len(self.r), len(self.z)],
            range=[[self.r_edge[0], self.r_edge[-1]],
                [self.z_edge[0], self.z_edge[-1]]]
        )

        valid = np.isfinite(T_mean)

        # neighbor-averaged relaxation
        # T_nb = 0.25 * (
        #     np.roll(T_mean, 1, axis=0) + np.roll(T_mean, -1, axis=0) +
        #     np.roll(T_mean, 1, axis=1) + np.roll(T_mean, -1, axis=1)
        # )

        # mu_nb = 0.25 * (
        #     np.roll(mu_mean, 1, axis=0) + np.roll(mu_mean, -1, axis=0) +
        #     np.roll(mu_mean, 1, axis=1) + np.roll(mu_mean, -1, axis=1)
        # )

        self.T[valid]  = alpha*self.T[valid]  + (1-alpha)*T_mean[valid]
        self.mu[valid]  = alpha*self.mu[valid]  + (1-alpha)*mu_mean[valid]*0.99



        self.Tv = self.T*(1 + 0.61*self.mu)

        self.update_pressure()
        self.update_interpolator()
        # self.muu[valid] = alpha*self.mu[valid] + (1-alpha)*mu_nb[valid]
        # print("wtf")


if __name__ == "__main__":
    # Physical constants
    R_d = 287.05 # Wikipedia, specific for dry air
    epsilon = 0.622     # 
    # mu = 0.02           # Mass mixing ratio of water vapor. 
    g = 9.8
    gamma = 1.4
    dt = 1
    boundary_layer_height = 250.0
    tropopause_height = 16e3
    L = 2260e3    # J/kg            # Latent heat of vaporization
    cp_d = 1005.0        # J / (kg dry-air K)
    cp_v = 1850.0        # J / (kg water vapor K)  (approx)
    f = 0.615e-4          # Coriolis force in e.g. Southern Florida

    n_iterations = 1000
    time = np.arange(n_iterations) * dt

    nz = int(tropopause_height/boundary_layer_height) + 2

    # Ambient fields::::::::
    environment = Environment(nr = 201, 
                              nz = nz,
                              radius = 200e3,
                              height = tropopause_height + boundary_layer_height,
                              z0_boundarylayer= boundary_layer_height,
                              z1_tropopause = tropopause_height)

    environment.initialize_fields()
    fig, ax = plt.subplots(1, 4, figsize=(15,10))
    ax[0].imshow(environment.T.T, origin='lower')
    ax[1].imshow(environment.P.T, origin='lower')
    ax[2].imshow(environment.dPdr.T, origin='lower')
    ax[3].imshow(environment.mu.T, origin='lower')
    plt.show()

