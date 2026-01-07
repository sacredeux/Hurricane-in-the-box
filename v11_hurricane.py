import os
import numpy as np
import matplotlib.pyplot as plt
from v11_environment import Environment
from v11_parcels import Parcels
from numba import njit






@njit
def update_parcel_positions(dPdr_local, rho_local, f, g, dt, 
                     m, 
                     r, 
                     z, 
                     M, 
                     vr, 
                     vz, 
                     rho, 
                     V, 
                     mask):



    # Radial forces:
    A = V**(2/3)
    c_drag = 0.001*rho_local*A
    Fr = c_drag*vr*np.abs(vr)

    # Virtual properties dependent on water vapor mass ratio, mu
    ar =  -Fr / m
    # Semi-implicit scheme for the radial force:
    ar1 = -dPdr_local/rho + M**2 / r**3 - 0.25*f**2 * r

    vr_new = vr + (ar + ar1)*dt
    r_new = r + vr_new*dt

    # vertical
    az = g*(rho_local/rho - 1)
    vz_new = vz + az*dt
    z_new = z + vz_new*dt

    # Simple reflecting boundaries, radially:
    parcels_across_r0 = r_new < 0.0
    r_new[parcels_across_r0] *= -1.0
    vr_new[parcels_across_r0] *= -1.0

    # Simple reflecting boundaries, vertically:
    parcels_across_z0 = z_new < 0.0
    z_new[parcels_across_z0] = 0
    vz_new[parcels_across_z0] = 0

    # Tangential velocity / angular momentum
    vt = M/(1e-6 + r) - 0.5*f*r
    cD = 4e-6
    M_new = np.copy(M)
    M_new[mask] -= cD*vt[mask]**2*r_new[mask]*dt
    return r_new, z_new, vr_new, vz_new, M_new, (ar+ar1), az



@njit
def update_thermodynamics():
    return


@njit
def count_mdot():
    return


@njit
def update_from_parcels(p_r, p_z, p_T, p_mu, e_r, e_z, e_T, e_mu, e_T_init, alpha=0.9):
    """
    Using a low-pass filter, the environmental fields are slowly updated to match the parcel properties. 

    p_r: Parcel radial coordinates  
    p_z: Parcel vertical coordinates  
    p_T: Parcel vertical coordinates  
    p_mu: Parcel vertical coordinates  
    e_r: Environment radial coordinates  
    e_z: Environment vertical coordinates  
    e_T: Environment temperature
    e_mu: Environment moisture
    alpha: Low-pass filter cut-off frequency
    """

    n_parcels = p_r.shape[0]

    for n in range(n_parcels):
        # env_radial_mask = e_r < p_r[n]
        # env_vertical_mask = e_z < p_z[n]

        # current_environment_r_idx = np.argmax(~env_radial_mask)
        # current_environment_z_idx = np.argmax(~env_vertical_mask)
        r_idx = np.argsort(np.abs(e_r - p_r[n]))[0]
        z_idx = np.argsort(np.abs(e_z - p_z[n]))[0]

        e_mu[r_idx, z_idx] = alpha*e_mu[r_idx, z_idx] + (1-alpha)*p_mu[n]
        e_T[r_idx, z_idx] = alpha*e_T[r_idx, z_idx] + (1-alpha)*p_T[n]
        # if (current_environment_r_idx != 0) and (current_environment_z_idx != 0):

            # current_environment_T =  e_T[current_environment_r_idx - 1, current_environment_z_idx - 1]
            # T_new = alpha*current_environment_T + (1-alpha)*p_T[n]

            # current_environment_mu =  e_mu[current_environment_r_idx - 1, current_environment_z_idx - 1]
            # mu_new = alpha*current_environment_mu + (1-alpha)*p_mu[n]


            # for ir in range(current_environment_r_idx+1):
            #     for iz in range(current_environment_z_idx):
                            
                    # if T_new > current_environment_T:
                    #     print(f"T higher at {(ir, iz)}")
                    # e_T[ir, iz] = np.maximum(T_new, e_T[ir, iz])
                    # e_mu[ir, iz] = np.maximum(mu_new, e_mu[ir, iz] )

    # Relax ambient field to dry conditions: 
    nr, nz = e_T.shape
    for ir in range(nr):
        for iz in range(nz):
            e_mu[ir, iz] = 0.9999*e_mu[ir, iz]
            e_T[ir, iz] =  0.9999*e_T_init[ir, iz]




    return 

@njit
def update_environment_pressure(e_r, e_z, e_Tv, pdiff):
        """
        Updates the environmental pressure using the virtual temperature

        e_r: Environment radial coordinates  
        e_z: Environment vertical coordinates  
        e_Tv: Environment virtual temperature
        
        """
        g = 9.80
        R_d = 287.05
        
        nr, nz = e_Tv.shape

        dz = np.diff(e_z)  # (nz-1,)

        # -------------------------------------------------
        # 1) Compute top pressure from reference column
        # -------------------------------------------------
        # exponent = -np.sum(g * dz / (R_d * Tv_ref))
        P_top_outer = 7028
        # pdiff = 500 + 25_000*c_lp
        P_top_inner = P_top_outer - pdiff # The corresponds to a pressure difference of roughly 5 kPa at the sea surface. 


        # -------------------------------------------------
        # 2) Downward hydrostatic integration
        # -------------------------------------------------
        T_mid = 0.5 * (e_Tv[:, :-1] + e_Tv[:, 1:])  # (nr, nz-1)
        factors = np.exp(g * dz / (R_d * T_mid))          # (nr, nz-1)

        P = np.zeros_like(e_Tv)
        P[:, -1] = P_top_inner + (P_top_outer - P_top_inner)*e_r/e_r[-1]

        # stack downward
        for k in range(nz - 1, 0, -1):
            P[:, k-1] = P[:, k] * factors[:, k-1]

        # Pressure gradient:
        dPdr = np.zeros_like(P)

        for ir in range(1,nr-1):
            dPdr[ir, :] =   (P[ir+1, :] - P[ir-1, :]) / (e_r[ir+1] - e_r[ir-1])

        dPdr[0, :] = (P[1, :] - P[0, :]) / (e_r[1] - e_r[0])
        dPdr[-1, :] = (P[-1, :] - P[-2, :]) / (e_r[-1] - e_r[-2])

        return P, dPdr
    






def get_physical_parameters():
    # Physical constants
    R_d = 287.05 # Wikipedia, specific for dry air
    epsilon = 0.622     # 
    # mu = 0.02           # Mass mixing ratio of water vapor. 
    g = 9.8
    gamma = 1.4
    boundary_layer_height = 250.0
    tropopause_height = 16e3
    L = 2260e3    # J/kg            # Latent heat of vaporization
    cp_d = 1005.0        # J / (kg dry-air K)
    cp_v = 1850.0        # J / (kg water vapor K)  (approx)
    f = 0.615e-4          # Coriolis force in e.g. Southern Florida

    dt = 5
    return R_d, epsilon, g, gamma, dt, boundary_layer_height, tropopause_height, L, cp_d, cp_v, f

@njit
def get_total_heat(dQ_parcels):
    return np.sum(dQ_parcels)


def parcels_in_box(n_iterations:int=1000, n_parcels:int=100, T_out=140, T_b = 300):


    print(f"Running {n_iterations} iterations with {n_parcels} parcels.\nTropopause temperature is {T_out} K\nBoundary layer temperature is {T_b} K.")
    R_d, epsilon, g, gamma, dt, boundary_layer_height, tropopause_height, L, cp_d, cp_v, f = get_physical_parameters()
    # Simulation paramaeters
    # n_iterations = 6000
    time = np.arange(n_iterations) * dt

    nz = int(tropopause_height/boundary_layer_height) + 2

    # Ambient fields::::::::
    environment = Environment(nr = 51, 
                              nz = nz,
                              radius = 50e3,
                              height = tropopause_height + boundary_layer_height,
                              z0_boundarylayer= boundary_layer_height,
                              z1_tropopause = tropopause_height,
                              T_b=T_b,
                              T_out=T_out)
    environment.initialize_fields()
    environment.update_interpolator()

    pdiff  = np.zeros(n_iterations)
    dQ_tot = np.zeros(n_iterations)
    dQ_tot_sum = np.zeros(n_iterations)
    dQ_lowpass = np.zeros(n_iterations)

    pdiff[0] = 190*(T_b - T_out)/(300 - T_out)
    environment.P, environment.dPdr = update_environment_pressure(environment.r, environment.z, environment.Tv, pdiff[0])
    # Parcel data:::::::::
    parcels = Parcels(n_iterations=n_iterations,
                      n_parcels=n_parcels)
    
    # Initialize parcels randomly within the boundary layer: 
    parcels.z[0, :] = np.random.rand(parcels.n)*environment.boundary_layer_height/2 
    parcels.r[0, :] = environment.radius
    
    parcels.angularmomentum[0, :] = 0.5 * f * (200e3)**2 
    parcels.vt[0, :] = 0

    current_positions = np.column_stack((parcels.r[0, :], parcels.z[0, :]))

    P_local = environment.P_interp(current_positions)
    parcels.P[0, :] = P_local
    parcels.T[0, :] = environment.T_b
    parcels.mu[0, :] = 0
    parcels.Tv[0, :] = parcels.T[0, :]*(1 + 0.61*parcels.mu[0, :])
    parcels.rho[0, :] = parcels.P[0, :] / (R_d * parcels.Tv[0, :])
    parcels.V[0, :] = parcels.mass[0, :] / (parcels.rho[0, :])

    parcels_in_boundarylayer = parcels.z[0, :] < boundary_layer_height


    # Convention: t is where we are, and t+1 is where we are going.
    for t in range(n_iterations-1):
        print(f"Progress = {time[t]/time[-1]*100:.2f} %...{' ':<}", end="\r")

        # Ambient conditions
        Tv_local = environment.Tv_interp(current_positions)
        dPdr_local = environment.dPdr_interp(current_positions)
        rho_local = P_local / (R_d * Tv_local)


        parcels.r[t+1, :], parcels.z[t+1, :], parcels.vr[t+1, :], parcels.vz[t+1, :], parcels.angularmomentum[t+1, :], parcels.ar[t, :], parcels.az[t, :] = update_parcel_positions(dPdr_local, rho_local, f, g, dt, 
                                                                                   m = parcels.mass[t, :], 
                                                                                   r = parcels.r[t, :], 
                                                                                   z = parcels.z[t, :], 
                                                                                   M = parcels.angularmomentum[t, :], 
                                                                                   vr = parcels.vr[t, :], 
                                                                                   vz = parcels.vz[t, :], 
                                                                                   rho = parcels.rho[t, :], 
                                                                                   V = parcels.V[t, :], 
                                                                                   mask = parcels_in_boundarylayer)  




        # Bookkeeping:
        parcels.vt[t+1, :] = parcels.angularmomentum[t+1, :] / parcels.r[t+1, :] - f * parcels.r[t+1, :] / 2
        old_parcels_in_bl = parcels_in_boundarylayer

        # c[t+1] = np.sum(parcels.z[t+1,:] > environment.tropopause_height)
        # c_lowpass[t+1] = 0.99995*c_lowpass[t] + (1-0.99995)*c[t+1]



        # Reset those parcels that have reached the tropopause or that are outside of the radius of influence (e.g. 200 km)
        parcels.reset_parcels(environment.height, environment.radius, t)

        # New thermodynamics state:
        # interpolate environment at previous parcel position
        new_positions = np.column_stack((parcels.r[t+1, :], parcels.z[t+1, :]))

        P_local = environment.P_interp(new_positions)

        # This is one main assumption of the parcel idea, pressure is always in equilibrium with the ambient pressure
        parcels.P[t+1, :] = P_local
        
        # choose parcel temperature path
        # Isothermal expansion:
        parcels_in_boundarylayer = parcels.z[t+1, :] < boundary_layer_height
        # parcels.T[t+1, parcels_in_boundarylayer] = T_local[parcels_in_boundarylayer]
        parcels.T[t+1, parcels_in_boundarylayer] = environment.T_b

        # Isothermal compression:
        parcels_in_tropopause = parcels.z[t+1, :] > tropopause_height
        parcels.T[t+1, parcels_in_tropopause] = environment.T_out

        # Adiabatic expansion or compression: 
        parcels_adiabatic = (~parcels_in_boundarylayer)  & (~parcels_in_tropopause)
        parcels.T[t+1, parcels_adiabatic] = parcels.T[t, parcels_adiabatic] * (parcels.P[t+1, parcels_adiabatic] / parcels.P[t, parcels_adiabatic]) ** ((gamma - 1.0) / gamma)


        # Because parcels are reset when reaching the tropopause, dr can be quite large without consideration:
        cK = 6.0e-7
        parcels_travels_in_bl = (parcels_in_boundarylayer)  & (old_parcels_in_bl)
        dr = np.abs(parcels.r[t+1, parcels_travels_in_bl] - parcels.r[t, parcels_travels_in_bl])

        parcels.mu[t+1, parcels_travels_in_bl] = parcels.mu[t, parcels_travels_in_bl] + cK*dr
        parcels.mu[t+1, ~parcels_travels_in_bl] = parcels.mu[t, ~parcels_travels_in_bl]
        parcels.heat_saturated(epsilon, t, cp_v, cp_d, L, g)
        


        dQ_tot[t+1] = get_total_heat(parcels.dQ[t+1, :])
        dQ_lowpass[t+1] = 0.99995*dQ_lowpass[t] + (1 - 0.99995)*dQ_tot[t+1]
        # dQ_tot_sum[t+1] = dQ_tot_sum[t] + dQ_tot[t+1]

        # update density and volume:
        parcels.Tv[t+1, :] = parcels.T[t+1, :]*(1 + 0.61*parcels.mu[t+1, :])
        parcels.rho[t+1, :] = parcels.P[t+1, :] / (R_d * parcels.Tv[t+1, :])
        parcels.V[t+1, :] = parcels.mass[t+1, :] / parcels.rho[t+1, :]
        
        
        # To save computation, only update environment every x iteration
        # if not (t%5):
        update_from_parcels(
            p_r = parcels.r[t+1, :], 
            p_z = parcels.z[t+1, :], 
            p_T = parcels.T[t+1, :], 
            p_mu = parcels.mu[t+1, :], 
            e_r = environment.r, 
            e_z = environment.z, 
            e_T = environment.T, 
            e_mu = environment.mu, 
            e_T_init=environment.T_initial,
            alpha=0.9)
        environment.Tv = environment.T*(1 + 0.61*environment.mu)

        # pdiff[t+1] = 200*(T_b - T_out)/(300-T_out) + dQ_lowpass[t+1]/n_parcels*2.5
        pdiff[t+1] = pdiff[0] + dQ_lowpass[t+1]/n_parcels*3
        
        environment.P, environment.dPdr = update_environment_pressure(environment.r, environment.z, environment.Tv, pdiff[t+1])

        environment.update_interpolator()
            # environment.update_from_parcels(parcels, t, alpha=0.9)
        current_positions = new_positions


    return parcels, environment, dQ_tot, pdiff
            
###################################################
###################################################
###################################################
###################################################
###################################################
###################################################
# RUN #############################################
###################################################
###################################################
###################################################
###################################################
###################################################
###################################################
###################################################
###################################################
###################################################


def run():
    T_b = 310
    T_out = 140

    # for T_b in [296, 300, 304, 308, 310]:
    # for T_b in [300, 304, 308, 310]:
    for T_b in [301]:
        p, e, dQ_tot, pdiff = parcels_in_box(n_iterations=100_000, n_parcels=50, T_b=T_b, T_out=T_out)

        export_fields(p,e,dQ_tot,T_b, pdiff)

        # Not enough RAM to hold it in memory
        del p,e,dQ_tot,T_b, pdiff

def export_fields(p,e,dQ_tot, T_b, pdiff):

    data_dir = os.path.join("/home","sacredeux","Documents","Chalmers","FFR120","project","code","v11", f"data_{T_b}")
    if not os.path.isdir(data_dir):
        os.makedirs(data_dir)


    d = {
    "v11_dQ_tot.csv": dQ_tot,
    "v11_pdiff.csv": pdiff,
    "v11_parcel_r.csv": p.r,
    "v11_parcel_z.csv": p.z,
    "v11_parcel_vr.csv": p.vr,
    "v11_parcel_vz.csv": p.vz,
    "v11_parcel_vt.csv": p.vt,
    "v11_parcel_angularmomentum.csv": p.angularmomentum,
    "v11_parcel_mass.csv": p.mass,
    "v11_parcel_P.csv": p.P,
    "v11_parcel_T.csv": p.T,
    "v11_parcel_rho.csv": p.rho,
    "v11_parcel_V.csv": p.V,
    "v11_parcel_e.csv": p.e,
    "v11_parcel_es.csv": p.es,
    "v11_parcel_mu.csv": p.mu,
    "v11_parcel_mus.csv": p.mus,
    "v11_parcel_q.csv": p.q,
    "v11_parcel_Tv.csv": p.Tv,
    "v11_parcel_ar.csv": p.ar,
    "v11_parcel_az.csv": p.az,
    "v11_parcel_dQ.csv": p.dQ,
    "v11_environment_T.csv": e.T,
    "v11_environment_Tv.csv": e.Tv,
    "v11_environment_P.csv": e.P,
    "v11_environment_rho.csv": e.rho,
    "v11_environment_mu.csv": e.mu,
    "v11_environment_dPdr.csv": e.dPdr,
    "v11_environment_R.csv": e.R,
    "v11_environment_Z.csv": e.Z,
    "v11_environment_Z.csv": e.Z}

    for i, (fname, field) in enumerate(d.items()):
        print(f"Writing to file: {100*i/len(d):.2f} % {' ':<5}'{fname}'...{' ':<20}", end="\r")
        np.savetxt(os.path.join(data_dir, fname), field)
    

    return


if __name__ == "__main__":
    run()
    plt.show()