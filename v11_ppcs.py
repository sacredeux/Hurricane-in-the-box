import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
from scipy.stats import binned_statistic_2d
from matplotlib.lines import Line2D
def get_mean_angularmomentum():
    T_bs = [296, 300, 304, 308, 310]
    # T_bs = [296, 300, 304, 308]

    n_skips = 250_000
    n_steps = 300_000 - n_skips
    n_parcels = 50

    # Mean angular momentum time series for each T_b
    # M = np.zeros((n_steps, len(T_bs)))

    # Final time-averaged mean angular momentum for comparison
    # M_mean_overall = np.zeros(len(T_bs))
    M_mean = np.zeros(shape=(len(T_bs), n_parcels))
    for i, T_b in enumerate(T_bs):
        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        # Load data: shape (200_000, 100)
        M = np.loadtxt(os.path.join(data_dir, "v11_parcel_angularmomentum.csv"), skiprows = n_skips, max_rows=n_maxrows)
        # M = np.loadtxt(os.path.join(data_dir, "v11_parcel_vt.csv"), skiprows = n_skips)
        z = np.loadtxt(os.path.join(data_dir, "v11_parcel_z.csv"), skiprows = n_skips, max_rows=n_maxrows)
        r = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"), skiprows = n_skips, max_rows=n_maxrows)

        # Mask parcels below 250 m
        mask = (z > 250.0) & (r < 20e3)

        # M[~mask, i] = 0

        M_mean[i,:] = np.mean(M[mask], axis=0)




        # # Mask angular momentum (NaNs ignored in mean)
        # M_masked = np.where(mask, M, np.nan)

        # # Mean over parcels at each timestep
        # M_mean_time[:, i] = np.nanmean(M_masked, axis=1)

        # # Mean over time (single value per T_b)
        # M_mean_overall[i] = np.nanmean(M_mean_time[:, i])

    return T_bs, np.arange(n_steps), M_mean


def plot_velocities(T_b=300):
    data_dir = os.path.join(
        "/home", "sacredeux", "Documents", "Chalmers",
        "FFR120", "project", "code", "v11", f"data_{T_b}"
    )

    vt = np.loadtxt(os.path.join(data_dir, "v11_parcel_vt.csv"))
    r  = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"))
    pdiff = np.loadtxt(os.path.join(data_dir, "v11_pdiff.csv"))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax2 = ax.twinx()

    n_steps, n_parcels = r.shape

    # Plot pdiff on secondary axis (time-based)
    t = np.arange(len(pdiff))
    ax2.plot(t, pdiff, color="k", linewidth=1.5, label=r"$\Delta p$")
    ax2.set_ylabel(r"$\Delta p$")

    # Loop over parcels
    for p in range(n_parcels):

        r_p = r[:, p]
        vt_p = vt[:, p]

        # Detect teleport / reset events
        dr = np.diff(r_p)
        reset_idx = np.where(np.abs(dr) > 20e3)[0] + 1

        # Loop boundaries in *time*
        loop_edges = np.concatenate(([0], reset_idx, [n_steps]))

        vt_q = []
        t_q  = []

        for i in range(len(loop_edges) - 1):
            i0, i1 = loop_edges[i], loop_edges[i + 1]

            if i1 <= i0:
                continue

            segment = vt_p[i0:i1]
            q = np.quantile(segment, 0.9)

            # Find time index closest to quantile value
            idx = i0 + np.argmin(np.abs(segment - q))

            vt_q.append(vt_p[idx])
            t_q.append(idx)

        ax.scatter(
            t_q[1:-1],
            vt_q[1:-1],
            s=10,
            c='royalblue')
        
    ax.grid(alpha=0.2)

    ax.set_xlabel(r"Time step [$5s$]")
    ax.set_ylabel(r"$v_t$ (95th percentile per loop) [m s$^{-1}$]")
    ax.set_title(r"$T_\mathrm{boundary}=$"+f"{T_b} K")

    fig.tight_layout()
    fig.savefig(os.path.join(data_dir,"..", "pics", f"dp_vs_vt_Tb={T_b}.svg"))




def plot_pressures_together(T_bs=[300, 315]):

    colors = ['steelblue', 'chocolate']
    fig, ax = plt.subplots(figsize=(6, 5))
    # ax2 = ax.twinx()
    for k, T_b in enumerate(T_bs):

        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        pdiff = np.loadtxt(os.path.join(data_dir, "v11_pdiff.csv"), max_rows=None)

        # Plot pdiff on secondary axis (time-based)
        t = np.arange(len(pdiff))
        # ax2.plot(t, pdiff, colors="k", linewidth=1.5, label=r"$\Delta p$")

        ax.plot(t, pdiff, label="$T_b=$"+f"{T_b} K", color=colors[k])


    ax.grid(alpha=0.2)
    ax.legend()
    ax.set_xlabel(r"Time step [$5s$]")
    ax.set_ylabel(r"$\Delta p$ [m s$^{-1}$]")
    # ax.set_title(r"$T_\mathrm{boundary}=$"+f"{T_b} K")

    fig.tight_layout()
    fig.savefig(os.path.join(data_dir,"..", "pics", f"dp_vs_t_Tb=both.svg"))




def plot_velocities_together(T_bs=[300, 315]):

    colors = ['steelblue', 'chocolate']

    fig, ax = plt.subplots(1,2,figsize=(5, 4))
    # ax2 = ax.twinx()
    for k, T_b in enumerate(T_bs):

        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        vt = np.loadtxt(os.path.join(data_dir, "v11_parcel_vt.csv"), max_rows=None, usecols=(0,13))
        r  = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"), max_rows=None, usecols=(0,13))
        # vt = np.copy(r)

        pdiff = np.loadtxt(os.path.join(data_dir, "v11_pdiff.csv"), max_rows=None)

        # Plot pdiff on secondary axis (time-based)
        t = np.arange(len(pdiff))
        # ax2.plot(t, pdiff, colors="k", linewidth=1.5, label=r"$\Delta p$")

        ax[1].plot(t, pdiff, label="$T_b=$"+f"{T_b} K", color=colors[k])


        # Plot vt:::
        n_steps, n_parcels = r.shape

        # Plot pdiff on secondary axis (time-based)
        t = np.arange(len(pdiff))
        # ax2.plot(t, pdiff, colors="k", linewidth=1.5, label=r"$\Delta p$")
        # ax2.set_ylabel(r"$\Delta p$")

        # Loop over parcels
        for p in range(n_parcels):

            r_p = r[:, p]
            vt_p = vt[:, p]

            # Detect teleport / reset events
            dr = np.diff(r_p)
            reset_idx = np.where(np.abs(dr) > 20e3)[0] + 1

            # Loop boundaries in *time*
            loop_edges = np.concatenate(([0], reset_idx, [n_steps]))

            vt_q = []
            t_q  = []

            for i in range(len(loop_edges) - 1):
                i0, i1 = loop_edges[i], loop_edges[i + 1]

                if i1 <= i0:
                    continue

                segment = vt_p[i0:i1]
                q = np.quantile(segment, 0.9)

                # Find time index closest to quantile value
                idx = i0 + np.argmin(np.abs(segment - q))

                vt_q.append(vt_p[idx])
                t_q.append(idx)

            ax[0].scatter(
                t_q[1:-1],
                vt_q[1:-1],
                s=10,
                c=colors[k])
            


    legend_elements = [Line2D([0], [0], marker='o', color='w', label='$T_b=300$ K',
                          markerfacecolor=colors[0], markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='$T_b=315$ K',
                          markerfacecolor=colors[1], markersize=10)]
    ax[1].grid(alpha=0.2)
    ax[1].legend()
    ax[1].set_ylabel(r"$\Delta p$ [m s$^{-1}$]")
    ax[0].grid(alpha=0.2)
    ax[0].legend(handles=legend_elements)
    ax[0].set_ylabel(r"$v_t$ (90th percentile per loop) [m s$^{-1}$]")
    ax[0].set_xticks([0, 150_000, 300_000])
    ax[1].set_xticks([0, 150_000, 300_000])
    # ax.set_title(r"$T_\mathrm{boundary}=$"+f"{T_b} K")

    fig.supxlabel(r"Time step [$5s$]")
    fig.tight_layout()
    fig.savefig(os.path.join(data_dir,"..", "pics", f"vt_vs_t_Tb=both.svg"))
    fig.savefig(os.path.join(data_dir,"..", "pics", f"vt_vs_t_Tb=both.pdf"))




def plot_velocities_together_v2(T_bs=[300, 315]):

    colors = ['steelblue', 'chocolate']
    dp_colors = ['steelblue', 'chocolate']

    fig, ax = plt.subplots(figsize=(5, 4))
    ax2 = ax.twinx()
    for k, T_b in enumerate(T_bs):

        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        vt = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"), max_rows=None, usecols=(0,13))
        r  = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"), max_rows=None, usecols=(0,13))
        # vt = np.copy(r)

        pdiff = np.loadtxt(os.path.join(data_dir, "v11_pdiff.csv"), max_rows=None)

        # Plot pdiff on secondary axis (time-based)
        t = np.arange(len(pdiff))
        # ax2.plot(t, pdiff, colors="k", linewidth=1.5, label=r"$\Delta p$")

        ax2.plot(t, pdiff, label="$T_b=$"+f"{T_b} K", color=dp_colors[k])


        # Plot vt:::
        n_steps, n_parcels = r.shape

        # Plot pdiff on secondary axis (time-based)
        t = np.arange(len(pdiff))
        # ax2.plot(t, pdiff, colors="k", linewidth=1.5, label=r"$\Delta p$")
        # ax2.set_ylabel(r"$\Delta p$")

        # Loop over parcels
        for p in range(n_parcels):

            r_p = r[:, p]
            vt_p = vt[:, p]

            # Detect teleport / reset events
            dr = np.diff(r_p)
            reset_idx = np.where(np.abs(dr) > 20e3)[0] + 1

            # Loop boundaries in *time*
            loop_edges = np.concatenate(([0], reset_idx, [n_steps]))

            vt_q = []
            t_q  = []

            for i in range(len(loop_edges) - 1):
                i0, i1 = loop_edges[i], loop_edges[i + 1]

                if i1 <= i0:
                    continue

                segment = vt_p[i0:i1]
                q = np.quantile(segment, 0.02)

                # Find time index closest to quantile value
                idx = i0 + np.argmin(np.abs(segment - q))

                vt_q.append(vt_p[idx])
                t_q.append(idx)

            ax.scatter(
                t_q[1:-1:2],
                vt_q[1:-1:2],
                s=10,
                c=colors[k],
                edgecolors='k')
            


    legend_elements = [Line2D([0], [0], marker='o', color='w', label='$T_b=300$ K',
                          markerfacecolor=colors[0], markersize=10),
                   Line2D([0], [0], marker='o', color='w', label='$T_b=315$ K',
                          markerfacecolor=colors[1], markersize=10)]
    ax2.set_ylabel(r"$\Delta p$ [Pa]")
    ax.grid(alpha=0.2)
    ax.legend(handles=legend_elements)
    ax.set_ylabel(r"$v_t$ (90th percentile per loop) [m s$^{-1}$]")
    ax.set_xticks([0, 150_000, 300_000])
    # ax.set_title(r"$T_\mathrm{boundary}=$"+f"{T_b} K")

    fig.supxlabel(r"Time step [$5s$]")
    fig.tight_layout()
    # fig.savefig(os.path.join(data_dir,"..", "pics", f"vt_vs_t_Tb=both.svg"))
    fig.savefig(os.path.join(data_dir,"..", "pics", f"vt_vs_dp_t_Tb=both.pdf"))



def plot_mu_and_P(T_b = 300):


    colors = ['steelblue', 'chocolate']
    fig, ax = plt.subplots(figsize=(4, 3))

    data_dir = os.path.join(
        "/home", "sacredeux", "Documents", "Chalmers",
        "FFR120", "project", "code", "v11", f"data_{T_b}"
    )

    mu = np.loadtxt(os.path.join(data_dir, "v11_environment_mu.csv"))
    P = np.loadtxt(os.path.join(data_dir, "v11_environment_P.csv"))
    R = np.loadtxt(os.path.join(data_dir, "v11_environment_R.csv"))
    Z = np.loadtxt(os.path.join(data_dir, "v11_environment_Z.csv"))

    # imp = ax[0].imshow(P.T, origin='lower', vmax=101325, vmin=6000)
    # imp = ax[0].imshow(P.T, origin='lower', vmax=101325, vmin=6000)
    # plt.colorbar(imp)

    im = ax.contourf(R/1e3,Z/1e3, P/1e5, levels=16, vmax=1, cmap='plasma')
    ax.set_xlabel(r'$r$ [km]')
    ax.set_ylabel(r'$z$ [km]')
    plt.colorbar(im, label=r'$p$ [bar]',orientation='horizontal', location='top', ticks=[0.1, 0.5, 0.9])

    fig2, ax2 = plt.subplots(figsize=(4, 3))
    im2 = ax2.contourf(R/1e3,Z/1e3, mu, levels=8, cmap='Blues', vmax=0.02)
    ax2.set_xlabel(r'$r$ [km]')
    ax2.set_ylabel(r'$z$ [km]')
    ax2.set_ylim([0, 8])
    plt.colorbar(im2, label=r'$\mu$ [kg/kg]',orientation='horizontal', location='top', ticks=[0.0, 0.01, 0.02])
    # ax[1].contourf(R,Z, mu, levels=32)

    fig.tight_layout()
    fig2.tight_layout()

    fig.savefig(os.path.join(data_dir,"..", "pics", f"P.pdf"))
    fig2.savefig(os.path.join(data_dir,"..", "pics", f"mu.pdf"))

def plot_parcel_heatmap():
    n_skips = [0, 200_000]
    fig, ax = plt.subplots(1,len(n_skips),figsize=(5, 5))


    for i in range(len(n_skips)):
        T_b = 300
        n_skip = n_skips[i]
        n_maxrows = 100_000


        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        # M = np.loadtxt(os.path.join(data_dir, "v11_parcel_vt.csv"), skiprows = n_skip)
        z = np.loadtxt(os.path.join(data_dir, "v11_parcel_z.csv"), skiprows = n_skip, max_rows=n_maxrows)
        r = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"), skiprows = n_skip, max_rows=n_maxrows)

        # r, z have shape (nt, nparcels) → flatten
        r = r.ravel()
        z = z.ravel()

        # Define domain limits (meters)
        r_min = 14500
        # r_min = 0
        r_max = 16_000.0
        # r_max = 50_000.0
        z_max = 8_000.0

        # Number of bins
        nr = 101
        nz = 101

        counts, r_edges, z_edges = np.histogram2d(
            r, z,
            bins=[nr, nz],
            range=[[r_min, r_max], [0, z_max]]
        )

        # Plot heatmap
        im = ax[i].imshow(
            counts.T,
            origin="lower",
            extent=[r_min/1000, r_max/1000, 0, z_max/1000],
            aspect="auto",
            vmax=350,
            cmap='cividis'
        )

        ax[i].set_xlabel("r [km]")
        ax[i].set_ylabel("z [km]")
        fig.colorbar(im, ax=ax[i], label="Parcel count")

    plt.tight_layout()



def plot_histograms():
    T_bs = [298, 300, 304, 308, 310]

    n_skips = 250_000
    n_parcels = 50
    z_BL = 250.0  # boundary layer height [m]

    fig, ax = plt.subplots(figsize=(5, 5))
    r_max = 40_000.0  # m

    for T_b in T_bs:
        data_dir = os.path.join(
            "/home", "sacredeux", "Documents", "Chalmers",
            "FFR120", "project", "code", "v11", f"data_{T_b}"
        )

        # Load data: shape (time, parcel)
        ar = np.loadtxt(os.path.join(data_dir, "v11_parcel_ar.csv"), skiprows=n_skips)
        z  = np.loadtxt(os.path.join(data_dir, "v11_parcel_z.csv"),  skiprows=n_skips)
        r  = np.loadtxt(os.path.join(data_dir, "v11_parcel_r.csv"),  skiprows=n_skips)

        r_switch = []

        for p in range(n_parcels):
            ar_p = ar[:, p]
            z_p  = z[:, p]
            r_p  = r[:, p]

            # Boundary layer mask
            bl_mask = (z_p < z_BL) & (r_p < r_max)

            # Sign change condition
            sign_change = ar_p[:-1] * ar_p[1:] < 0

            # Combine conditions
            valid = sign_change & bl_mask[:-1]

            # Store radius at sign change
            r_switch.extend(r_p[:-1][valid])

        n_bins = 40

        ...

        ax.hist(
            r_switch,
            bins=np.linspace(0, r_max, n_bins + 1),
            density=True,
            alpha=0.5,
            label=f"T_b = {T_b} K"
        )
        r_med = np.median(r_switch)
        ax.axvline(r_med, linestyle="--", alpha=0.7)

    ax.set_xlabel("Radius at $a_r = 0$ crossing [m]")
    ax.set_ylabel("Probability density")
    ax.set_title("Radial acceleration sign change within BL")
    ax.legend()

    plt.tight_layout()


def plot_stuff():
    T_bs,time,  M_mean = get_mean_angularmomentum()

    fig, ax = plt.subplots(figsize=(5,5))
    ax.scatter(T_bs, np.mean(M_mean, axis=1))

    # fig2, ax2 = plt.subplots(figsize=(5,5))
    # ax2.plot(time,  M, label=T_bs)
    # ax2.legend()

if __name__ == "__main__":
    # plot_stuff()
    # plot_velocities(315)
    # plot_velocities_together()
    plot_velocities_together_v2()
    # plot_mu_and_P()

    # plot_pressures_together()
    # plot_parcel_heatmap()
    # plot_histograms()
    plt.show()