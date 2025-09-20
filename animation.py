# animate_plus.py  – works with noisy_plus_core output
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches
# Remove the import from noisy_plus_core to avoid mixed conventions
# from noisy_plus_core import get_headways  # Use our own functions

# Import the local get_headways function that expects spatially sorted positions
from analysis import get_headways

# --------------------------------------------------------------------
def animate_simulation(sim_id,
                       folder="experiment_results_plus",
                       road_length=60,
                       save=True,
                       show_headways=False):
    """
    Render a GIF of a circular-road traffic simulation.

    Parameters
    ----------
    sim_id        : int      – simulation number used in filenames
    folder        : str      – root directory that holds the CSV files
    road_length   : float    – length L of the circular road  [m]
    save          : bool     – True → write gifs/simulation_<id>.gif
    show_headways : bool     – also draw headway time-series on the right
    """
    # ----------  load the trajectory  --------------------------------
    long_csv = f"{folder}/simulation_{sim_id}_2d.csv"
    if not os.path.exists(long_csv):
        raise FileNotFoundError(f"2D state CSV not found: {long_csv}")
    raw = pd.read_csv(long_csv)
    meta_row = raw[raw['time'] == '__meta__']
    data_rows = raw[raw['time'] != '__meta__']
    # Ensure numeric time column
    data_rows = data_rows.copy()
    data_rows['time'] = pd.to_numeric(data_rows['time'], errors='coerce')
    data_rows = data_rows.dropna(subset=['time'])
    sample_interval = 1.0
    if not meta_row.empty:
        try:
            import json as _json
            meta = _json.loads(meta_row['info'].iloc[0])
            sample_interval = float(meta.get('sample_interval', 1.0))
        except Exception:
            pass
    id_cols = [c for c in data_rows.columns if c not in ('time', 'info')]
    melted = data_rows.melt(id_vars=['time'], value_vars=id_cols, var_name='car_id', value_name='x')
    melted['car_id'] = melted['car_id'].astype(int)
    melted['time_idx'] = (melted['time'] / sample_interval).round().astype(int)
    long_df = melted[['time_idx', 'car_id', 'x']]
    times_indices = sorted(long_df['time_idx'].unique().tolist())
    num_cars = int(long_df['car_id'].nunique())
    
    if num_cars == 0:
        raise ValueError("No car data found in 2D CSV")

    # ----------  read per-run parameters to show inside the plot  ----
    csv_pars = os.path.join(folder, "experiment_general_result",
                            f"simulation_{sim_id}_x_plus.csv")
    
    if not os.path.exists(csv_pars):
        print(f"Warning: Parameter file not found: {csv_pars}")
        # Use default values if parameter file is missing
        v0, sigma, t_sim, tau, sample_interval, A_actual = 1.0, 0.1, 100.0, 1.0, 1.0, 0.0
    else:
        pars = pd.read_csv(csv_pars).iloc[0]
        v0 = pars.get("v0", 1.0)
        sigma = pars.get("sigma", 0.1)
        t_sim = pars.get("t_sim", 100.0)
        tau = pars.get("Tau0", 1.0)
        A_actual = pars.get("A_actual", 0.0)
        # Robustly get sample_interval, defaulting to None if it's not in the CSV
        sample_interval = pars.get("sample_interval")
        if sample_interval is None:
            sample_interval = 1.0
            print("Warning: Could not read 'sample_interval' from CSV. Assuming 1.0s for display.")

    # Reconstruct simulation time from the indices and the sample_interval.
    times = [i * sample_interval for i in times_indices]

    # ----------  figure & axes  --------------------------------------
    if show_headways:
        fig, (ax_road, ax_hw) = plt.subplots(1, 2, figsize=(20, 12))
        ax_hw.set_xlabel("Car index")
        ax_hw.set_ylabel("Headway Δx  [m]")
        ax_hw.grid(True)
    else:
        fig, ax_road = plt.subplots(figsize=(12, 12))

    ax_road.set_xlim(-1.6, 1.6)
    ax_road.set_ylim(-1.6, 1.6)
    ax_road.axis("off")
    r = 1.3

    # draw the ring road
    road_patch = patches.Wedge((0, 0), 1.4, 0, 360, width=0.25,
                               facecolor="grey", alpha=0.3)
    ax_road.add_patch(road_patch)
    ax_road.plot([0, 1.4], [0, 0], "r-", alpha=0.4)   # reference line

    # dots + labels
    dots = ax_road.scatter([], [], s=180,
                           facecolor="white", edgecolor="black")
    labels = [ax_road.text(0, 0, str(i),
                           ha="center", va="center",
                           fontsize=12, fontweight="bold")
              for i in range(num_cars)]
    
    # parameter textbox
    param_txt = (f"Simulation {sim_id}\n"
                 f"v₀  = {v0:.3f}\n"
                 f"σ   = {sigma:.3f}\n"
                 f"τ   = {tau:.3f}\n"
                 f"tₛᵢₘ = {t_sim:.1f}\n"
                 f"A   = {A_actual:.3f}")
    txt_box = ax_road.text(1.1, 1.5, param_txt,
                           bbox=dict(facecolor="white",
                                     alpha=0.8,
                                     edgecolor="gray"),
                           fontsize=10, ha="left", va="top")

    # --------------- helpers -----------------------------------------
    def positions_at(t_idx):
        """Return wrapped positions of all cars at integer time index t_idx."""
        raw = (long_df.loc[long_df.time_idx == t_idx]
                        .sort_values("car_id")["x"].to_numpy())
        return np.mod(raw, road_length)          # wrap here!

    # animation callback
    def update(frame):
        t_idx = times_indices[frame]
        sim_time = times[frame]
        pos = positions_at(t_idx)                # already wrapped
        
        angles = 2 * np.pi * (pos / road_length)
        x, y = np.cos(angles) * r, np.sin(angles) * r

        # move dots + labels
        dots.set_offsets(np.column_stack((x, y)))
        for i, lab in enumerate(labels):
            lab.set_position((x[i], y[i]))

        # title + headways panel
        title = f"t = {sim_time:.2f} s"
        if show_headways:
            hw = get_headways(np.sort(pos), road_length)
            title += f"   |   ⟨Δx⟩ = {hw.mean():.2f} m"
            ax_hw.clear()
            ax_hw.plot(range(num_cars), hw, "o-")
            ax_hw.set_title(f"Headways at t = {sim_time:.2f} s")
            ax_hw.set_xlabel("Car index")
            ax_hw.set_ylabel("Headway Δx  [m]")
            ax_hw.grid(True)

        ax_road.set_title(title)
        return dots, *labels, txt_box

    # ---------------  build the animation  ---------------------------
    ani = animation.FuncAnimation(fig,
                                  update,
                                  frames=len(times_indices),
                                  interval=300,
                                  blit=True)

    # optional saving
    if save:
        os.makedirs("gifs", exist_ok=True)
        out_gif = f"gifs/simulation_{sim_id}_animation.gif"
        if os.path.exists(out_gif):
            os.remove(out_gif)
            print(f"🗑️  Removed old file: {out_gif}")
        ani.save(out_gif, writer="pillow", fps=2, dpi=100)
        print(f"✅ Saved animation → {out_gif}")

    plt.close(fig)
    return ani
