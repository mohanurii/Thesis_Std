import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import imageio_ffmpeg
import matplotlib as mpl
import os
import re

mpl.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()


def get_headways(positions, road_length):
    """
    Compute headways between physically adjacent cars on a periodic ring.
    
    IMPORTANT: This function assumes the `positions` array is already
    sorted by physical location.
    
    NOTE: This is different from noisy_plus_core.get_headways which expects
    positions in original car ID order. Use this function when you have
    spatially sorted positions.
    """
    future_cars = np.concatenate((positions[1:], positions[:1]))
    return np.mod(future_cars - positions, road_length)



def plot_std_headways(sim_id, folder="experiment_results_plus", road_length=60, save_path=None, show_plot=True):
    """
    Plot the standard deviation of headways over time.
    Compatible with the latest noisy_plus_core.py output format.
    
    Args:
        sim_id (int): Simulation ID to analyze.
        folder (str): Output folder name.
        road_length (float): Length of the circular road.
        save_path (str|None): If provided, save the chart to this path.
        show_plot (bool): Whether to display the plot (default True).
    
    Returns:
        tuple[list[float], list[float]]: (times_in_s, stds)
    """
    long_csv = os.path.join(folder, f"simulation_{sim_id}_2d.csv")
    csv_pars = os.path.join(folder, "experiment_general_result", f"simulation_{sim_id}_x_plus.csv")
    
    if not os.path.exists(long_csv):
        raise FileNotFoundError(f"2D state CSV not found: {long_csv}")
    raw = pd.read_csv(long_csv)
    meta_row = raw[raw['time'] == '__meta__']
    data_rows = raw[raw['time'] != '__meta__']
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
    
    # Read sample_interval to reconstruct the time axis
    if not os.path.exists(csv_pars):
        print(f"Warning: Parameter file not found: {csv_pars}. Assuming sample_interval=1.0s.")
        if 'sample_interval' not in locals():
            sample_interval = 1.0
    else:
        pars = pd.read_csv(csv_pars).iloc[0]
        sample_interval = pars.get("sample_interval", 1.0)
        
    num_cars = int(long_df["car_id"].nunique())
    time_indices = sorted(long_df["time_idx"].unique().tolist())
    times_in_s = [i * sample_interval for i in time_indices]

    stds = []
    for t_idx in time_indices:
        positions = long_df.loc[long_df.time_idx == t_idx].sort_values("car_id")["x"].to_numpy()
        stds.append(np.std(get_headways(np.sort(positions), road_length)))

    plt.figure(figsize=(8, 5))
    plt.plot(times_in_s, stds)
    plt.xlabel("Time (s)")
    plt.ylabel("σ (std of headways)")
    plt.title("Standard Deviation of Headways Over Time")
    plt.grid(True)
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    if show_plot:
        plt.show()
    
    return times_in_s, stds











