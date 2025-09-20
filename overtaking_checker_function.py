import os
import re
import numpy as np
import pandas as pd


def _ring_order(pos, L):
    """Deprecated: kept for backward compatibility. Use _ring_order_with_anchor instead."""
    a = int(np.argmin(pos))
    return sorted(range(len(pos)), key=lambda i: ((pos[i] - pos[a]) % L, i))


def _ring_order_with_anchor(pos, L, anchor_index):
    """
    Cyclic order around the ring using a FIXED anchor car across time steps.

    This avoids spurious inversions when the identity of the minimum-position car changes
    due to wrap-around (which previously changed the linearization of the circular order).
    """
    anchor_pos = pos[anchor_index]
    return sorted(range(len(pos)), key=lambda i: ((pos[i] - anchor_pos) % L, i))


def _wrap_forward(d, L):
    """Forward wrapped distance in [0, L)."""
    return d % L


def detect_first_overtake(csv_path, road_length=60.0, eps=1e-9):
    """
    Detect the first overtake between *any* pair (neighbors or not), robustly.

    Returns:
        (occurred: bool, t_sample: int|None, overtaker_id: int|None, overtaken_id: int|None)
    """
    # Prefer 2D CSV matrix if present
    base_dir = os.path.dirname(csv_path)
    base_name = os.path.basename(csv_path)
    try:
        sim_id = int(re.findall(r"(\d+)", base_name)[0])
    except Exception:
        sim_id = None
    long_csv = os.path.join(base_dir, f"simulation_{sim_id}_2d.csv") if sim_id is not None else None

    if long_csv and os.path.exists(long_csv):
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
        car_ids = sorted(map(int, id_cols))
        times = (data_rows['time'] / sample_interval).round().astype(int).tolist()
        positions = data_rows[id_cols].to_numpy(dtype=float)
    else:
        raise FileNotFoundError(f"2D state CSV not found: {long_csv}")

    # positions[t, i] = position of car with id car_ids[i] at sample t
    N = len(car_ids)

    L = float(road_length)

    # Use a fixed anchor car (by ID) across all time steps to linearize the circular order
    # consistently. We pick the smallest car_id present (typically car 0 in your data).
    anchor_car_id = car_ids[0]
    anchor_index = car_ids.index(anchor_car_id)

    for k in range(1, len(times)):
        pos_prev = positions[k-1]
        pos_curr = positions[k]

        # Fixed-anchor cyclic orders at t-1 and t
        order_prev = _ring_order_with_anchor(pos_prev, L, anchor_index)
        order_curr = _ring_order_with_anchor(pos_curr, L, anchor_index)

        if order_prev == order_curr:
            # No change (or just a pure rotation) -> not an overtake we can detect
            continue

        # Map car index -> rank in each cyclic order
        rank_prev = {i: r for r, i in enumerate(order_prev)}
        rank_curr = {i: r for r, i in enumerate(order_curr)}

        # Find any pair whose relative order inverted (permutation inversion)
        # This captures neighbor and non-neighbor crossings without using distance signs.
        candidate_pairs = []
        for i in range(N):
            for j in range(i+1, N):
                rp_i, rp_j = rank_prev[i], rank_prev[j]
                rc_i, rc_j = rank_curr[i], rank_curr[j]
                if (rp_i < rp_j) != (rc_i < rc_j):
                    # Optional: filter out near-ties at both samples
                    d_prev = _wrap_forward(pos_prev[j] - pos_prev[i], L)
                    d_curr = _wrap_forward(pos_curr[j] - pos_curr[i], L)
                    if d_prev <= eps or d_curr <= eps:
                        continue
                    # Keep track along with how close they were in prev order (prefer neighbors)
                    candidate_pairs.append((abs(rp_i - rp_j), i, j))

        if candidate_pairs:
            # Prefer the inversion with smallest separation in previous order (more "atomic")
            candidate_pairs.sort(key=lambda x: x[0])
            _, i, j = candidate_pairs[0]

            # Who is ahead at t? Smaller rank means earlier around the ring.
            if rank_curr[i] < rank_curr[j]:
                overtaker, overtaken = i, j
            else:
                overtaker, overtaken = j, i

            return True, times[k], car_ids[overtaker], car_ids[overtaken]

        # If no pair survived epsilon filtering (extremely rare), continue scanning

    return False, None, None, None


def _get_sim_params(simulation_number, base_path):
    """
    Reads parameters if present at:
    {base_path}/experiment_general_result/simulation_{i}_x_plus.csv
    """
    param_path = os.path.join(
        base_path, "experiment_general_result", f"simulation_{simulation_number}_x_plus.csv"
    )
    if not os.path.exists(param_path):
        return None
    try:
        params = pd.read_csv(param_path)
        return {
            "t_sim": params.loc[0, "t_sim"],
            "v0": params.loc[0, "v0"],
            "tau": params.loc[0, "Tau0"],
            "sigma": params.loc[0, "sigma"],
        }
    except Exception:
        return None


def check_multiple_runs(base_path, num_simulations, road_length=60.0):
    """
    Runs the first-overtake detector (neighbors or not) over multiple runs and
    prints exactly the messages you asked for. Also prints a final summary.
    """
    results = {}
    with_count = 0
    without_count = 0
    missing_or_failed = 0
    taus_without_overtake = []
    taus_with_overtake = []

    for i in range(num_simulations):
        csv_path = os.path.join(base_path, f"simulation_{i}_2d.csv")
        print(f"--- Checking simulation_{i} ---")

        # Parameters block
        params = _get_sim_params(i, base_path)
        if params is None:
            print("Parameters: File not found")
        else:
            print("Parameters:")
            print(f"  Total time (t_sim): {params['t_sim']}")
            print(f"  v0: {params['v0']}")
            print(f"  tau: {params['tau']}")
            print(f"  sigma: {params['sigma']}")

        # Detection
        if not os.path.exists(csv_path):
            print(f"File {csv_path} not found!")
            results[i] = None
            missing_or_failed += 1
            continue

        try:
            occurred, t_sample, overtaker, overtaken = detect_first_overtake(
                csv_path, road_length=road_length
            )
            if occurred:
                print(f"Overtaking detected at sample {t_sample}: car {overtaker} overtakes car {overtaken}")
                print("Overtaking occurred in this simulation.")
                results[i] = True
                with_count += 1
                if params is not None and 'tau' in params:
                    try:
                        taus_with_overtake.append(float(params['tau']))
                    except Exception:
                        pass
            else:
                print("No overtaking occurred in this simulation.")
                results[i] = False
                without_count += 1
                # Track tau for no-overtake runs if parameters are available
                if params is not None and 'tau' in params:
                    try:
                        taus_without_overtake.append(float(params['tau']))
                    except Exception:
                        pass
        except Exception as e:
            print(f"Error processing {csv_path}: {e}")
            results[i] = None
            missing_or_failed += 1

    total = with_count + without_count + missing_or_failed
    print(f"\nSummary: {with_count} with overtaking, {without_count} without overtaking, {missing_or_failed} missing/failed (total {total})")

    # Report the maximum tau among runs without overtaking (raw) and the monotone threshold
    if taus_without_overtake:
        max_tau_no_overtake = max(taus_without_overtake)
    else:
        max_tau_no_overtake = None

    min_tau_with_overtake = min(taus_with_overtake) if len(taus_with_overtake) > 0 else None
    if min_tau_with_overtake is None:
        # No overtake in any run: threshold equals the max observed no-overtake tau
        max_tau_monotone = max_tau_no_overtake
    else:
        # Strict threshold: pick the largest no-overtake tau strictly below first overtake tau
        candidates = [t for t in taus_without_overtake if t < min_tau_with_overtake]
        max_tau_monotone = max(candidates) if len(candidates) > 0 else None

    print(f"Max tau without overtake (raw): {max_tau_no_overtake}")
    print(f"Max tau without overtake (threshold under first overtake): {max_tau_monotone}")
    return results


# Example:
# results = check_multiple_runs("experiment_results_plus", num_simulations=10, road_length=60.0)



