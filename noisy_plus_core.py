# noisy_plus_core.py
#
# This module implements a simulation of the Optimal Velocity Model (OVM) for traffic
# flow on a periodic ring road, based on the work of Bando et al. (1995).
# The simulation is enhanced with additive white Gaussian noise to model the
# stochastic nature of driver behavior.
#
# The core of the simulation solves the following system of stochastic differential
# equations (SDEs) for N cars:
#
#   d(x_i) = v_i * dt
#   d(v_i) = a_i * dt
#
# where a_i is the acceleration of car i, determined by the OVM, and includes
# realistic constraints and stochastic noise.
#
# The system is solved numerically using the Euler-Maruyama method.

import numpy as np
from numpy import sqrt
import os
import pandas as pd
import time
from collections.abc import Sequence

def optimal_velocity(h, headway, v0):
    """
    Calculate the optimal velocity for a vehicle based on its headway.
    This function implements the Optimal Velocity function from the Bando et al. model.
    
    Args:
        h (float): The safety distance parameter. Drivers aim to maintain at least
                   this distance from the car ahead.
        headway (float or numpy.ndarray): The distance(s) to the vehicle ahead.
        v0 (float): The desired velocity parameter, which influences the maximum
                    speed in free-flow traffic.
    
    Returns:
        float or numpy.ndarray: The optimal velocity value(s) based on the headway.
    """
    # The formula V(d) = v0 * (tanh(d - h) + tanh(h)) from the Bando et al. paper.
    return v0 * (np.tanh(headway - h) + np.tanh(h))

def get_headways(positions, road_length):
    """
    Calculate the headways (distances) between consecutive vehicles on a periodic ring road.
    This function maintains the original car ordering and correctly handles the periodic boundary,
    ensuring the last car follows the first.
    
    IMPORTANT: This function expects positions in ORIGINAL CAR ID ORDER, not spatially sorted.
    For spatially sorted positions, use analysis.py:get_headways instead.
    
    Args:
        positions (numpy.ndarray): Array of vehicle positions in their original order.
        road_length (float): The total length of the circular road.
    
    Returns:
        numpy.ndarray: Array of headways between consecutive vehicles.
    """
    N = len(positions)
    if N == 0:
        return np.array([])
        
    headways = np.zeros(N)
    
    for i in range(N):
        # The car in front is at index (i + 1), wrapping around from the last to the first car.
        next_pos = positions[(i + 1) % N]
        current_pos = positions[i]
        
        # Calculate headway, adding road_length for the wrap-around case.
        headway = next_pos - current_pos
        if headway < 0:
            headway += road_length
        headways[i] = headway
    
    return headways

def run_simulations_noisy_plus(num_simulations,
                    t_min,
                    t_mean,
                    v0_range,
                    h_val,
                    road_length_val,
                    num_cars_val,
                    sigma_range,
                    dt,
                    out_folder,
                    tau_range,
                    sample_interval,
                    A_range_or_list):
    """
    Run multiple traffic simulations with stochastic dynamics on a periodic ring road.

    Each simulation represents a single realization of the traffic model with a
    unique set of randomly sampled parameters (v0, tau, initial positions).
    
    Args:
        num_simulations (int): The total number of independent simulations to run.
        t_min (float): A minimum base time for all simulations. The total simulation
                       time will be `t_min` plus an exponentially distributed random value.
        t_mean (float): The mean of the exponential distribution used to generate
                        the variable part of the simulation duration. If set to -1,
                        the simulation time is fixed to `t_min` (no randomness).
        v0_range (float | Sequence[float, float]): Either a single value for fixed `v0`,
                         or a 2-length sequence [min, max] to sample `v0` uniformly.
        h_val (float): The safety distance parameter `h`, held constant for all sims.
        road_length_val (float): The length of the circular road (periodic boundary).
        num_cars_val (int): The number of cars on the road, constant for all sims.
        sigma_range (float | Sequence[float, float]): Either a single value for fixed `sigma`,
                         or a 2-length sequence [min, max] to sample `sigma` uniformly.
        dt (float): The time step size for the Euler-Maruyama integration.
        out_folder (str): The directory where simulation result CSVs will be saved.
        tau_range (float | Sequence[float, float]): Either a single value for fixed `tau`,
                          or a 2-length sequence [min, max] to sample `tau` uniformly.
        sample_interval (float): The time interval at which to save the state of the
                                 system (positions and velocities) to the trajectory.
        A_range_or_list (float | Sequence[float, float] | list): Either a single value for fixed `A_actual`,
                        a 2-length sequence [min, max] to sample uniformly, or a list of amplitudes
                        for each car (must have length equal to num_cars_val).
    
    Returns:
        tuple: A tuple `(results, headways_all)` containing:
               - results (list): A list of summary data for each simulation.
               - headways_all (list): A list of the final headways for each simulation.
    """
    np.random.seed(int(time.time()))
    
    def _create_sampler(value, name):
        """
        Return a callable that samples a value.
        - If `value` is a single number, returns a constant sampler.
        - If `value` is a 2-length sequence [min, max], returns a uniform sampler.
        """
        # Constant value
        if isinstance(value, (int, float, np.floating)):
            const_val = float(value)
            return lambda: const_val
        # Range value
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            if len(value) == 2:
                a, b = float(value[0]), float(value[1])
                if a == b:
                    return lambda: a
                low, high = (a, b) if a <= b else (b, a)
                return lambda: np.random.uniform(low, high)
        raise ValueError(f"{name} must be a number or a 2-length sequence [min, max]. Got: {value}")
    results = []
    headways_all = []

    if out_folder and not os.path.exists(out_folder):
        os.makedirs(out_folder)

    # Build samplers (accept either scalar or [min,max])
    v0_sampler = _create_sampler(v0_range, 'v0_range')
    tau_sampler = _create_sampler(tau_range, 'tau_range')
    sigma_sampler = _create_sampler(sigma_range, 'sigma_range')
    
    # Handle A_range_or_list - check if it's a list of amplitudes for each car
    if isinstance(A_range_or_list, (list, np.ndarray)) and len(A_range_or_list) == num_cars_val:
        # Use predefined amplitudes for each car
        A_values = np.array(A_range_or_list)
        A_sampler = None  # We'll use A_values directly
    else:
        # Use the original sampler for single value or range
        A_sampler = _create_sampler(A_range_or_list, 'A_range_or_list')
        A_values = None

    for j in range(num_simulations):
        # Deterministic total time when t_mean == -1, else exponential offset
        if t_mean == -1:
            t_sim = float(t_min)
        else:
            t_sim = np.random.exponential(scale=t_mean) + t_min
        v0 = v0_sampler()
        tau = tau_sampler()
        sigma = sigma_sampler()
        taus = np.full(num_cars_val, tau)

        # Handle amplitude assignment
        if A_values is not None:
            # Use predefined amplitudes for each car
            A_actual = A_values  # This is now an array of amplitudes for each car
            x0 = np.linspace(0, road_length_val, num_cars_val, endpoint=False) + \
                 A_actual * np.sin(2 * np.pi * np.arange(num_cars_val) / num_cars_val)
        else:
            # Use single amplitude for all cars (original behavior)
            A_actual = A_sampler()
            x0 = np.linspace(0, road_length_val, num_cars_val, endpoint=False) + \
                 A_actual * np.sin(2 * np.pi * np.arange(num_cars_val) / num_cars_val)
        
        v_init = optimal_velocity(h_val, road_length_val/num_cars_val, v0)
        u = np.concatenate([x0, np.full(num_cars_val, v_init)])
        
        # --- Trajectory Sampling Setup ---
        steps = int(t_sim / dt)
        max_time = steps * dt
        sample_times = np.arange(0, max_time + 1e-9, sample_interval)
        # Convert to a set for efficient O(1) lookups inside the hot loop.
        sample_indices = set((sample_times / dt).astype(int))
        trajectory = np.zeros((len(sample_indices), 2*num_cars_val))
        
        current_sample = 0
        if 0 in sample_indices:
            trajectory[current_sample] = u
            current_sample += 1

        # --- Main Integration Loop ---
        for i in range(1, steps + 1):
            positions = u[:num_cars_val]
            velocities = u[num_cars_val:]

            headways = get_headways(positions, road_length_val)
            
            # --- Physics Calculation ---
            v_opt = optimal_velocity(h_val, headways, v0)
            
            # Calculate base deterministic acceleration (unbounded).
            acc_det = (v_opt - velocities) / taus

            # Add simple stochastic noise to the acceleration.
            dv = acc_det
            if sigma > 0:
                #dv += sigma * np.random.normal(0, 1, num_cars_val)
                dv += sigma/sqrt(dt) * np.random.normal(0, 1, num_cars_val)
            # Define position derivative (velocity).
            dx = velocities

            # --- Euler-Maruyama Step ---
            deriv = np.concatenate([dx, dv])
            u = u + deriv * dt
            
            # Wrap positions to keep them on the circular road.
            u[:num_cars_val] = np.mod(u[:num_cars_val], road_length_val)
            
            # --- Store trajectory at specified sample intervals ---
            if i in sample_indices:
                trajectory[current_sample] = u
                current_sample += 1
        
        final = u
        final_headways = get_headways(final[:num_cars_val], road_length_val)

        # Handle A_actual for results - if it's an array, take the mean for summary
        A_summary = np.mean(A_actual) if isinstance(A_actual, np.ndarray) else A_actual
        
        results.append(
            list(x0) + list(final[:num_cars_val]) + list(final[num_cars_val:]) + 
            list(taus) + [v0, sigma, t_sim, A_summary]
        )
        headways_all.append(list(final_headways))

        if out_folder:
            # Only write compact 2D CSV matrix with header: [time, car0..carN-1, info]
            # Rows: one per sampled time; last row is a meta row with time='__meta__' and JSON in 'info'.
            sol_samples = trajectory  # shape: [num_samples, 2N] (positions then velocities)
            num_samples = sol_samples.shape[0]
            car_ids = [str(i) for i in range(num_cars_val)]
            header = ["time"] + car_ids + ["info"]

            rows = []
            # Regular data rows
            for idx, t in enumerate(sample_times):
                row = [float(t)] + list(map(float, sol_samples[idx, :num_cars_val])) + [""]
                rows.append(row)

            # Meta row at the end with run information
            meta = {
                "sample_interval": float(sample_interval),
                "v0": float(v0),
                "sigma": float(sigma),
                "tau": float(tau),
                "A_actual": float(A_summary),
                "A_values": A_actual.tolist() if isinstance(A_actual, np.ndarray) else [float(A_actual)],
                "t_sim": float(t_sim),
                "road_length": float(road_length_val),
                "num_cars": int(num_cars_val),
            }
            try:
                import json as _json
                meta_str = _json.dumps(meta, separators=(",", ":"))
            except Exception:
                meta_str = str(meta)
            rows.append(["__meta__"] + [""] * num_cars_val + [meta_str])

            out_csv_long = os.path.join(out_folder, f"simulation_{j}_2d.csv")
            pd.DataFrame(rows, columns=header).to_csv(out_csv_long, index=False)


            general_result_folder = os.path.join(out_folder, 'experiment_general_result')
            if not os.path.exists(general_result_folder):
                os.makedirs(general_result_folder)

            cols = ([f"Car{i}_init" for i in range(num_cars_val)] +
                    [f"Car{i}_final" for i in range(num_cars_val)] +
                    [f"Vel{i}_final" for i in range(num_cars_val)] +
                    [f"Tau{i}" for i in range(num_cars_val)] +
                    ["v0", "sigma", "t_sim", "A_actual", "sample_interval"])
            
            result_row = {
                "v0": v0, "sigma": sigma, "t_sim": t_sim, 
                "A_actual": A_summary, "sample_interval": sample_interval
            }
            for c in range(num_cars_val):
                result_row[f"Car{c}_init"] = x0[c]
                result_row[f"Car{c}_final"] = final[c]
                result_row[f"Vel{c}_final"] = final[c + num_cars_val]
                result_row[f"Tau{c}"] = taus[c]
            
            df_x_plus = pd.DataFrame([result_row])
            df_x_plus.to_csv(os.path.join(general_result_folder, f"simulation_{j}_x_plus.csv"), index=False)

            # Save speed data for each car at each time step
            speed_result_folder = os.path.join(out_folder, 'experiment_speed_result')
            if not os.path.exists(speed_result_folder):
                os.makedirs(speed_result_folder)

            # Create speed data DataFrame
            speed_data = []
            for idx, t in enumerate(sample_times):
                row = {"time": float(t)}
                for car_idx in range(num_cars_val):
                    row[f"Car{car_idx}_speed"] = float(sol_samples[idx, num_cars_val + car_idx])
                speed_data.append(row)
            
            df_speeds = pd.DataFrame(speed_data)
            df_speeds.to_csv(os.path.join(speed_result_folder, f"simulation_{j}_speeds_plus.csv"), index=False)

    return results, headways_all 