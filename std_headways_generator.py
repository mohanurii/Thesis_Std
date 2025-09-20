#!/usr/bin/env python3
"""
Notebook-friendly version for generating multiple std_headways plots.
This can be run directly in a Jupyter notebook or as a Python script.
"""

import os
import matplotlib.pyplot as plt
from analysis import plot_std_headways
import glob

def generate_multiple_std_headways_plots(num_simulations=10, folder="experiment_results_plus", output_folder="std_headways", road_length=60):
    """
    Generate plot_std_headways for multiple simulations and save them.
    
    Args:
        num_simulations (int): Number of simulations to process
        folder (str): Input folder containing simulation data  
        output_folder (str): Output folder for saving plots
        road_length (float): Length of the circular road
    
    Returns:
        tuple: (successful_count, failed_count, list_of_generated_files)
    """
    
    # Create output folder if it doesn't exist
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"✅ Created folder: {output_folder}")
    
    # Process simulations
    successful_plots = 0
    failed_plots = 0
    generated_files = []
    
    print(f"🎯 Processing {num_simulations} simulations...")
    
    for sim_id in range(num_simulations):
        try:
            print(f"📈 Processing simulation {sim_id}...", end=" ")
            
            # Create output filename
            output_filename = f"std_headways_sim_{sim_id}.png"
            output_path = os.path.join(output_folder, output_filename)
            
            # Generate the plot and save it (without displaying)
            times, stds = plot_std_headways(
                sim_id=sim_id, 
                folder=folder, 
                road_length=road_length, 
                save_path=output_path,
                show_plot=False  # Don't display the plot
            )
            
            # Close the plot to free memory (since we're saving it)
            plt.close()
            
            successful_plots += 1
            generated_files.append(output_path)
            print(f"✅ Saved")
            
        except Exception as e:
            failed_plots += 1
            print(f"❌ Failed: {str(e)}")
            # Make sure to close any open plots even if there was an error
            plt.close()
    
    # Summary
    print(f"\n📊 Summary:")
    print(f"  ✅ Successful plots: {successful_plots}")
    print(f"  ❌ Failed plots: {failed_plots}")
    print(f"  📁 Output folder: {output_folder}")
    
    return successful_plots, failed_plots, generated_files

# Example usage for notebook:
# successful, failed, files = generate_multiple_std_headways_plots(num_simulations=20)
