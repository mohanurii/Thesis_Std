# Traffic Simulation Project

This project implements a stochastic traffic simulation based on the Optimal Velocity Model (OVM) with additive white Gaussian noise. The simulation models traffic flow on a circular road with realistic driver behavior including reaction times and stochastic perturbations.

## 🚗 Project Overview

The simulation solves the following system of stochastic differential equations (SDEs) for N cars on a periodic ring road:

```
d(x_i) = v_i * dt
d(v_i) = [(V_opt(h_i) - v_i) / τ] * dt + σ * dW_i(t)
```

Where:
- `x_i`: position of car i
- `v_i`: velocity of car i  
- `h_i`: headway (distance) to the car ahead of i
- `V_opt`: The optimal velocity function
- `τ (tau)`: The driver's reaction time
- `σ (sigma)`: The intensity of the stochastic noise
- `dW_i(t)`: A Wiener process (white Gaussian noise)

## 📁 Project Structure

- `noisy_plus_core.py` - Main simulation engine implementing the OVM with noise
- `analysis.py` - Analysis and plotting functions for headway analysis
- `animation.py` - Animation generation for visualizing traffic flow
- `june.ipynb` - Jupyter notebook with example simulations and analysis
- `requirements.txt` - Python dependencies
- `environment_setup.py` - Automated environment setup script

## 🛠️ Environment Setup

### Option 1: Automated Setup (Recommended)

Run the automated setup script:

```bash
python environment_setup.py
```

This will:
- Create a virtual environment called `traffic_env`
- Install all required dependencies
- Set up Jupyter kernel for the environment

### Option 2: Manual Setup

1. **Create a virtual environment:**
   ```bash
   python -m venv traffic_env
   ```

2. **Activate the virtual environment:**
   - Windows: `traffic_env\Scripts\activate`
   - macOS/Linux: `source traffic_env/bin/activate`

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Jupyter kernel:**
   ```bash
   python -m ipykernel install --user --name=traffic_env --display-name="Traffic Simulation"
   ```

## 🚀 Running the Project

### Start Jupyter Notebook

After activating your virtual environment:

```bash
python -m jupyter notebook
```

Then open `june.ipynb` to run the example simulations.

### Run Python Scripts Directly

```bash
# Run a simulation
python noisy_plus_core.py

# Run analysis
python analysis.py

# Generate animations
python animation.py
```

## 📊 Example Usage

The `june.ipynb` notebook contains a complete example that:

1. **Runs multiple simulations** with different parameters
2. **Analyzes headways** at specific time points
3. **Plots standard deviation** of headways over time
4. **Generates animations** showing traffic flow

### Key Parameters

- `num_simulations`: Number of independent simulation runs
- `v0_range`: Range for desired velocity parameter
- `tau_range`: Range for driver reaction times
- `sigma`: Noise intensity
- `road_length`: Length of the circular road
- `num_cars`: Number of vehicles

## 📈 Output

The simulation generates:
- CSV files with vehicle positions and velocities over time
- Parameter files with simulation settings
- GIF animations showing traffic flow
- Analysis plots of headway distributions

## 🔬 Analysis Features

- **Headway Analysis**: Plot headways between vehicles at specific times
- **Statistical Analysis**: Standard deviation of headways over time
- **Visualization**: Animated GIFs showing traffic flow on circular road
- **Parameter Studies**: Easy modification of simulation parameters

## 📋 Dependencies

- `numpy` - Numerical computations
- `pandas` - Data manipulation and CSV handling
- `matplotlib` - Plotting and visualization
- `imageio-ffmpeg` - Animation generation
- `jupyter` - Interactive notebooks
- `pillow` - Image processing for animations

## 🎯 Research Applications

This simulation is useful for:
- Traffic flow analysis
- Driver behavior modeling
- Stochastic dynamics in transportation systems
- Educational demonstrations of complex systems

## 📝 Notes

- The simulation uses the Euler-Maruyama method for numerical integration
- All vehicles have identical reaction times within each simulation
- Initial conditions include small perturbations to break symmetry
- The system naturally evolves to show traffic wave phenomena

## 🤝 Contributing

Feel free to modify parameters, add new analysis functions, or extend the simulation capabilities. The modular design makes it easy to add new features. 