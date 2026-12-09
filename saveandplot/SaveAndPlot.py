import scipy.io as sio
# from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np


import os
import datetime


def save_to_mat_SAC(save_array):
    """Save dictionary data to a .mat file."""
    current_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")  # Year, month, day, hour, minute, and second.
    filename = f"SAC_{current_time}.mat"  # Generate the output filename.
    dir_path = "./results/SAC"  # Output directory.
    os.makedirs(dir_path, exist_ok=True)  # Create the directory if necessary.
    file_path = os.path.join(dir_path, filename)  # Full output path.
    sio.savemat(file_path, save_array)  # Save the data.
    print(f"Data saved to {file_path}")

def save_to_mat_DQN(save_array):
    """Save dictionary data to a .mat file."""
    current_time = datetime.datetime.now().strftime("%Y%m%d%H%M%S")  # Year, month, day, hour, minute, and second.
    filename = f"DQN_{current_time}.mat"  # Generate the output filename.
    dir_path = "./results/DQN"  # Output directory.
    os.makedirs(dir_path, exist_ok=True)  # Create the directory if necessary.
    file_path = os.path.join(dir_path, filename)  # Full output path.
    sio.savemat(file_path, save_array)  # Save the data.
    print(f"Data saved to {file_path}")


def plot_metrics(save_array, metrics=None):
    # Set the default metrics.
    if metrics is None:
        metrics = ['latency', 'energy_consumption','perceptual_precision', 'utility']

    # Validate the requested metrics.
    for metric in metrics:
        if metric not in save_array:
            raise ValueError(f"Metric {metric} does not exist in save_array.")

    # Initialize the figure layout.
    time_steps = save_array[metrics[0]].shape[1]  # Get the number of time steps from the first metric.
    x = np.arange(time_steps)

    # Create an adaptive subplot layout.
    n_metrics = len(metrics)
    ncols = 2  # Display two subplots per row.
    nrows = (n_metrics + ncols - 1) // ncols  # Calculate the required number of rows.

    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 4 * nrows))
    axs = axs.ravel()  # Flatten the subplot array.

    # Plot each metric.
    for i, metric in enumerate(metrics):
        # Compute the average over episodes for each time step.
        avg_values = np.mean(save_array[metric], axis=0)

        # Format the label.
        label = metric.replace('_', ' ').title()

        # Plot the curve.
        axs[i].plot(x, avg_values, marker='o', color='#1f77b4')
        axs[i].set_title(label)
        axs[i].set_xlabel('Time Step')
        axs[i].set_ylabel(label)
        axs[i].grid(True, alpha=0.5)

    # Hide unused subplots.
    for j in range(len(metrics), nrows * ncols):
        axs[j].axis('off')

    plt.tight_layout()
    plt.show()
