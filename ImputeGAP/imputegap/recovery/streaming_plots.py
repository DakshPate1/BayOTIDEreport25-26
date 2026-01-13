"""
Visualization utilities for streaming imputation evaluation.

Provides plotting functions for convergence curves, latency tracking, and
error evolution over time.
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Optional, List, Tuple, Dict
from .streaming import StreamingResults
from matplotlib.animation import FuncAnimation


def plot_convergence(results: StreamingResults, series_idx: int, 
                     timestamp_idx: int, ax: Optional[plt.Axes] = None,
                     show_ground_truth: bool = True,
                     show_smoothed: bool = True,
                     title: Optional[str] = None) -> plt.Axes:
    """
    Plot convergence curve for a specific missing entry.
    
    Shows how the imputed value for a missing entry evolves over time as
    more data arrives.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 6))
    
    # Get convergence curve
    convergence = results.get_convergence_curve(series_idx, timestamp_idx)
    timestamps = np.arange(timestamp_idx, timestamp_idx + len(convergence))
    
    # Plot online imputations
    ax.plot(timestamps, convergence, 'b-', linewidth=2, label='Online Estimate (Real-Time)', alpha=0.7)
    ax.scatter(timestamps, convergence, c='blue', s=20, alpha=0.5)
    
    # Plot ground truth if available
    if show_ground_truth and timestamp_idx < results.T:
        gt_value = results.ground_truth[timestamp_idx, series_idx]
        ax.axhline(y=gt_value, color='green', linestyle='--', linewidth=2, 
                   label=f'Actual Value (Ground Truth)', alpha=0.8)
    
    # Plot smoothed imputation if available
    if show_smoothed and results.smoothed_imputations is not None:
        smoothed_value = results.smoothed_imputations[timestamp_idx, series_idx]
        if not np.isnan(smoothed_value):
            ax.axhline(y=smoothed_value, color='red', linestyle=':', linewidth=3,
                       label=f'Final Estimate (Smoothed)', alpha=0.8)
    
    ax.set_xlabel('Timestamp (as more data arrives)', fontsize=12)
    ax.set_ylabel('Imputed Value', fontsize=12)
    
    if title is None:
        title = f'Imputation Convergence for a Single Missing Point'
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.text(0.5, -0.2, f'(Series {series_idx} at Timestamp {timestamp_idx})', size=12, ha="center", transform=ax.transAxes)

    
    ax.legend(loc='best', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    return ax


def plot_latency(results: StreamingResults, ax: Optional[plt.Axes] = None,
                 log_scale: bool = False,
                 title: Optional[str] = None) -> plt.Axes:
    """
    Plot processing latency per timestamp.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    timestamps = np.arange(results.T)
    latency = results.latency
    
    ax.plot(timestamps, latency * 1000, 'r-', linewidth=1.5, alpha=0.7, label='Per-Timestamp Latency')
    ax.fill_between(timestamps, 0, latency * 1000, alpha=0.2, color='red')
    
    if log_scale:
        ax.set_yscale('log')
    
    ax.set_xlabel('Timestamp', fontsize=12)
    ax.set_ylabel('Latency (ms)', fontsize=12)
    
    if title is None:
        title = 'BayOTIDE Online Processing Latency'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    
    mean_latency = np.mean(latency) * 1000
    max_latency = np.max(latency) * 1000
    ax.text(0.98, 0.98, f'Mean: {mean_latency:.2f} ms\nMax: {max_latency:.2f} ms',
            transform=ax.transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax.legend(loc='upper left')
    
    return ax


def plot_error_evolution(results: StreamingResults, ax: Optional[plt.Axes] = None,
                         metric: str = 'RMSE',
                         title: Optional[str] = None) -> plt.Axes:
    """
    Plot error evolution over time.
    
    Shows how RMSE or MAE evolves as more data is processed.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(12, 6))
    
    timestamps = np.arange(results.T)
    
    if metric.upper() == 'RMSE':
        errors = results.online_rmse
        ylabel = 'Online RMSE'
    elif metric.upper() == 'MAE':
        errors = results.online_mae
        ylabel = 'Online MAE'
    else:
        raise ValueError(f"Unknown metric: {metric}. Use 'RMSE' or 'MAE'.")
    
    valid_mask = ~np.isnan(errors)
    if valid_mask.any():
        ax.plot(timestamps[valid_mask], errors[valid_mask], 'b-', linewidth=2, alpha=0.7, label=f'Per-Timestamp {metric}')
    
    ax.set_xlabel('Timestamp', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    
    if title is None:
        title = f'Real-Time Imputation Error ({metric})'
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    ax.grid(True, alpha=0.3)
    
    if valid_mask.any():
        final_error = errors[valid_mask][-1]
        ax.text(0.98, 0.98, f'Final {ylabel}: {final_error:.4f}',
                transform=ax.transAxes, fontsize=12, verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.legend(loc='upper left')
    
    return ax


def plot_multi_convergence(results: StreamingResults, 
                          missing_entries: List[Tuple[int, int]],
                          figsize: Tuple[int, int] = (15, 5),
                          show_ground_truth: bool = True,
                          show_smoothed: bool = True) -> plt.Figure:
    """
    Plot convergence curves for multiple missing entries.
    """
    n_entries = len(missing_entries)
    if n_entries == 0:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No missing entries found to plot.", ha='center', va='center')
        ax.axis('off')
        return fig

    n_cols = min(3, n_entries)
    n_rows = (n_entries + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, squeeze=False)
    axes = axes.flatten()
    
    for idx, (series_idx, timestamp_idx) in enumerate(missing_entries):
        ax = axes[idx]
        plot_convergence(results, series_idx, timestamp_idx, ax=ax,
                        show_ground_truth=show_ground_truth,
                        show_smoothed=show_smoothed)
    
    # Hide unused subplots
    if n_entries > 1:
        for idx in range(n_entries, len(axes)):
            axes[idx].axis('off')
    
    fig.suptitle('Convergence Analysis for Multiple Missing Data Points', fontsize=16, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    return fig


def plot_streaming_summary(results: StreamingResults, 
                          missing_entries: Optional[List[Tuple[int, int]]] = None,
                          figsize: Tuple[int, int] = (16, 12)) -> plt.Figure:
    """
    Create a comprehensive summary plot of streaming evaluation.
    """
    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(3, 2, hspace=0.5, wspace=0.3)
    
    # Plot 1: Latency
    ax1 = fig.add_subplot(gs[0, :])
    plot_latency(results, ax=ax1)
    
    # Plot 2: Error evolution (RMSE)
    ax2 = fig.add_subplot(gs[1, 0])
    plot_error_evolution(results, ax=ax2, metric='RMSE')
    
    # Plot 3: Error evolution (MAE)
    ax3 = fig.add_subplot(gs[1, 1])
    plot_error_evolution(results, ax=ax3, metric='MAE')
    
    # Plot 4-5: Convergence curves
    if missing_entries is None:
        missing_entries = []
        for t in range(min(50, results.T)):
            for n in range(min(10, results.N)):
                if results.missing_mask[t, n]:
                    missing_entries.append((n, t))
                    if len(missing_entries) >= 2:
                        break
            if len(missing_entries) >= 2:
                break
    
    if len(missing_entries) > 0:
        ax4 = fig.add_subplot(gs[2, 0])
        plot_convergence(results, missing_entries[0][0], missing_entries[0][1], ax=ax4)
    
    if len(missing_entries) > 1:
        ax5 = fig.add_subplot(gs[2, 1])
        plot_convergence(results, missing_entries[1][0], missing_entries[1][1], ax=ax5)

    fig.suptitle('BayOTIDE: Streaming Imputation Performance Summary', fontsize=20, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.96])
    
    return fig

def plot_imputation_overlay(results: StreamingResults, 
                            series_to_plot: List[int],
                            figsize: Tuple[int, int] = (16, 8),
                            ) -> plt.Figure:
    """
    Overlays the ground truth, observed points, and imputed values for selected series.
    """
    n_series = len(series_to_plot)
    fig, axes = plt.subplots(n_series, 1, figsize=figsize, sharex=True, squeeze=False)
    axes = axes.flatten()

    # Use smoothed imputations if available, otherwise fall back to online
    imputed_data = results.smoothed_imputations if results.smoothed_imputations is not None else results.online_imputations
    imputation_label = 'Imputed Values (Smoothed)' if results.smoothed_imputations is not None else 'Imputed Values (Online)'

    for i, series_idx in enumerate(series_to_plot):
        ax = axes[i]
        
        # 1. Plot the complete, original data as a faint line
        ax.plot(results.ground_truth[:, series_idx], color='gray', linestyle='--', linewidth=1.5, label='Ground Truth (Full Signal)')
        
        # 2. Plot the observed data points as prominent dots
        observed_mask = ~results.missing_mask[:, series_idx]
        ax.scatter(np.arange(results.T)[observed_mask], results.ground_truth[observed_mask, series_idx], 
                   c='blue', s=15, label='Observed Data Points', zorder=3)
        
        # 3. Plot the imputed values as a solid line, only where data was missing
        missing_mask = results.missing_mask[:, series_idx]
        ax.plot(np.arange(results.T)[missing_mask], imputed_data[missing_mask, series_idx], 
                'r-', linewidth=2, label=imputation_label, zorder=2)

        ax.set_ylabel(f'Value', fontsize=12)
        ax.grid(True, which='major', linestyle='--', linewidth='0.5', color='grey')
        ax.grid(True, which='minor', linestyle=':', linewidth='0.5', color='lightgrey')
        ax.legend()
        ax.set_title(f'Imputation Overlay for Series {series_idx}', fontsize=14)

    axes[-1].set_xlabel('Timestamp', fontsize=12)
    fig.suptitle('Visual Imputation Check: Ground Truth vs. Imputed Values', fontsize=18, fontweight='bold')
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    
    return fig

def create_imputation_animation(results: StreamingResults, 
                                series_idx: int,
                                figsize: Tuple[int, int] = (12, 7)) -> FuncAnimation:
    """
    Creates an animation of the streaming imputation process for a single series.

    Parameters
    ----------
    results : StreamingResults
        The results object from the streaming evaluation.
    series_idx : int
        The index of the time series to animate.
    figsize : tuple, optional
        The figure size for the plot.

    Returns
    -------
    matplotlib.animation.FuncAnimation
        The animation object. To display in a notebook, use:
        from IPython.display import HTML
        HTML(anim.to_jshtml())
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    T = results.T
    ground_truth = results.ground_truth[:, series_idx]
    online_imputations = results.online_imputations[:, series_idx]
    missing_mask = results.missing_mask[:, series_idx]
    
    # Static plot elements
    ax.plot(ground_truth, color='gray', linestyle='--', linewidth=1.5, label='Ground Truth (Full Signal)')
    ax.set_title(f'Live Imputation Simulation for Series {series_idx}', fontsize=16, fontweight='bold')
    ax.set_xlabel('Timestamp', fontsize=12)
    ax.set_ylabel('Value', fontsize=12)
    ax.grid(True, which='major', linestyle='--', linewidth='0.5', color='grey')
    
    # Dynamic plot elements (will be updated in the animation)
    observed_points, = ax.plot([], [], 'bo', label='Observed Data')
    imputed_points, = ax.plot([], [], 'ro', markersize=6, label='Imputed Data (Online)')
    time_line = ax.axvline(x=0, color='k', linestyle=':', linewidth=2, label='Current Time')
    
    ax.legend(loc='upper right')
    ax.set_xlim(0, T)
    # Adjust Y-axis limits to have some padding
    min_val, max_val = np.nanmin(ground_truth), np.nanmax(ground_truth)
    padding = (max_val - min_val) * 0.1
    ax.set_ylim(min_val - padding, max_val + padding)

    # Animation function
    def animate(t):
        # Get all data up to the current frame 't'
        x_data = np.arange(t + 1)
        
        # Update observed points
        observed_mask_t = ~missing_mask[:t + 1]
        observed_points.set_data(x_data[observed_mask_t], ground_truth[:t + 1][observed_mask_t])
        
        # Update imputed points
        imputed_mask_t = missing_mask[:t + 1]
        imputed_points.set_data(x_data[imputed_mask_t], online_imputations[:t + 1][imputed_mask_t])
        
        # Update time line
        time_line.set_xdata([t, t])
        
        return observed_points, imputed_points, time_line

    anim = FuncAnimation(fig, animate, frames=T, interval=50, blit=True)
    plt.close(fig) # Prevent the static figure from displaying
    return anim