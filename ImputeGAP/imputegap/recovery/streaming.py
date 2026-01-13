"""
Streaming Imputation Evaluation Module

This module provides infrastructure for evaluating imputation algorithms in a real-time
streaming setting, where data arrives timestamp-by-timestamp. This enables testing
online imputation capabilities and tracking convergence of imputed values over time.
"""

import time
import numpy as np
from abc import ABC, abstractmethod
from typing import Optional, Dict, List, Tuple, Any
from collections import defaultdict


class StreamingImputer(ABC):
    """
    Abstract base class for streaming-capable imputation models.
    
    Models that support real-time online imputation should implement this interface.
    This allows them to process data one timestamp at a time and maintain internal state.
    
    Methods
    -------
    process_timestamp(observed_vector, timestamp_idx, missing_mask)
        Process one timestamp of data and update internal state.
    get_current_imputations()
        Get current imputed values for all missing entries.
    smooth()
        Optional: Run smoothing pass for improved accuracy (may require full sequence).
    reset()
        Reset model state to initial conditions.
    """
    
    @abstractmethod
    def process_timestamp(self, observed_vector: np.ndarray, timestamp_idx: int, 
                         missing_mask: np.ndarray) -> None:
        """
        Process one timestamp of observed data.
        
        Parameters
        ----------
        observed_vector : np.ndarray
            Observed values at current timestamp (shape: N,). Missing values should be NaN.
        timestamp_idx : int
            Index of current timestamp (0-indexed).
        missing_mask : np.ndarray
            Boolean mask indicating which values are missing (shape: N,).
        """
        pass
    
    @abstractmethod
    def get_current_imputations(self) -> np.ndarray:
        """
        Get current imputed values for all missing entries.
        
        Returns
        -------
        np.ndarray
            Imputed values (shape: N,). Should contain values for all entries,
            including observed ones (which may be unchanged or updated).
        """
        pass
    
    def smooth(self) -> None:
        """
        Run smoothing pass for improved accuracy.
        
        This is optional - some models may not support smoothing, or it may
        require the full sequence to be available. Default implementation does nothing.
        """
        pass
    
    def reset(self) -> None:
        """
        Reset model state to initial conditions.
        
        Default implementation does nothing - subclasses should override if needed.
        """
        pass


class StreamingDataGenerator:
    """
    Generator that simulates real-time data arrival from a static dataset or live source.
    
    Can work with:
    1. Static datasets (simulation mode)
    2. Live data sources (REST API, WebSocket, files) via StreamingDataSource
    
    Parameters
    ----------
    data : np.ndarray or str or StreamingDataSource, optional
        - If np.ndarray: Static dataset (shape: T x N or N x T)
        - If str: Source URL/path (will auto-detect type and create connector)
        - If StreamingDataSource: Direct data source connector
    missing_mask : np.ndarray, optional
        Boolean mask for static datasets (shape: T x N or N x T).
        Ignored for live sources.
    delay : float, optional
        Artificial delay in seconds between timestamps (default: 0.0).
        Only used for static datasets.
    source_type : str, optional
        Explicit source type for string sources: 'rest', 'websocket', 'file', 'auto'
    source_kwargs : dict, optional
        Additional parameters for live source connectors
    """
    
    def __init__(self, data=None, missing_mask: Optional[np.ndarray] = None,
                 delay: float = 0.0, source_type: Optional[str] = None,
                 source_kwargs: Optional[Dict] = None):
        # Check if data is a live source (string URL/path or StreamingDataSource)
        from imputegap.recovery.streaming_sources import StreamingDataSource, create_streaming_source
        
        if isinstance(data, str):
            # String URL/path - create live source
            source_kwargs = source_kwargs or {}
            self.live_source = create_streaming_source(data, source_type=source_type, **source_kwargs)
            self.live_source.connect()
            self.is_live = True
            # N will be determined from first fetch (may not be available yet)
            try:
                self.N = self.live_source.N
            except (ValueError, AttributeError):
                self.N = None  # Will be determined from first data point
            self.T = None  # Unknown for live sources
            self.data = None
            self.missing_mask = None
            self.delay = 0.0  # Not used for live sources
            self.current_idx = 0
            return
        
        elif isinstance(data, StreamingDataSource):
            # Direct StreamingDataSource object
            self.live_source = data
            if not self.live_source.connected:
                self.live_source.connect()
            self.is_live = True
            # N will be determined from first fetch (may not be available yet)
            try:
                self.N = self.live_source.N
            except (ValueError, AttributeError):
                self.N = None  # Will be determined from first data point
            self.T = None
            self.data = None
            self.missing_mask = None
            self.delay = 0.0
            self.current_idx = 0
            return
        
        elif data is None:
            raise ValueError("data cannot be None. Provide array, file path, or API URL.")
        
        # Static dataset mode (original behavior)
        self.is_live = False
        self.live_source = None
        
        # Determine data orientation
        # ImputeGap uses (N, T) format: N=series, T=timestamps
        # We need to yield columns (one timestamp at a time)
        if data.shape[0] < data.shape[1]:
            # Likely (N, T) format - use as is, iterate over columns
            self.data = data
            self.N, self.T = data.shape
            self.data_format = 'NT'  # (N, T) format
        else:
            # Likely (T, N) format - transpose to (N, T) for consistency
            self.data = data.T
            self.N, self.T = self.data.shape
            self.data_format = 'TN'  # Was (T, N), now (N, T)
        
        # Handle missing mask
        if missing_mask is None:
            self.missing_mask = np.zeros((self.N, self.T), dtype=bool)
        else:
            if missing_mask.shape == (self.N, self.T):
                self.missing_mask = missing_mask
            elif missing_mask.shape[0] == self.T and missing_mask.shape[1] == self.N:
                # Mask is (T, N), transpose to (N, T)
                self.missing_mask = missing_mask.T
            else:
                raise ValueError(f"Missing mask shape {missing_mask.shape} doesn't match data shape ({self.N}, {self.T})")
        
        self.delay = delay
        self.current_idx = 0
    
    def __iter__(self):
        """Make this class iterable."""
        return self
    
    def __next__(self) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Yield next timestamp of data.
        
        Returns
        -------
        tuple
            (observed_vector, timestamp_idx, missing_mask_vector)
            - observed_vector: np.ndarray (N,) with NaN for missing values
            - timestamp_idx: int, current timestamp index
            - missing_mask_vector: np.ndarray (N,) boolean mask
        """
        # Live source mode
        if self.is_live:
            try:
                observed_vector, timestamp_idx, missing_mask_vec = self.live_source.fetch_next()
                # Update N if it wasn't set yet
                if self.N is None:
                    self.N = len(observed_vector)
                self.current_idx = timestamp_idx + 1
                return observed_vector, timestamp_idx, missing_mask_vec
            except (StopIteration, EOFError, ConnectionError) as e:
                # End of stream or connection lost
                raise StopIteration from e
        
        # Static dataset mode
        if self.current_idx >= self.T:
            raise StopIteration
        
        # Apply delay if specified
        if self.delay > 0:
            time.sleep(self.delay)
        
        # Get current timestamp data
        # Data is stored as (N, T), so we get column timestamp_idx
        timestamp_data = self.data[:, self.current_idx].copy()  # Get column (all series at this timestamp)
        missing_mask_vec = self.missing_mask[:, self.current_idx]  # Get column mask
        
        # Set missing values to NaN
        timestamp_data[missing_mask_vec] = np.nan
        
        idx = self.current_idx
        self.current_idx += 1
        
        return timestamp_data, idx, missing_mask_vec
    
    def reset(self):
        """Reset generator to start."""
        if self.is_live:
            if self.live_source:
                self.live_source.disconnect()
                self.live_source.connect()
            self.current_idx = 0
        else:
            self.current_idx = 0
    
    def __len__(self):
        """Return number of timestamps."""
        if self.is_live:
            # Unknown length for live sources
            return float('inf')
        elif self.T is not None:
            return self.T
        else:
            return 0
    
    def __del__(self):
        """Cleanup: disconnect live sources."""
        if self.is_live and self.live_source and self.live_source.connected:
            try:
                self.live_source.disconnect()
            except:
                pass


class StreamingResults:
    """
    Storage class for streaming evaluation results.
    
    Tracks imputation history, latency, and convergence metrics over time.
    
    Attributes
    ----------
    online_imputations : np.ndarray
        History of online (filtered) imputations (shape: T x N).
    smoothed_imputations : np.ndarray, optional
        Final smoothed imputations after full sequence (shape: T x N).
    latency : np.ndarray
        Processing time per timestamp in seconds (shape: T,).
    online_rmse : np.ndarray
        Online RMSE per timestamp (shape: T,).
    online_mae : np.ndarray
        Online MAE per timestamp (shape: T,).
    ground_truth : np.ndarray
        Ground truth values (shape: T x N).
    missing_mask : np.ndarray
        Missing value mask (shape: T x N).
    """
    
    def __init__(self, T: int, N: int, ground_truth: np.ndarray, 
                 missing_mask: np.ndarray):
        """
        Initialize results storage.
        
        Parameters
        ----------
        T : int
            Number of timestamps.
        N : int
            Number of series/dimensions.
        ground_truth : np.ndarray
            Ground truth values (shape: T x N).
        missing_mask : np.ndarray
            Missing value mask (shape: T x N).
        """
        self.T = T
        self.N = N
        
        # Ensure ground_truth and missing_mask are in (T, N) format
        # If they're (N, T), transpose them
        if ground_truth.shape == (N, T):
            # Data is (N, T), transpose to (T, N)
            self.ground_truth = ground_truth.T
            self.missing_mask = missing_mask.T
        elif ground_truth.shape == (T, N):
            # Data is already (T, N)
            self.ground_truth = ground_truth
            self.missing_mask = missing_mask
        else:
            raise ValueError(f"Ground truth shape {ground_truth.shape} doesn't match expected (T={T}, N={N}) or (N={N}, T={T})")
        
        # Initialize storage arrays - shape (T, N) where T=timestamps, N=series
        self.online_imputations = np.full((T, N), np.nan)
        self.smoothed_imputations = None
        self.latency = np.zeros(T)
        self.online_rmse = np.full(T, np.nan)
        self.online_mae = np.full(T, np.nan)
    
    def update_online(self, timestamp_idx: int, imputations: np.ndarray, 
                      latency: float):
        """
        Update online results for a timestamp.
        
        Parameters
        ----------
        timestamp_idx : int
            Timestamp index.
        imputations : np.ndarray
            Current imputed values (shape: N,).
        latency : float
            Processing time in seconds.
        """
        self.online_imputations[timestamp_idx, :] = imputations
        self.latency[timestamp_idx] = latency
        
        # Compute metrics for missing values at this timestamp
        missing_at_t = self.missing_mask[timestamp_idx, :]
        if missing_at_t.any():
            gt_vals = self.ground_truth[timestamp_idx, missing_at_t]
            imp_vals = imputations[missing_at_t]
            
            # Only compute if we have valid imputations
            if not np.isnan(imp_vals).all():
                mse = np.nanmean((gt_vals - imp_vals) ** 2)
                self.online_rmse[timestamp_idx] = np.sqrt(mse)
                self.online_mae[timestamp_idx] = np.nanmean(np.abs(gt_vals - imp_vals))
    
    def set_smoothed(self, smoothed_imputations: np.ndarray):
        """
        Set final smoothed imputations.
        
        Parameters
        ----------
        smoothed_imputations : np.ndarray
            Smoothed imputations (shape: T x N).
        """
        self.smoothed_imputations = smoothed_imputations
    
    def get_convergence_curve(self, series_idx: int, timestamp_idx: int) -> np.ndarray:
        """
        Get convergence curve for a specific missing entry.
        
        Parameters
        ----------
        series_idx : int
            Series/dimension index.
        timestamp_idx : int
            Timestamp index where the value is missing.
        
        Returns
        -------
        np.ndarray
            Convergence curve: imputed values for this entry from timestamp_idx onwards.
        """
        if timestamp_idx >= self.T:
            return np.array([])
        
        # Get online imputations for this entry from timestamp_idx onwards
        curve = self.online_imputations[timestamp_idx:, series_idx]
        return curve


class StreamingWrapper(StreamingImputer):
    """
    Wrapper that adapts batch-only imputation models to streaming mode.
    
    This allows any BaseImputer subclass to be tested in streaming mode by
    maintaining a buffer of recent data and calling the model's impute() method
    periodically or on-demand.
    
    Parameters
    ----------
    base_imputer : BaseImputer
        The batch imputation model to wrap.
    buffer_size : int, optional
        Size of sliding window buffer (default: 10).
    lag : int, optional
        Number of timestamps to wait before smoothing (default: 0).
        If lag > 0, uses fixed-lag smoothing; if 0, uses filtered mode.
    """
    
    def __init__(self, base_imputer, buffer_size: int = 10, lag: int = 0):
        self.base_imputer = base_imputer
        self.buffer_size = buffer_size
        self.lag = lag
        
        # Buffer storage
        self.data_buffer = []
        self.mask_buffer = []
        self.current_imputations = None
        self.current_timestamp = 0
        
        # Get data shape from base imputer
        if hasattr(base_imputer, 'incomp_data') and base_imputer.incomp_data is not None:
            self.N = base_imputer.incomp_data.shape[1] if len(base_imputer.incomp_data.shape) > 1 else base_imputer.incomp_data.shape[0]
        else:
            self.N = None
    
    def process_timestamp(self, observed_vector: np.ndarray, timestamp_idx: int,
                         missing_mask: np.ndarray) -> None:
        """
        Process one timestamp using sliding window approach.
        
        Parameters
        ----------
        observed_vector : np.ndarray
            Observed values at current timestamp.
        timestamp_idx : int
            Current timestamp index.
        missing_mask : np.ndarray
            Boolean mask for missing values.
        """
        self.current_timestamp = timestamp_idx
        
        # Add to buffer
        self.data_buffer.append(observed_vector.copy())
        self.mask_buffer.append(missing_mask.copy())
        
        # Maintain buffer size
        if len(self.data_buffer) > self.buffer_size:
            self.data_buffer.pop(0)
            self.mask_buffer.pop(0)
        
        # Create buffer matrix
        if len(self.data_buffer) > 0:
            buffer_data = np.array(self.data_buffer)  # shape: (buffer_size, N)
            
            # Apply missing mask
            for i, mask in enumerate(self.mask_buffer):
                buffer_data[i, mask] = np.nan
            
            # Update base imputer's data
            self.base_imputer.incomp_data = buffer_data
            
            # Run imputation on buffer
            try:
                self.base_imputer.impute()
                if hasattr(self.base_imputer, 'recov_data') and self.base_imputer.recov_data is not None:
                    # Get most recent imputations (last row of buffer)
                    self.current_imputations = self.base_imputer.recov_data[-1, :].copy()
                else:
                    # Fallback: use observed values where available
                    self.current_imputations = observed_vector.copy()
            except Exception as e:
                # If imputation fails, use observed values
                self.current_imputations = observed_vector.copy()
        else:
            self.current_imputations = observed_vector.copy()
    
    def get_current_imputations(self) -> np.ndarray:
        """Get current imputed values."""
        if self.current_imputations is None:
            # Return zeros if not initialized
            if self.N is not None:
                return np.zeros(self.N)
            return np.array([])
        return self.current_imputations
    
    def reset(self) -> None:
        """Reset buffer and state."""
        self.data_buffer = []
        self.mask_buffer = []
        self.current_imputations = None
        self.current_timestamp = 0


class StreamingEvaluator:
    """
    Main evaluator for streaming imputation algorithms.
    
    Orchestrates the streaming evaluation process, tracking metrics and results
    as data arrives timestamp-by-timestamp.
    
    Parameters
    ----------
    model : StreamingImputer
        The streaming-capable imputation model.
    ground_truth : np.ndarray
        Ground truth values (shape: T x N).
    missing_mask : np.ndarray
        Missing value mask (shape: T x N).
    run_smoothing : bool, optional
        Whether to run smoothing pass after streaming completes (default: True).
    verbose : bool, optional
        Whether to print progress messages (default: True).
    """
    
    def __init__(self, model: StreamingImputer, ground_truth: Optional[np.ndarray] = None,
                 missing_mask: Optional[np.ndarray] = None, run_smoothing: bool = True,
                 verbose: bool = True):
        self.model = model
        self.ground_truth = ground_truth
        self.missing_mask = missing_mask
        self.run_smoothing = run_smoothing
        self.verbose = verbose
        
        # For live sources, ground_truth and missing_mask may be None
        # We'll infer N from the first data point and create results dynamically
        if ground_truth is not None and missing_mask is not None:
            # Determine data shape: ImputeGap uses (N, T) format where N=series, T=timestamps
            # StreamingResults expects (T, N) format, so we need to transpose
            if ground_truth.shape[0] < ground_truth.shape[1]:
                # (N, T) format - transpose to (T, N) for StreamingResults
                N, T = ground_truth.shape
                ground_truth_TN = ground_truth.T  # (T, N)
                missing_mask_TN = missing_mask.T   # (T, N)
            else:
                # Already (T, N) format
                T, N = ground_truth.shape
                ground_truth_TN = ground_truth
                missing_mask_TN = missing_mask
            
            # Create results with (T, N) format
            self.results = StreamingResults(T, N, ground_truth_TN, missing_mask_TN)
            self.N = N
            self.T = T
        else:
            # Live source mode - results will be created dynamically
            self.results = None
            self.N = None
            self.T = None
    
    def evaluate(self, data_generator: Optional[StreamingDataGenerator] = None,
                 max_timestamps: Optional[int] = None) -> StreamingResults:
        """
        Run streaming evaluation.
        
        Parameters
        ----------
        data_generator : StreamingDataGenerator, optional
            Data generator. If None, creates one from ground_truth and missing_mask.
        max_timestamps : int, optional
            Maximum number of timestamps to process (useful for live sources).
            If None, processes all available data.
        
        Returns
        -------
        StreamingResults
            Evaluation results containing imputation history and metrics.
        """
        # Reset model state
        self.model.reset()
        
        # Create data generator if not provided
        if data_generator is None:
            if self.ground_truth is None or self.missing_mask is None:
                raise ValueError("Either data_generator or (ground_truth, missing_mask) must be provided")
            # Create data with missing values set to NaN
            data_with_nans = self.ground_truth.copy()
            data_with_nans[self.missing_mask] = np.nan
            data_generator = StreamingDataGenerator(data_with_nans, self.missing_mask)
        
        # For live sources, initialize results from first data point
        if self.results is None:
            # Get first data point to determine N
            try:
                first_vector, first_idx, first_mask = next(iter(data_generator))
                N = len(first_vector)
                # Create results with unknown T (will grow dynamically)
                # For now, use a large initial size
                T_init = max_timestamps if max_timestamps else 10000
                # Create dummy ground truth and mask (all NaN/False for live sources)
                dummy_gt = np.full((T_init, N), np.nan)
                dummy_mask = np.zeros((T_init, N), dtype=bool)
                self.results = StreamingResults(T_init, N, dummy_gt, dummy_mask)
                self.N = N
                # Reset generator to start
                data_generator.reset()
            except StopIteration:
                raise ValueError("Data generator is empty")
        
        # Process each timestamp
        timestamp_count = 0
        for observed_vector, timestamp_idx, missing_mask_vec in data_generator:
            # Check max_timestamps limit
            if max_timestamps is not None and timestamp_count >= max_timestamps:
                if self.verbose:
                    print(f"Reached max_timestamps limit ({max_timestamps})")
                break
            
            if self.verbose and timestamp_idx % 100 == 0:
                gen_len = len(data_generator) if hasattr(data_generator, '__len__') and data_generator.__len__() != float('inf') else '∞'
                print(f"Processing timestamp {timestamp_idx}/{gen_len}")
            
            # Measure latency
            start_time = time.time()
            
            # Process timestamp
            self.model.process_timestamp(observed_vector, timestamp_idx, missing_mask_vec)
            
            # Get current imputations
            imputations = self.model.get_current_imputations()
            
            # Record latency
            latency = time.time() - start_time
            
            # Ensure results array is large enough
            if timestamp_idx >= self.results.T:
                # Expand results arrays
                old_T = self.results.T
                new_T = int(old_T * 1.5)  # Grow by 50%
                # Expand arrays
                self.results.online_imputations = np.resize(self.results.online_imputations, (new_T, self.N))
                self.results.latency = np.resize(self.results.latency, new_T)
                self.results.online_rmse = np.resize(self.results.online_rmse, new_T)
                self.results.online_mae = np.resize(self.results.online_mae, new_T)
                self.results.ground_truth = np.resize(self.results.ground_truth, (new_T, self.N))
                self.results.missing_mask = np.resize(self.results.missing_mask, (new_T, self.N))
                self.results.T = new_T
            
            # Update results (for live sources, ground_truth is NaN, so metrics won't be computed)
            self.results.update_online(timestamp_idx, imputations, latency)
            timestamp_count += 1
        
        # Trim results to actual size
        if timestamp_count < self.results.T:
            self.results.online_imputations = self.results.online_imputations[:timestamp_count, :]
            self.results.latency = self.results.latency[:timestamp_count]
            self.results.online_rmse = self.results.online_rmse[:timestamp_count]
            self.results.online_mae = self.results.online_mae[:timestamp_count]
            self.results.ground_truth = self.results.ground_truth[:timestamp_count, :]
            self.results.missing_mask = self.results.missing_mask[:timestamp_count, :]
            self.results.T = timestamp_count
        
        # Run smoothing if requested (only for finite streams)
        if self.run_smoothing and max_timestamps is not None:
            if self.verbose:
                print("Running smoothing pass...")
            
            try:
                self.model.smooth()
                
                # Get smoothed imputations (may need to reconstruct full sequence)
                # For now, we'll use the final online imputations
                # Subclasses should override get_smoothed_imputations() if available
                if hasattr(self.model, 'get_smoothed_imputations'):
                    smoothed = self.model.get_smoothed_imputations()
                    self.results.set_smoothed(smoothed)
            except Exception as e:
                if self.verbose:
                    print(f"Warning: Smoothing failed: {e}")
        
        if self.verbose:
            print("Streaming evaluation complete.")
        
        return self.results

