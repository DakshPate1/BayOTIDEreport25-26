

## Quick Reference: What Each File Does

### `streaming.py` (677 lines)

**What it does**: Core streaming infrastructure

- Defines `StreamingImputer` interface for streaming-capable models
- `StreamingDataGenerator`: gets data one timestamp at a time (static or live)
- `StreamingEvaluator`: Orchestrates streaming evaluation
- `StreamingResults`: Stores imputation history and metrics
- `StreamingWrapper`: Adapts batch models to streaming

**Key Features**:

- Dual-mode support (static datasets + live sources)
- Automatic format detection
- Dynamic results initialization for live sources

### `streaming_sources.py` (443 lines)

**What it does**: Live data source connectors

- `StreamingDataSource`: Abstract interface for all sources
- `RESTAPISource`: Connects to HTTP/REST APIs
- `WebSocketSource`: Connects to WebSocket streams
- `FileStreamingSource`: Reads files line-by-line (simulated real-time)
- `create_streaming_source()`: Auto-detects source type from URL

**Key Features**:

- Auto-detection of source type (REST/WebSocket/File)
- Custom data parsers for flexible formats
- CSV parser with timestamp detection (FIXED)
- Rate limit handling

### `streaming_plots.py` (343 lines)

**What it does**: Visualization utilities

- `plot_convergence()`: Shows how imputation converges over time
- `plot_latency()`: Visualizes processing time per timestamp
- `plot_error_evolution()`: Tracks RMSE/MAE over time
- `plot_multi_convergence()`: Side-by-side convergence plots
- `plot_streaming_summary()`: Comprehensive dashboard

### `BayOTIDE.py` (~810 lines, ~550 modified)

**What it does**: BayOTIDE streaming wrapper

- `BayOTIDEStreaming` class: Wraps BayOTIDE for streaming
- `_initialize_model()`: Sets up BayOTIDE with initial data
- `_initialize_U()`: Initializes loading matrix using SVD
- `process_timestamp()`: Processes one timestamp (with dynamic expansion)
- `get_current_imputations()`: Returns current imputed values
- `smooth()`: Runs smoothing pass
- **Dynamic Array Expansion** (NEW): Expands arrays when timestamps exceed initial size



### `model_BayOTIDE.py` (~650 lines, ~50 modified)

**What it does**: Core BayOTIDE model

- `get_current_imputations()`: Returns imputations for a timestamp (NEW)
- `process_timestamp_streaming()`: Processes one timestamp in streaming mode (NEW)
- `msg_approx_U()`: Enhanced with singular matrix handling (FIXED)



### `bayotide.py` (~100 lines, ~30 modified)

**What it does**: Entry point for BayOTIDE

- Added `streaming=True` parameter
- Returns `BayOTIDEStreaming` object when `streaming=True`
- Otherwise calls `recovBayOTIDE()` for batch processing

