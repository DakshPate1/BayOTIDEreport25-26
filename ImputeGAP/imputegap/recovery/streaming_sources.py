"""
Streaming Data Source Connectors

This module provides connectors for various live data sources (APIs, WebSockets, etc.)
that can be used with the streaming imputation evaluation framework.

Users can simply provide a source URL/endpoint, and the system will automatically
connect and fetch data in real-time.
"""

import time
import json
import numpy as np
from typing import Optional, Dict, Any, Callable, Tuple
from abc import ABC, abstractmethod
import warnings

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    warnings.warn("requests library not available. HTTP/REST API sources will not work.")

try:
    import websockets
    WEBSOCKETS_AVAILABLE = True
except ImportError:
    WEBSOCKETS_AVAILABLE = False
    warnings.warn("websockets library not available. WebSocket sources will not work.")


class StreamingDataSource(ABC):
    """
    Abstract base class for streaming data sources.
    
    All data sources must implement this interface to work with the streaming
    evaluation framework.
    """
    
    @abstractmethod
    def connect(self) -> None:
        """Establish connection to data source."""
        pass
    
    @abstractmethod
    def fetch_next(self) -> Tuple[np.ndarray, int, np.ndarray]:
        """
        Fetch next timestamp of data.
        
        Returns
        -------
        tuple
            (observed_vector, timestamp_idx, missing_mask)
            - observed_vector: np.ndarray (N,) with NaN for missing values
            - timestamp_idx: int, current timestamp index
            - missing_mask: np.ndarray (N,) boolean mask
        """
        pass
    
    @abstractmethod
    def disconnect(self) -> None:
        """Close connection to data source."""
        pass
    
    @property
    @abstractmethod
    def N(self) -> int:
        """Number of series/dimensions."""
        pass


class RESTAPISource(StreamingDataSource):
    """
    Connector for REST API data sources.
    
    Automatically fetches data from HTTP/REST endpoints. Supports polling
    at regular intervals or on-demand fetching.
    
    Parameters
    ----------
    url : str
        API endpoint URL
    headers : dict, optional
        HTTP headers (e.g., for authentication)
    params : dict, optional
        Query parameters
    poll_interval : float, optional
        Seconds between API calls (default: 1.0)
    data_parser : callable, optional
        Custom function to parse API response. Should return (values, missing_mask).
        If None, uses default JSON parser.
    N : int, optional
        Number of series. If None, inferred from first response.
    """
    
    def __init__(self, url: str, headers: Optional[Dict[str, str]] = None,
                 params: Optional[Dict[str, Any]] = None,
                 poll_interval: float = 1.0,
                 data_parser: Optional[Callable] = None,
                 N: Optional[int] = None):
        if not REQUESTS_AVAILABLE:
            raise ImportError("requests library required for REST API sources. Install with: pip install requests")
        
        self.url = url
        self.headers = headers or {}
        self.params = params or {}
        self.poll_interval = poll_interval
        self.data_parser = data_parser or self._default_parser
        self._N = N
        
        self.current_idx = 0
        self.connected = False
        self.session = None
    
    def _default_parser(self, response_data: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """
        Default parser for API responses.
        
        Expected JSON format:
        {
            "values": [val1, val2, ..., valN],
            "missing": [bool1, bool2, ..., boolN],
            "timestamp": optional
        }
        """
        if isinstance(response_data, str):
            response_data = json.loads(response_data)
        
        values = response_data.get('values', response_data.get('data', []))
        missing = response_data.get('missing', response_data.get('missing_mask', []))
        
        # If missing not provided, infer from None/NaN values
        if not missing:
            missing = [v is None or (isinstance(v, float) and np.isnan(v)) for v in values]
        
        observed_vector = np.array([float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan 
                                   for v in values])
        missing_mask = np.array(missing, dtype=bool)
        
        return observed_vector, missing_mask
    
    def connect(self) -> None:
        """Establish HTTP session."""
        self.session = requests.Session()
        if self.headers:
            self.session.headers.update(self.headers)
        self.connected = True
    
    def fetch_next(self) -> Tuple[np.ndarray, int, np.ndarray]:
        """Fetch next data point from API."""
        if not self.connected:
            self.connect()
        
        # Poll API
        response = self.session.get(self.url, params=self.params)
        
        # Handle rate limits gracefully
        if response.status_code == 429:
            raise ConnectionError(
                f"API rate limit reached (429 Too Many Requests). "
                f"Wait before retrying or increase poll_interval. "
                f"Response: {response.text[:200]}"
            )
        
        response.raise_for_status()
        
        # Parse response
        data = response.json() if response.headers.get('content-type', '').startswith('application/json') else response.text
        observed_vector, missing_mask = self.data_parser(data)
        
        # Infer N from first response if not set
        if self._N is None:
            self._N = len(observed_vector)
        elif len(observed_vector) != self._N:
            raise ValueError(f"Expected {self._N} series, got {len(observed_vector)}")
        
        # Wait for next poll
        if self.poll_interval > 0:
            time.sleep(self.poll_interval)
        
        idx = self.current_idx
        self.current_idx += 1
        
        return observed_vector, idx, missing_mask
    
    def disconnect(self) -> None:
        """Close HTTP session."""
        if self.session:
            self.session.close()
        self.connected = False
    
    @property
    def N(self) -> int:
        if self._N is None:
            raise ValueError("N not yet determined. Call fetch_next() first.")
        return self._N


class WebSocketSource(StreamingDataSource):
    """
    Connector for WebSocket data sources.
    
    Automatically connects to WebSocket endpoint and receives real-time data.
    
    Parameters
    ----------
    url : str
        WebSocket URL (ws:// or wss://)
    data_parser : callable, optional
        Custom function to parse WebSocket messages. Should return (values, missing_mask).
    N : int, optional
        Number of series. If None, inferred from first message.
    """
    
    def __init__(self, url: str, data_parser: Optional[Callable] = None,
                 N: Optional[int] = None):
        if not WEBSOCKETS_AVAILABLE:
            raise ImportError("websockets library required. Install with: pip install websockets")
        
        self.url = url
        self.data_parser = data_parser or self._default_parser
        self._N = N
        
        self.current_idx = 0
        self.websocket = None
        self.connected = False
    
    def _default_parser(self, message: str) -> Tuple[np.ndarray, np.ndarray]:
        """Default parser for WebSocket messages."""
        data = json.loads(message)
        values = data.get('values', data.get('data', []))
        missing = data.get('missing', data.get('missing_mask', []))
        
        if not missing:
            missing = [v is None or (isinstance(v, float) and np.isnan(v)) for v in values]
        
        observed_vector = np.array([float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan 
                                   for v in values])
        missing_mask = np.array(missing, dtype=bool)
        
        return observed_vector, missing_mask
    
    def connect(self) -> None:
        """Connect to WebSocket."""
        import asyncio
        self.loop = asyncio.get_event_loop()
        if self.loop.is_running():
            # If loop is already running, we need to use a different approach
            import nest_asyncio
            try:
                nest_asyncio.apply()
            except ImportError:
                raise RuntimeError("nest_asyncio required for WebSocket in Jupyter. Install with: pip install nest-asyncio")
        
        self.websocket = self.loop.run_until_complete(websockets.connect(self.url))
        self.connected = True
    
    def fetch_next(self) -> Tuple[np.ndarray, int, np.ndarray]:
        """Fetch next message from WebSocket."""
        if not self.connected:
            self.connect()
        
        import asyncio
        message = self.loop.run_until_complete(self.websocket.recv())
        observed_vector, missing_mask = self.data_parser(message)
        
        if self._N is None:
            self._N = len(observed_vector)
        elif len(observed_vector) != self._N:
            raise ValueError(f"Expected {self._N} series, got {len(observed_vector)}")
        
        idx = self.current_idx
        self.current_idx += 1
        
        return observed_vector, idx, missing_mask
    
    def disconnect(self) -> None:
        """Close WebSocket connection."""
        if self.websocket:
            import asyncio
            self.loop.run_until_complete(self.websocket.close())
        self.connected = False
    
    @property
    def N(self) -> int:
        if self._N is None:
            raise ValueError("N not yet determined. Call fetch_next() first.")
        return self._N


class FileStreamingSource(StreamingDataSource):
    """
    Connector for file-based streaming (simulates real-time from file).
    
    Reads file line-by-line, useful for testing or replaying recorded data.
    
    Parameters
    ----------
    file_path : str
        Path to file (CSV, JSON lines, etc.)
    file_format : str
        'csv', 'jsonl', or 'json'
    delay : float, optional
        Delay between reads in seconds (default: 0.0)
    N : int, optional
        Number of series. If None, inferred from first line.
    """
    
    def __init__(self, file_path: str, file_format: str = 'csv',
                 delay: float = 0.0, N: Optional[int] = None):
        self.file_path = file_path
        self.file_format = file_format.lower()
        self.delay = delay
        self._N = N
        
        self.current_idx = 0
        self.file_handle = None
        self.connected = False
    
    def connect(self) -> None:
        """Open file."""
        self.file_handle = open(self.file_path, 'r')
        if self.file_format == 'csv':
            import csv
            self.reader = csv.reader(self.file_handle)
            # Skip header if present
            try:
                first_line = next(self.reader)
                # Check if header (contains non-numeric values)
                try:
                    float(first_line[0])
                    # Not a header, reset
                    self.file_handle.seek(0)
                    self.reader = csv.reader(self.file_handle)
                except ValueError:
                    pass  # Was a header, continue
            except StopIteration:
                pass
        self.connected = True
    
    def fetch_next(self) -> Tuple[np.ndarray, int, np.ndarray]:
        """Read next line from file."""
        if not self.connected:
            self.connect()
        
        if self.delay > 0:
            time.sleep(self.delay)
        
        if self.file_format == 'csv':
            row = next(self.reader)
            
            # Try to parse CSV row with flexible format detection
            # Supported formats:
            # 1. [timestamp, val1, val2, ..., missing1, missing2, ...]
            # 2. [val1, val2, ..., missing1, missing2, ...]
            # 3. [val1, val2, ...] (no missing flags, all False)
            
            # Check if first column looks like a timestamp (integer or can be converted to int)
            has_timestamp = False
            start_idx = 0
            try:
                # Try to convert first column to int (timestamp)
                int(row[0])
                has_timestamp = True
                start_idx = 1
            except (ValueError, IndexError):
                pass
            
            # Remaining columns after timestamp (if any)
            data_cols = row[start_idx:]
            
            if len(data_cols) == 0:
                raise ValueError(f"Empty row after timestamp detection (row: {row})")
            
            # Try to detect if there are separate missing flag columns
            # Strategy: Check if second half of columns can be converted to 0/1 (boolean flags)
            # If not, assume all columns are values (no explicit missing flags)
            mid_point = len(data_cols) // 2
            values_part = data_cols[:mid_point]
            potential_missing_part = data_cols[mid_point:] if len(data_cols) > mid_point else []
            
            # Check if potential_missing_part contains boolean-like values (0, 1, or can be converted)
            has_explicit_missing = False
            if len(potential_missing_part) == len(values_part):
                try:
                    # Try to convert all to int, then check if they're 0 or 1
                    missing_as_ints = [int(float(x)) for x in potential_missing_part]
                    if all(m in [0, 1] for m in missing_as_ints):
                        has_explicit_missing = True
                except (ValueError, OverflowError):
                    pass
            
            if has_explicit_missing:
                # Format: [timestamp?, val1, val2, ..., missing1, missing2, ...]
                values = [float(x) for x in values_part]
                missing = [bool(int(float(x))) for x in potential_missing_part]
            else:
                # Format: [timestamp?, val1, val2, ...] (no explicit missing flags)
                # All columns are values, infer missing from NaN/None
                values = []
                missing = []
                for x in data_cols:
                    try:
                        val = float(x)
                        if np.isnan(val):
                            values.append(np.nan)
                            missing.append(True)
                        else:
                            values.append(val)
                            missing.append(False)
                    except (ValueError, TypeError):
                        # Can't convert to float - treat as missing
                        values.append(np.nan)
                        missing.append(True)
            
            observed_vector = np.array(values)
            missing_mask = np.array(missing, dtype=bool)
        
        elif self.file_format in ['jsonl', 'json']:
            line = next(self.file_handle)
            data = json.loads(line)
            values = data.get('values', data.get('data', []))
            missing = data.get('missing', data.get('missing_mask', []))
            if not missing:
                missing = [v is None or (isinstance(v, float) and np.isnan(v)) for v in values]
            observed_vector = np.array([float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else np.nan 
                                       for v in values])
            missing_mask = np.array(missing, dtype=bool)
        else:
            raise ValueError(f"Unsupported file format: {self.file_format}")
        
        if self._N is None:
            self._N = len(observed_vector)
        elif len(observed_vector) != self._N:
            raise ValueError(f"Expected {self._N} series, got {len(observed_vector)}")
        
        idx = self.current_idx
        self.current_idx += 1
        
        return observed_vector, idx, missing_mask
    
    def disconnect(self) -> None:
        """Close file."""
        if self.file_handle:
            self.file_handle.close()
        self.connected = False
    
    @property
    def N(self) -> int:
        if self._N is None:
            raise ValueError("N not yet determined. Call fetch_next() first.")
        return self._N


def create_streaming_source(source: str, source_type: Optional[str] = None,
                          **kwargs) -> StreamingDataSource:
    """
    Factory function to create streaming data source from URL/path.
    
    Automatically detects source type and creates appropriate connector.
    
    Parameters
    ----------
    source : str
        Source URL or file path
    source_type : str, optional
        Explicit type: 'rest', 'websocket', 'file', or 'auto' (default: 'auto')
    **kwargs
        Additional parameters for source connector
    
    Returns
    -------
    StreamingDataSource
        Configured data source connector
    
    Examples
    --------
    >>> # REST API
    >>> source = create_streaming_source("https://api.example.com/sensors")
    >>> 
    >>> # WebSocket
    >>> source = create_streaming_source("ws://sensors.example.com/stream")
    >>> 
    >>> # File
    >>> source = create_streaming_source("data.csv", source_type="file")
    """
    # Auto-detect type if not specified
    if source_type is None or source_type == 'auto':
        if source.startswith('http://') or source.startswith('https://'):
            source_type = 'rest'
        elif source.startswith('ws://') or source.startswith('wss://'):
            source_type = 'websocket'
        else:
            source_type = 'file'
    
    if source_type == 'rest':
        return RESTAPISource(source, **kwargs)
    elif source_type == 'websocket':
        return WebSocketSource(source, **kwargs)
    elif source_type == 'file':
        return FileStreamingSource(source, **kwargs)
    else:
        raise ValueError(f"Unknown source type: {source_type}")
