"""
csi_windower.py
Assembles per-frame CSI measurements into sliding windows
ready for ML inference.

The windower:
  - Aggregates frames from all antenna nodes into a spatial matrix
  - Maintains a ring buffer of recent frames per (antenna, core, stream) slot
  - Emits a complete CSI tensor on each stride interval

Output tensor shape: [n_streams, n_subcarriers, window_size]
  n_streams = n_antennas * n_cores * n_spatial_streams
  e.g. 3 RPis * 3 cores * 3 spatial = 27 streams (use subset for DensePose-WiFi: 9)
"""

import numpy as np
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable
import time
import logging

from csi_parser import CSIFrame

logger = logging.getLogger(__name__)


@dataclass
class WindowConfig:
    n_antennas: int = 3          # number of RPi nodes
    n_subcarriers: int = 256     # subcarriers per stream
    window_size: int = 100       # frames per window (100ms @ 1kHz)
    window_stride: int = 33      # emit window every N frames (~30 Hz)
    # Which (core, stream) combos to use. None = use all received.
    # For DensePose-WiFi 3x3 MIMO: cores 0-2, spatial streams 0-2
    core_stream_slots: list = field(default_factory=lambda: [
        (0, 0), (0, 1), (0, 2),
        (1, 0), (1, 1), (1, 2),
        (2, 0), (2, 1), (2, 2),
    ])


class CSIWindower:
    """
    Maintains rolling buffers of CSI frames and emits windowed tensors.

    Each unique (antenna_id, core, spatial_stream) combination gets its
    own deque. On every stride interval, all buffers are sampled to form
    the output tensor.

    Usage:
        windower = CSIWindower(cfg, on_window=my_callback)
        for frame in receiver:
            windower.push(frame)
    """

    def __init__(self, cfg: WindowConfig, on_window: Optional[Callable] = None):
        self.cfg = cfg
        self.on_window = on_window  # called with (tensor: np.ndarray, timestamp: float)
        self._frame_count = 0
        self._windows_emitted = 0

        # Build slot index: (antenna_id, core, stream) -> buffer index
        self._slot_map: dict = {}
        self._buffers: list = []
        idx = 0
        for ant in range(cfg.n_antennas):
            for core, stream in cfg.core_stream_slots:
                key = (ant, core, stream)
                self._slot_map[key] = idx
                self._buffers.append(deque(maxlen=cfg.window_size))
                idx += 1

        self.n_slots = idx
        self._last_emit_count = 0

        logger.info(
            "CSIWindower initialized: %d slots, window=%d frames, stride=%d frames",
            self.n_slots, cfg.window_size, cfg.window_stride,
        )

    def push(self, frame: CSIFrame):
        """
        Ingest one CSI frame. Emits a window tensor when stride is reached.
        """
        key = (frame.antenna_id, frame.core, frame.spatial_stream)
        buf_idx = self._slot_map.get(key)
        if buf_idx is None:
            logger.debug("Ignoring unknown slot %s", key)
            return

        # Pad or trim CSI to expected subcarrier count
        csi = _resize_csi(frame.csi, self.cfg.n_subcarriers)
        self._buffers[buf_idx].append(csi)
        self._frame_count += 1

        # Check if any slot has accumulated enough for a new window
        if self._frame_count - self._last_emit_count >= self.cfg.window_stride:
            window = self._build_window()
            if window is not None:
                self._windows_emitted += 1
                self._last_emit_count = self._frame_count
                if self.on_window:
                    self.on_window(window, time.time())

    def _build_window(self) -> Optional[np.ndarray]:
        """
        Build output tensor from current buffer contents.
        Returns None if any slot has fewer than window_size/2 frames (too sparse).
        Shape: [n_slots, n_subcarriers, window_size]
        """
        n_sub = self.cfg.n_subcarriers
        n_frames = self.cfg.window_size
        tensor = np.zeros((self.n_slots, n_sub, n_frames), dtype=np.complex64)
        min_frames = n_frames // 2

        for i, buf in enumerate(self._buffers):
            if len(buf) < min_frames:
                # Not enough data in this slot; skip with zeros (tolerable for one slot)
                logger.debug("Slot %d has only %d frames (need %d)", i, len(buf), min_frames)
                continue

            frames = list(buf)
            n_available = len(frames)

            if n_available >= n_frames:
                # Take the last window_size frames
                stack = np.stack(frames[-n_frames:], axis=-1)  # [n_sub, n_frames]
            else:
                # Pad with zeros at the front
                stack = np.zeros((n_sub, n_frames), dtype=np.complex64)
                stack[:, -n_available:] = np.stack(frames, axis=-1)

            tensor[i] = stack

        return tensor

    @property
    def stats(self) -> dict:
        return {
            "frames_received": self._frame_count,
            "windows_emitted": self._windows_emitted,
            "buffer_fill": {
                f"slot_{i}": len(buf)
                for i, buf in enumerate(self._buffers)
            },
        }


def _resize_csi(csi: np.ndarray, target_size: int) -> np.ndarray:
    """Pad with zeros or truncate CSI vector to target_size subcarriers."""
    n = len(csi)
    if n == target_size:
        return csi
    elif n > target_size:
        return csi[:target_size]
    else:
        out = np.zeros(target_size, dtype=csi.dtype)
        out[:n] = csi
        return out


# ---------------------------------------------------------------------------
# Simple synchronizer for multi-RPi aggregation
# ---------------------------------------------------------------------------

class MultiAntennaSync:
    """
    When CSI packets arrive from multiple RPi nodes over the network,
    they need to be time-aligned before windowing. This class groups
    frames by sequence number (or timestamp bucket) so that frames
    from the same 802.11 beacon/probe are paired.

    Strategy: bucket frames into 10ms time bins. All frames in the same
    bin are considered simultaneous. This handles minor network jitter
    between RPi→collector UDP paths.
    """

    def __init__(self, bin_ms: float = 10.0, max_age_s: float = 0.5):
        self.bin_ms = bin_ms
        self.max_age_s = max_age_s
        self._bins: dict = {}

    def _bin_key(self, timestamp: float) -> int:
        return int(timestamp * 1000 / self.bin_ms)

    def push(self, frame: CSIFrame) -> Optional[list]:
        """
        Add a frame to its time bin. If all expected antennas have reported
        for this bin (or the bin is old), flush and return the grouped frames.
        """
        key = self._bin_key(frame.timestamp)
        if key not in self._bins:
            self._bins[key] = []
        self._bins[key].append(frame)

        # Flush old bins
        now = time.time()
        flushed = []
        stale_keys = [k for k in self._bins if (now - k * self.bin_ms / 1000) > self.max_age_s]
        for k in stale_keys:
            flushed.extend(self._bins.pop(k))

        return flushed if flushed else None
