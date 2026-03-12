"""
test_pipeline.py
Unit tests for the CSI processing pipeline.
Run: python3 -m pytest tests/ -v
"""

import numpy as np
import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "processing"))
sys.path.insert(0, str(Path(__file__).parent.parent / "streaming"))

from csi_filter import (
    sanitize_phase,
    hampel_filter_frame,
    hampel_filter_csi,
    lowpass_filter_csi,
    normalize_amplitude,
    preprocess_window,
    PreprocessConfig,
)
from csi_windower import CSIWindower, WindowConfig, _resize_csi
from csi_parser import CSIFrame, parse_nexmon_packet
from csi_streamer import PoseFrame, PersonPose, JOINT_NAMES, PoseInference


# ---------------------------------------------------------------------------
# csi_filter tests
# ---------------------------------------------------------------------------

class TestPhaseFilter:
    def test_output_shape_preserved(self):
        csi = np.random.randn(9, 256).astype(np.float32) + 1j * np.random.randn(9, 256).astype(np.float32)
        out = sanitize_phase(csi)
        assert out.shape == csi.shape

    def test_1d_input(self):
        csi = np.random.randn(256) + 1j * np.random.randn(256)
        out = sanitize_phase(csi)
        assert out.shape == (256,)

    def test_linear_phase_removed(self):
        # Create signal with pure linear phase ramp
        k = np.arange(256, dtype=np.float32)
        linear_phase = 0.05 * k + 0.3
        csi = np.exp(1j * linear_phase)
        out = sanitize_phase(csi)
        # After removing linear trend, residual phase should be nearly flat
        residual = np.std(np.unwrap(np.angle(out)))
        assert residual < 0.1, f"Residual phase std too high: {residual}"


class TestHampelFilter:
    def test_spike_removal(self):
        series = np.ones(100, dtype=np.float32)
        series[50] = 100.0   # spike
        out = hampel_filter_frame(series, window=5, sigma=3.0)
        assert abs(out[50] - 1.0) < 1.0, "Spike should be replaced with median ~1.0"

    def test_preserves_clean_signal(self):
        series = np.sin(np.linspace(0, 2 * np.pi, 100)).astype(np.float32)
        out = hampel_filter_frame(series, window=5, sigma=3.0)
        assert np.allclose(out, series, atol=0.05), "Clean signal should be mostly unchanged"

    def test_csi_shape_preserved(self):
        csi = np.random.randn(9, 256, 100).astype(np.float32) + 1j * np.random.randn(9, 256, 100).astype(np.float32)
        out = hampel_filter_csi(csi, window=5, sigma=3.0)
        assert out.shape == csi.shape


class TestLowpassFilter:
    def test_attenuates_high_frequency(self):
        # 9 streams, 64 subcarriers, 200 frames at 1000 Hz sample rate
        t = np.linspace(0, 0.2, 200, dtype=np.float32)
        # 200 Hz signal (well above 50 Hz cutoff) on amplitude
        amp = 1.0 + 0.5 * np.sin(2 * np.pi * 200 * t)
        csi = amp[np.newaxis, np.newaxis, :] * np.ones((9, 64, 1)) * np.exp(1j * 0.0)
        out = lowpass_filter_csi(csi, cutoff_hz=50.0, sample_rate_hz=1000.0)
        # Amplitude should be flattened (close to DC component 1.0)
        out_amp = np.abs(out[0, 0, 50:150])
        assert out_amp.std() < 0.15, f"High-freq not attenuated: std={out_amp.std():.3f}"

    def test_output_shape(self):
        csi = np.random.randn(9, 256, 100).astype(np.complex64)
        out = lowpass_filter_csi(csi, 50.0, 1000.0)
        assert out.shape == csi.shape


class TestNormalize:
    def test_unit_scale(self):
        csi = (np.random.randn(3, 256, 100) * 500).astype(np.complex64)
        out = normalize_amplitude(csi)
        # Amplitude std for each stream should be ~1
        for s in range(3):
            std = np.abs(out[s]).std()
            assert 0.1 < std < 10.0, f"Stream {s} std out of range: {std}"

    def test_zero_input_safe(self):
        csi = np.zeros((3, 64, 50), dtype=np.complex64)
        out = normalize_amplitude(csi)
        assert not np.any(np.isnan(out)), "NaN in output for zero input"


class TestPreprocessPipeline:
    def test_full_pipeline_shape(self):
        cfg = PreprocessConfig()
        csi = (np.random.randn(9, 256, 100) + 1j * np.random.randn(9, 256, 100)).astype(np.complex64)
        out = preprocess_window(csi.copy(), cfg)
        assert out.shape == (9, 256, 100)

    def test_no_nans(self):
        cfg = PreprocessConfig()
        csi = (np.random.randn(9, 256, 100) + 1j * np.random.randn(9, 256, 100)).astype(np.complex64)
        out = preprocess_window(csi.copy(), cfg)
        assert not np.any(np.isnan(np.abs(out)))


# ---------------------------------------------------------------------------
# csi_windower tests
# ---------------------------------------------------------------------------

class TestCSIWindower:
    def _make_frame(self, ant=0, core=0, stream=0, n_sub=256) -> CSIFrame:
        import time
        return CSIFrame(
            timestamp=time.time(),
            rssi=-60,
            source_mac="aa:bb:cc:dd:ee:ff",
            sequence_num=0,
            core=core,
            spatial_stream=stream,
            channel=6,
            bandwidth=20,
            num_subcarriers=n_sub,
            csi=np.random.randn(n_sub).astype(np.complex64),
            antenna_id=ant,
        )

    def test_window_emitted_on_stride(self):
        emitted = []
        cfg = WindowConfig(n_antennas=1, n_subcarriers=64, window_size=20, window_stride=10)
        windower = CSIWindower(cfg, on_window=lambda w, t: emitted.append(w))

        # Push enough frames from one slot to trigger emit
        for _ in range(30):
            windower.push(self._make_frame(ant=0, core=0, stream=0, n_sub=64))

        assert len(emitted) >= 1, "Expected at least one window emitted"

    def test_window_shape(self):
        emitted = []
        cfg = WindowConfig(n_antennas=1, n_subcarriers=64, window_size=20, window_stride=10)
        windower = CSIWindower(cfg, on_window=lambda w, t: emitted.append(w))

        for _ in range(50):
            windower.push(self._make_frame(ant=0, core=0, stream=0, n_sub=64))

        assert emitted[0].shape == (9, 64, 20)  # 9 slots (1 ant * 3 core * 3 stream)

    def test_resize_csi(self):
        arr = np.ones(100, dtype=np.complex64)
        assert _resize_csi(arr, 256).shape == (256,)
        assert _resize_csi(arr, 50).shape == (50,)
        assert _resize_csi(arr, 100).shape == (100,)


# ---------------------------------------------------------------------------
# csi_parser tests
# ---------------------------------------------------------------------------

class TestPacketParser:
    def _make_packet(self, n_sub=64) -> bytes:
        import struct
        magic = 0x1111
        rssi = -65
        fc = 0x08
        streams = 0x03
        mac = bytes([0xAA, 0xBB, 0xCC, 0xDD, 0xEE, 0xFF])
        seq = 42
        core_stream = (1 << 4) | 0   # core=0, stream=1
        channel = 6
        bandwidth = 20
        header = struct.pack("<H b b B B 6s H H H B B",
                             magic, rssi, 0, fc, streams,
                             mac, seq, core_stream, channel, bandwidth, n_sub)
        # CSI data: n_sub pairs of int16
        csi_data = np.zeros(n_sub * 2, dtype=np.int16)
        csi_data[::2] = 10   # real
        csi_data[1::2] = 5   # imag
        return header + csi_data.tobytes()

    def test_valid_packet(self):
        data = self._make_packet(64)
        frame = parse_nexmon_packet(data, antenna_id=0)
        assert frame is not None
        assert frame.num_subcarriers == 64
        assert len(frame.csi) == 64
        assert frame.core == 0
        assert frame.spatial_stream == 1

    def test_bad_magic(self):
        data = b"\x00\x00" + b"\x00" * 50
        frame = parse_nexmon_packet(data)
        assert frame is None

    def test_short_packet(self):
        frame = parse_nexmon_packet(b"\x11\x11\x00\x00")
        assert frame is None


# ---------------------------------------------------------------------------
# csi_streamer tests
# ---------------------------------------------------------------------------

class TestPoseFrame:
    def test_serialization(self):
        pf = PoseFrame()
        pf.frame_id = 1
        p = PersonPose(person_id=0)
        p.confidence = 0.9
        p.joints = [[float(i), float(i), float(i)] for i in range(len(JOINT_NAMES))]
        p.bounding_box = {"x": 1.0, "y": 0.0, "z": 2.0, "w": 0.6, "h": 1.8}
        pf.persons = [p]
        d = pf.to_dict()
        assert d["type"] == "pose_frame"
        assert "head" in d["persons"][0]["joints"]
        assert len(d["persons"][0]["joints"]) == len(JOINT_NAMES)

    def test_stub_inference_runs(self):
        inf = PoseInference()
        csi = (np.random.randn(9, 256, 100) + 1j * np.random.randn(9, 256, 100)).astype(np.complex64)
        pf = inf.infer(csi)
        assert len(pf.persons) == 1
        assert pf.frame_id == 1
