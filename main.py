"""
main.py
xray-specs CSI Pipeline — top-level entry point.

Wires together:
  CSIReceiver → CSIWindower → (preprocessing) → StreamOrchestrator → Quest 2

Usage:
    # Live capture from RPi array (requires nexmon_csi on RPis):
    python3 main.py --mode live

    # Offline: replay a nexmon pcap file:
    python3 main.py --mode pcap --pcap /path/to/capture.pcap

    # Demo: generate synthetic CSI to test the full pipeline locally:
    python3 main.py --mode demo

    # Options:
    python3 main.py --help
"""

import asyncio
import argparse
import logging
import sys
import threading
import time
import numpy as np
from pathlib import Path

import yaml

# Internal modules
sys.path.insert(0, str(Path(__file__).parent / "processing"))
sys.path.insert(0, str(Path(__file__).parent / "streaming"))

from csi_parser import CSIReceiver, PcapCSIReader, CSIFrame
from csi_filter import PreprocessConfig, preprocess_window
from csi_windower import CSIWindower, WindowConfig
from csi_streamer import PoseStreamServer, PoseInference, StreamOrchestrator

CONFIG_PATH = Path(__file__).parent / "config" / "config.yaml"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def setup_logging(level: str):
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Demo mode: synthetic CSI generator
# ---------------------------------------------------------------------------

def generate_synthetic_csi(windower: CSIWindower, n_antennas: int, n_subcarriers: int):
    """
    Push synthetic CSI frames into the windower to test the pipeline
    without real hardware. Simulates a person walking past.
    """
    logger = logging.getLogger("synthetic")
    frame_count = 0
    t0 = time.time()

    logger.info("Generating synthetic CSI (press Ctrl+C to stop)...")

    while True:
        t = time.time() - t0
        # Simulate Doppler shift from walking: ~1 Hz oscillation on several subcarriers
        for ant_id in range(n_antennas):
            for core in range(3):
                for stream in range(3):
                    csi = _make_synthetic_frame(t, ant_id, core, stream, n_subcarriers)
                    frame = CSIFrame(
                        timestamp=time.time(),
                        rssi=-65,
                        source_mac="aa:bb:cc:dd:ee:ff",
                        sequence_num=frame_count,
                        core=core,
                        spatial_stream=stream,
                        channel=6,
                        bandwidth=20,
                        num_subcarriers=n_subcarriers,
                        csi=csi,
                        antenna_id=ant_id,
                    )
                    windower.push(frame)

        frame_count += 1
        time.sleep(1.0 / 1000.0)   # 1 kHz


def _make_synthetic_frame(t, ant, core, stream, n_sub):
    """Generate one synthetic CSI vector with Doppler-like variation."""
    k = np.arange(n_sub)
    # Base path loss profile
    amplitude = 100.0 * np.exp(-k / (n_sub * 0.3))
    # Add Doppler sinusoid that varies by antenna (simulates multi-path)
    freq = 1.0 + 0.3 * ant + 0.1 * core
    doppler = 20.0 * np.sin(2 * np.pi * freq * t + stream * np.pi / 3)
    amplitude = amplitude + doppler * np.exp(-((k - n_sub // 2) ** 2) / (n_sub ** 2 * 0.05))
    amplitude = np.clip(amplitude, 0, None)
    phase = 2 * np.pi * k / n_sub + 0.1 * ant
    return (amplitude * np.exp(1j * phase)).astype(np.complex64)


# ---------------------------------------------------------------------------
# Live capture mode
# ---------------------------------------------------------------------------

def run_live_capture(windower: CSIWindower, cfg: dict):
    logger = logging.getLogger("live_capture")
    antenna_hosts = cfg["antennas"]["hosts"]
    antenna_ip_map = {ip: i for i, ip in enumerate(antenna_hosts)}
    udp_port = cfg["capture"]["stream_port"]

    receiver = CSIReceiver(port=udp_port, antenna_ip_map=antenna_ip_map)
    logger.info("Live capture: listening on UDP port %d", udp_port)
    logger.info("Expected antenna IPs: %s", antenna_hosts)

    for frame in receiver:
        windower.push(frame)


# ---------------------------------------------------------------------------
# PCAP replay mode
# ---------------------------------------------------------------------------

def run_pcap_replay(windower: CSIWindower, pcap_path: str):
    logger = logging.getLogger("pcap_replay")
    logger.info("Replaying: %s", pcap_path)
    reader = PcapCSIReader(pcap_path, antenna_id=0)
    for frame in reader.frames():
        windower.push(frame)
        time.sleep(0.001)   # replay at 1kHz


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def async_main(args):
    cfg = load_config()
    setup_logging(cfg["logging"]["level"])
    logger = logging.getLogger("main")

    pre_cfg = PreprocessConfig(
        phase_sanitize=cfg["preprocessing"]["phase_sanitize"],
        hampel_window=cfg["preprocessing"]["hampel_window"],
        hampel_threshold=cfg["preprocessing"]["hampel_threshold"],
        lowpass_cutoff=cfg["preprocessing"]["lowpass_cutoff"],
        sample_rate=cfg["preprocessing"]["sample_rate"],
    )

    win_cfg = WindowConfig(
        n_antennas=cfg["antennas"]["count"],
        n_subcarriers=cfg["preprocessing"]["subcarriers"],
        window_size=cfg["preprocessing"]["window_size"],
        window_stride=cfg["preprocessing"]["window_stride"],
    )

    # WebSocket server + inference
    server = PoseStreamServer(
        host=cfg["streaming"]["host"],
        port=cfg["streaming"]["port"],
    )
    inference = PoseInference(config=cfg.get("inference", {}))
    orchestrator = StreamOrchestrator(server, inference)

    def on_window(csi_window: np.ndarray, timestamp: float):
        """Called from capture thread when a new CSI window is ready."""
        try:
            processed = preprocess_window(csi_window, pre_cfg)
            orchestrator.enqueue_window(processed, timestamp)
        except Exception as e:
            logger.error("Preprocessing error: %s", e, exc_info=True)

    windower = CSIWindower(win_cfg, on_window=on_window)

    # Start WebSocket server
    await server.start()
    logger.info("=== xray-specs pipeline running ===")
    logger.info("Mode       : %s", args.mode)
    logger.info("Stream URL : ws://%s:%d", cfg["streaming"]["host"], cfg["streaming"]["port"])
    logger.info("Connect your Quest 2 Unity app to the stream URL above.")

    # Start capture in background thread
    if args.mode == "demo":
        capture_fn = lambda: generate_synthetic_csi(
            windower, win_cfg.n_antennas, win_cfg.n_subcarriers
        )
    elif args.mode == "live":
        capture_fn = lambda: run_live_capture(windower, cfg)
    elif args.mode == "pcap":
        pcap = args.pcap or "/tmp/csi_capture.pcap"
        capture_fn = lambda: run_pcap_replay(windower, pcap)
    else:
        logger.error("Unknown mode: %s", args.mode)
        return

    capture_thread = threading.Thread(target=capture_fn, daemon=True, name="capture")
    capture_thread.start()

    # Run orchestrator (async inference + streaming loop)
    try:
        await orchestrator.run()
    except KeyboardInterrupt:
        pass
    finally:
        await orchestrator.stop()
        await server.stop()
        logger.info("Pipeline stopped.")


def main():
    parser = argparse.ArgumentParser(description="xray-specs CSI capture pipeline")
    parser.add_argument(
        "--mode",
        choices=["demo", "live", "pcap"],
        default="demo",
        help="demo: synthetic CSI | live: real nexmon RPi | pcap: replay file",
    )
    parser.add_argument("--pcap", type=str, help="Path to pcap file (--mode pcap)")
    args = parser.parse_args()

    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
