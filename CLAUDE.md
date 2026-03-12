# xray-specs

## Project Overview
xray-specs is a WiFi CSI (Channel State Information) sensing pipeline that detects human body position through walls using commodity 802.11n/ac WiFi hardware and visualizes the result as an AR skeleton overlay on a Meta Quest 2 headset. The sensing is done by a distributed array of Raspberry Pi 4 nodes running nexmon_csi firmware. An edge PC runs signal preprocessing and ML inference. The Quest 2 displays a ghost skeleton over its passthrough camera using a Unity app that connects to the edge PC via WebSocket.

The core algorithm is based on the CMU "DensePose from WiFi" paper (arXiv:2301.00250). RuVector (ruvnet/ruvector) provides a self-learning vector database with GNN-based inference that adapts to each deployment environment without retraining.

## Tech Stack
- **Sensing hardware:** Raspberry Pi 4B × 3, nexmon_csi firmware (BCM43455c0), 802.11n AP
- **Edge processing:** Python 3.10+, numpy, scipy, websockets
- **ML inference:** ONNX Runtime, DensePose-from-WiFi model (to be integrated)
- **Adaptive retrieval:** RuVector (Rust) via REST API
- **AR display:** Meta Quest 2, Unity 2022 LTS, Meta XR SDK, OpenXR Passthrough API
- **Streaming:** WebSocket (JSON), ~30 Hz

## Project Structure
```
xray-specs/
├── capture/
│   ├── setup_nexmon.sh       # installs nexmon_csi firmware on each RPi 4
│   └── start_capture.sh      # starts live CSI capture, routes UDP to collector
├── config/
│   └── config.yaml           # all runtime params: channel, antennas, window, stream
├── inference/                # placeholder for ONNX model + RuVector client
├── processing/
│   ├── csi_parser.py         # parses nexmon UDP packets → CSIFrame objects
│   ├── csi_filter.py         # phase sanitize → Hampel filter → lowpass → normalize
│   ├── csi_windower.py       # ring buffers per slot, emits [n_streams, 256, 100] tensors
│   └── requirements.txt
├── streaming/
│   ├── csi_streamer.py       # async WebSocket server, broadcasts pose JSON to Quest 2
│   └── csi_receiver_test.py  # test client to validate stream without Quest hardware
├── tests/
│   └── test_pipeline.py      # unit tests for every processing stage
├── main.py                   # orchestrator: demo | live | pcap modes
├── xray-specs.md             # full architecture and design document
├── CLAUDE.md                 # this file
└── .gitignore
```

## Development Commands
```bash
# Run full pipeline with synthetic CSI data (no hardware needed):
python3 main.py --mode demo

# Replay a recorded nexmon pcap:
python3 main.py --mode pcap --pcap /tmp/csi_capture.pcap

# Live capture from RPi array (requires nexmon_csi on each RPi):
python3 main.py --mode live

# Validate stream without Quest hardware:
python3 streaming/csi_receiver_test.py 192.168.1.50 9001

# Run unit tests:
python3 -m pytest tests/ -v

# Install dependencies:
pip install numpy scipy websockets pyyaml matplotlib pytest
```

## Architecture Notes
- The Quest 2 cannot access its own WiFi CSI. It is the display only; sensing is external.
- Each RPi runs nexmon_csi on BCM43455c0 and streams UDP packets to the edge PC at 5500.
- The edge PC preprocesses CSI windows and runs inference, streaming pose JSON to Quest at 30 Hz.
- `PoseInference` in `csi_streamer.py` is currently a stub. Replace `_infer()` with the ONNX model.
- RuVector integration goes in `inference/` — it provides environment-adaptive GNN refinement.
- Antenna positions in `config/config.yaml` must be measured in your deployment room (in meters).
- Pipeline latency budget: CSI capture ~1ms + preprocessing ~10ms + inference ~2ms + Quest render ~11ms = ~24ms total.

## Conventions
- All CSI tensors use shape `[n_streams, n_subcarriers, n_frames]` complex64 throughout.
- Room coordinates: x (right), y (up from floor), z (depth from antenna baseline). Units: meters.
- WebSocket JSON schema is defined in `streaming/csi_streamer.py` docstring. Do not change it without updating the Unity client.
- Config values in `config.yaml` are the single source of truth — no hardcoded params in source files.
- Stub/placeholder code is marked with a comment: `# STUB: replace with ...`

## Git Workflow
- **Always** commit and push changes to the `main` branch after every meaningful change.
- Commits must be logical, focused chunks — one concern per commit. Do not bundle unrelated changes.
- Write imperative commit messages that explain what changed and why (e.g. "Add Hampel filter for impulse noise removal", "Fix phase sanitization for multi-antenna case").
- After every commit, run `git push origin main` to keep the remote in sync.
- Never leave uncommitted changes at the end of a session.
