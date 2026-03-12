# xray-specs — Architecture & Design Document

WiFi CSI sensing pipeline → Meta Quest 2 AR skeleton overlay.
See the CMU reference paper: "DensePose from WiFi" (arXiv:2301.00250).

---

## Concept

Standard 802.11n WiFi signals penetrate walls and reflect off human bodies. The receiver captures **Channel State Information (CSI)** — per-subcarrier complex amplitude and phase — at ~1 kHz. A person moving in a room causes characteristic multipath changes in the CSI matrix. Deep learning decodes that into 3D joint positions. Those positions are rendered as a ghost skeleton over the Meta Quest 2 passthrough camera, producing the effect of seeing through walls.

---

## Hardware Architecture

```
[802.11n AP]  ←────────────────── transmitter (standard router, no modification)
      │
      │  WiFi frames (probe requests / beacon responses)
      ↓
[3 × Raspberry Pi 4B]            antenna array (triangle formation, ~3m sides)
  nexmon_csi firmware             BCM43455c0 chip, 256 subcarriers @ 20 MHz
  BCM43455c0 (2×2 MIMO)          streams UDP packets to collector on port 5500
      │
      │  UDP (raw CSI packets, ~1 kHz per RPi)
      ↓
[Edge PC / Intel NUC]            collector + inference node
  Python pipeline                10–15W idle, GPU optional (CUDA or CPU ONNX)
      │
      │  WebSocket JSON (~30 Hz, pose skeleton)
      ↓
[Meta Quest 2]                   display only — no sensing capability
  Unity 2022 LTS app             passthrough + ghost skeleton AR overlay
  Meta XR SDK, OpenXR
```

### Antenna Array Layout (triangle formation)
Place RPis at corners of an equilateral triangle, ~3m sides, at consistent height (1.2m).
Measure positions precisely in meters from a fixed room origin (e.g., a corner of the room):

```
RPi-1: (0.0, 1.2, 0.0)   ← origin corner
RPi-2: (3.0, 1.2, 0.0)   ← 3m along wall
RPi-3: (1.5, 1.2, 3.0)   ← 3m into the room
```

Update `config/config.yaml → antennas.positions` to match your actual room measurements.

---

## Data Flow

```
nexmon UDP packet (one 802.11 frame CSI)
  └─ csi_parser.py: parse_nexmon_packet()
       → CSIFrame(timestamp, rssi, core, stream, antenna_id, csi[256])

CSIFrame stream from all 3 RPis
  └─ csi_windower.py: CSIWindower.push()
       ring buffer per (antenna, core, stream) slot — 9 slots total
       emits window tensor every 33 frames (stride → 30 Hz)
       → np.ndarray [9, 256, 100] complex64

CSI window tensor
  └─ csi_filter.py: preprocess_window()
       1. Phase sanitization: remove linear hardware clock drift per subcarrier
       2. Hampel filter: spike removal (5-frame sliding window, 3σ threshold)
       3. Lowpass filter: Butterworth 4th-order, 50 Hz cutoff (removes >50 Hz noise)
       4. Amplitude normalization: zero-mean, unit-variance per stream
       → np.ndarray [9, 256, 100] complex64 (clean)

Clean CSI window
  └─ PoseInference.infer()     ← STUB: replace with ONNX model + RuVector
       CNN encoder: [9, 256, 100] → 512-d embedding
       RuVector ANN search: find k nearest historical CSI signatures
       GNN message-passing: refine pose estimate from neighbor cluster
       Coordinate transform: WiFi-space → room-space meters
       Kalman filter: smooth joint positions across frames
       → PoseFrame(persons=[PersonPose(joints[15][x,y,z], confidence)])

PoseFrame
  └─ PoseStreamServer.broadcast()
       JSON serialization
       WebSocket push to all connected Quest 2 clients
       → {"type":"pose_frame","persons":[{"joints":{"head":[x,y,z],...}}]}

Quest 2 Unity app
  └─ WebSocket receiver
       Parse JSON → Vector3[] joint positions
       Render SkinnedMeshRenderer ghost skeleton at received positions
       Composite over OVRPassthroughLayer (real world camera feed)
```

---

## CSI Tensor Shape Convention

All tensors in the pipeline use the shape:

```
[n_streams, n_subcarriers, n_frames]
dtype: complex64
```

Where:
- `n_streams = 9` (3 RPi antennas × 3 MIMO spatial streams)
- `n_subcarriers = 256` (nexmon BCM43455c0 @ 20 MHz)
- `n_frames = 100` (100ms window at 1 kHz)

The DensePose-from-WiFi paper uses a 3×3 MIMO antenna pair configuration. Our 3-RPi array approximates this: each RPi provides one transmit-receive pair from the same AP transmitter.

---

## Signal Processing Detail

### Phase Sanitization
Raw nexmon CSI has a hardware clock offset between TX and RX that manifests as a linear phase ramp across subcarriers:
```
H_raw[k] = H_true[k] * exp(j * (2π * k * Δt / N + φ₀))
```
We fit and subtract the linear component using `np.polyfit(subcarrier_idx, unwrapped_phase, 1)`.

### Hampel Filter
Replaces outlier samples (sudden noise spikes that appear as amplitude spikes in 1-2 frames) with the local median. Window: 5 frames either side, threshold: 3× median absolute deviation. Runs per subcarrier across the time axis.

### Lowpass Filter
Butterworth 4th-order lowpass at 50 Hz cutoff (sampling at 1 kHz). Human body motion bandwidth is 0–20 Hz. Breathing is ~0.3 Hz. Removing >50 Hz eliminates electronic noise without affecting body motion signals. Applied to amplitude; phase is left after sanitization.

### Normalization
Per-stream zero-mean, unit-variance normalization of amplitude. Makes the CNN encoder input invariant to transmit power and path-loss differences between antenna positions.

---

## ML Inference (To Be Integrated)

### CNN Encoder (DensePose-WiFi)
The encoder from arXiv:2301.00250 accepts the amplitude heatmap `[9, 256, 100]` as input and produces:
- A 512-d latent embedding (for RuVector storage and retrieval)
- 2D/3D joint heatmaps (DensePose UV maps across 24 body surface regions)

Integration point: replace `PoseInference.infer()` in `streaming/csi_streamer.py`.
Model format: ONNX (convert from PyTorch checkpoint).

### RuVector Integration
RuVector (github.com/ruvnet/ruvector) provides environment-adaptive retrieval:

1. **Store:** after each labeled inference, insert `(embedding[512], metadata={joints, room_id, confidence})` into RuVector via REST API.
2. **Query:** for each new window, query RuVector for k=10 nearest neighbors.
3. **Refine:** RuVector's GNN message-passing over the HNSW neighborhood produces a refined pose estimate that specializes to the current room's multipath environment.
4. **Adapt:** as you move the array to a new room, insert 50–100 new samples and RuVector adapts automatically without retraining.

RuVector REST API: `http://localhost:7070` (configurable in `config.yaml`).

### Coordinate Transform
WiFi-space joint positions (relative to antenna array geometry) must be transformed to Quest 2 room-scale coordinates (SLAM world frame):

1. **Calibration phase:** place a known target at measured positions, record CSI + ground truth XYZ.
2. **Rigid transform:** compute rotation + translation mapping WiFi-space → room-space.
3. **Spatial anchor:** register the antenna coordinate origin as a Quest spatial anchor for persistent alignment across sessions.

---

## WebSocket Protocol

Connection: `ws://EDGE_PC_IP:9001`

### Server → Client: hello
```json
{
  "type": "hello",
  "version": "0.1.0",
  "joint_names": ["head","neck","left_shoulder","right_shoulder","left_elbow","right_elbow","left_wrist","right_wrist","spine","left_hip","right_hip","left_knee","right_knee","left_ankle","right_ankle"]
}
```

### Server → Client: pose_frame (~30 Hz)
```json
{
  "type": "pose_frame",
  "timestamp": 1709500000.123,
  "frame_id": 42,
  "persons": [
    {
      "id": 0,
      "confidence": 0.87,
      "joints": {
        "head":          [2.00, 1.75, 3.00],
        "neck":          [2.00, 1.55, 3.00],
        "left_shoulder": [1.80, 1.45, 3.00],
        "right_shoulder":[2.20, 1.45, 3.00],
        "left_elbow":    [1.70, 1.10, 3.00],
        "right_elbow":   [2.30, 1.10, 3.00],
        "left_wrist":    [1.72, 0.80, 3.00],
        "right_wrist":   [2.28, 0.80, 3.00],
        "spine":         [2.00, 1.10, 3.00],
        "left_hip":      [1.88, 0.55, 3.00],
        "right_hip":     [2.12, 0.55, 3.00],
        "left_knee":     [1.86, 0.28, 3.00],
        "right_knee":    [2.14, 0.28, 3.00],
        "left_ankle":    [1.86, 0.02, 3.00],
        "right_ankle":   [2.14, 0.02, 3.00]
      },
      "bounding_box": {"x": 2.0, "y": 0.0, "z": 3.0, "w": 0.6, "h": 1.8}
    }
  ],
  "csi_heatmap": null
}
```

All joint coordinates are in **meters, room-scale** (x=right, y=up from floor, z=depth).

### Client → Server: ping
```json
{"type": "ping"}
```
Server replies `{"type": "pong", "timestamp": ...}`.

---

## Quest 2 Unity App (To Be Built)

Key components:

1. **WebSocket client** — receive pose_frame JSON at 30 Hz. Use NativeWebSocket or best-practices package.
2. **OVRPassthroughLayer** — enable Mixed Reality passthrough (real world background). Set to `OVRPassthroughLayer.ProjectionSurface.Reconstruction` if available; otherwise use `Underlay`.
3. **Ghost skeleton renderer** — instantiate a `SkinnedMeshRenderer` humanoid rig. Each frame, set bone transforms from received joint positions. Apply Kalman or exponential smoothing on the Unity side for AR stability.
4. **Confidence-weighted opacity** — map `confidence` (0–1) to material alpha. Skeleton fades in when detection is strong, ghosts out when uncertain.
5. **Spatial anchor calibration** — on first run, let the user point at the known antenna origin and place a spatial anchor. All subsequent joint positions are offset from this anchor.
6. **Debug overlay** — optional: render a minimap showing antenna positions and detected persons from above.

---

## Latency Budget

| Stage | Target |
|---|---|
| nexmon CSI capture → UDP packet | ~1ms |
| Network: RPi → edge PC (LAN) | ~1ms |
| CSIKit parse + window fill | ~2ms |
| Preprocessing (filter + normalize) | ~5ms |
| CNN encoder inference (CPU ONNX) | ~8ms |
| RuVector GNN query | ~2ms |
| WebSocket serialization + send | ~1ms |
| Quest 2 render pipeline @ 90 Hz | ~11ms |
| **Total** | **~31ms** |

GPU-accelerated ONNX inference drops the encoder stage to ~2ms, bringing total to ~25ms — within comfortable AR tolerance.

---

## Known Limitations

1. **Depth resolution** — 20 MHz WiFi bandwidth gives ~7.5m range ambiguity. DensePose-WiFi learns depth from training priors, not true range measurement. Z-axis estimates are less accurate than X/Y.

2. **Multi-person disambiguation** — standard 3×3 MIMO struggles with 2+ people. PerceptAlign (2026) addresses cross-environment generalization; multi-person requires larger antenna aperture.

3. **Metal and reflective surfaces** — heavy furniture creates ghost multipath reflections that produce false detections. RuVector's retrieval loop suppresses learned false positives over time.

4. **AR registration drift** — Quest 2 SLAM drift over long sessions causes the skeleton overlay to drift from the true body position. Periodic re-calibration with a known target corrects this.

5. **Quest 2 WiFi CSI lockout** — the Quest's Qualcomm WiFi driver exposes no CSI API. The split architecture (external RPi array + Quest as display) is a hard architectural constraint.

---

## Key References

- **DensePose from WiFi** — Geng, Huang, De la Torre. arXiv:2301.00250 (CMU, 2022). Dense body surface maps from 3×3 MIMO WiFi.
- **RF-Pose** — Zhao et al., CVPR 2018. Through-wall 2D skeleton, cross-modal teacher-student training.
- **RF-Pose3D** — Zhao et al., SIGCOMM 2018. 3D skeleton through walls.
- **GraphPose-Fi** — Chen et al., 2025. GCN over skeletal topology from WiFi CSI. MM-Fi benchmark SOTA.
- **MM-Fi Dataset** — NeurIPS 2023. 320K frames, 40 subjects, 27 actions, paired CSI+LiDAR+depth.
- **nexmon_csi** — github.com/seemoo-lab/nexmon_csi. BCM43455c0 firmware patch for RPi 3B+/4/5.
- **CSIKit** — github.com/Gi-z/CSIKit. Python CSI parsing for nexmon, Intel, Atheros, ESP32.
- **RuVector** — github.com/ruvnet/ruvector. Rust vector DB with self-learning GNN, HNSW, edge-deployable.
- **esp-csi** — github.com/espressif/esp-csi. ESP32 WiFi CSI for indoor sensing (low-cost prototype alternative).
