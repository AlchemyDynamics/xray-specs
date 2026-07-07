"""
csi_streamer.py
WebSocket server that receives processed CSI windows, runs inference,
and streams pose/skeleton data to the Meta Quest 2 Unity app.

Protocol:
  - Quest 2 connects via ws://EDGE_PC_IP:9001
  - Server pushes JSON frames at ~30 Hz:

    {
      "type": "pose_frame",
      "timestamp": 1709500000.123,
      "frame_id": 42,
      "persons": [
        {
          "id": 0,
          "confidence": 0.87,
          "joints": {
            "head":         [x, y, z],
            "neck":         [x, y, z],
            "left_shoulder":[x, y, z],
            "right_shoulder":[x, y, z],
            "left_elbow":   [x, y, z],
            "right_elbow":  [x, y, z],
            "left_wrist":   [x, y, z],
            "right_wrist":  [x, y, z],
            "spine":        [x, y, z],
            "left_hip":     [x, y, z],
            "right_hip":    [x, y, z],
            "left_knee":    [x, y, z],
            "right_knee":   [x, y, z],
            "left_ankle":   [x, y, z],
            "right_ankle":  [x, y, z]
          },
          "bounding_box": {"x": 1.2, "y": 0.0, "z": 2.3, "w": 0.6, "h": 1.8}
        }
      ],
      "csi_heatmap": null   // optional: base64-encoded amplitude heatmap for debug
    }
"""

import asyncio
import json
import logging
import time
import numpy as np
from typing import Set, Optional
import base64

logger = logging.getLogger(__name__)

try:
    import websockets
except ImportError:
    raise ImportError("Install websockets: pip install websockets>=12.0")

try:
    # Legacy protocol class (typing only) — removed in websockets >= 14.
    from websockets.server import WebSocketServerProtocol
except ImportError:
    WebSocketServerProtocol = object  # type: ignore[assignment,misc]


# ---------------------------------------------------------------------------
# Pose data model
# ---------------------------------------------------------------------------

JOINT_NAMES = [
    "head", "neck",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "spine",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]


class PoseFrame:
    """Container for one inference output to be streamed to Quest."""

    def __init__(self):
        self.timestamp = time.time()
        self.frame_id = 0
        self.persons = []           # list of PersonPose
        self.csi_heatmap = None     # optional np.ndarray for debug

    def to_dict(self) -> dict:
        persons_out = []
        for p in self.persons:
            joints = {}
            for i, name in enumerate(JOINT_NAMES):
                if i < len(p.joints):
                    joints[name] = [round(float(v), 4) for v in p.joints[i]]
            persons_out.append({
                "id": p.person_id,
                "confidence": round(float(p.confidence), 3),
                "joints": joints,
                "bounding_box": p.bounding_box,
            })

        payload = {
            "type": "pose_frame",
            "timestamp": round(self.timestamp, 3),
            "frame_id": self.frame_id,
            "persons": persons_out,
            "csi_heatmap": None,
        }

        if self.csi_heatmap is not None:
            # Encode amplitude heatmap as base64 PNG for debug overlay
            payload["csi_heatmap"] = _encode_heatmap(self.csi_heatmap)

        return payload


class PersonPose:
    def __init__(self, person_id: int = 0):
        self.person_id = person_id
        self.confidence = 0.0
        self.joints = []    # list of [x, y, z] in meters, room coordinates
        self.bounding_box = {}


# ---------------------------------------------------------------------------
# WebSocket server
# ---------------------------------------------------------------------------

class PoseStreamServer:
    """
    Async WebSocket server. Maintains a set of connected Quest clients
    and broadcasts each PoseFrame to all of them.
    """

    def __init__(self, host: str = "0.0.0.0", port: int = 9001):
        self.host = host
        self.port = port
        self._clients: Set[WebSocketServerProtocol] = set()
        self._frame_queue: asyncio.Queue = None
        self._server = None

    async def _handler(self, ws: WebSocketServerProtocol):
        """Handle one client connection."""
        remote = ws.remote_address
        logger.info("Quest client connected: %s", remote)
        self._clients.add(ws)

        # Send initial handshake
        await ws.send(json.dumps({
            "type": "hello",
            "version": "0.1.0",
            "joint_names": JOINT_NAMES,
            "timestamp": time.time(),
        }))

        try:
            # Keep connection alive; client may send config messages
            async for message in ws:
                try:
                    msg = json.loads(message)
                    await self._handle_client_message(ws, msg)
                except json.JSONDecodeError:
                    pass
        except Exception as e:
            logger.debug("Client %s disconnected: %s", remote, e)
        finally:
            self._clients.discard(ws)
            logger.info("Quest client disconnected: %s", remote)

    async def _handle_client_message(self, ws, msg: dict):
        """Process messages from the Quest app (e.g. calibration requests)."""
        msg_type = msg.get("type")
        if msg_type == "ping":
            await ws.send(json.dumps({"type": "pong", "timestamp": time.time()}))
        elif msg_type == "set_debug":
            logger.info("Debug mode set to: %s", msg.get("enabled"))

    async def broadcast(self, pose_frame: PoseFrame):
        """Send a pose frame to all connected clients."""
        if not self._clients:
            return

        payload = json.dumps(pose_frame.to_dict())
        disconnected = set()
        for ws in self._clients.copy():
            try:
                await ws.send(payload)
            except Exception:
                disconnected.add(ws)

        self._clients -= disconnected

    async def start(self):
        """Start the WebSocket server."""
        self._frame_queue = asyncio.Queue(maxsize=5)
        self._server = await websockets.serve(
            self._handler,
            self.host,
            self.port,
            ping_interval=20,
            ping_timeout=10,
        )
        logger.info("Pose stream server listening on ws://%s:%d", self.host, self.port)

    async def stop(self):
        if self._server:
            self._server.close()
            await self._server.wait_closed()

    @property
    def client_count(self) -> int:
        return len(self._clients)


# ---------------------------------------------------------------------------
# Inference stub (replace with real model)
# ---------------------------------------------------------------------------

class PoseInference:
    """
    Placeholder inference engine. Currently returns a dummy standing pose.
    Replace _infer() with:
      1. ONNX DensePose-WiFi encoder + decoder
      2. RuVector GNN retrieval refinement
      3. Coordinate transform from WiFi-space to room-space
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        self.frame_count = 0
        logger.info("PoseInference initialized (stub mode)")

    def infer(self, csi_window: np.ndarray) -> PoseFrame:
        """
        Run inference on one CSI window tensor.

        Args:
            csi_window: np.ndarray [n_streams, n_subcarriers, n_frames] complex

        Returns:
            PoseFrame with inferred persons and joints
        """
        self.frame_count += 1
        pf = PoseFrame()
        pf.frame_id = self.frame_count

        # Stub: synthesize a plausible standing pose that sways over time
        # based on CSI energy (proves the pipeline is flowing end-to-end)
        energy = float(np.mean(np.abs(csi_window)))
        sway = 0.05 * np.sin(time.time() * 0.5)

        person = PersonPose(person_id=0)
        person.confidence = min(0.95, energy / 1000.0)  # placeholder confidence

        # Standing pose at room position [2.0, 1.8, 3.0] (x, y=height, z=depth)
        cx, cy_floor, cz = 2.0 + sway, 0.0, 3.0
        person.joints = [
            [cx, cy_floor + 1.75, cz],   # head
            [cx, cy_floor + 1.55, cz],   # neck
            [cx - 0.20, cy_floor + 1.45, cz],  # left_shoulder
            [cx + 0.20, cy_floor + 1.45, cz],  # right_shoulder
            [cx - 0.30, cy_floor + 1.10, cz],  # left_elbow
            [cx + 0.30, cy_floor + 1.10, cz],  # right_elbow
            [cx - 0.28, cy_floor + 0.80, cz],  # left_wrist
            [cx + 0.28, cy_floor + 0.80, cz],  # right_wrist
            [cx, cy_floor + 1.10, cz],          # spine
            [cx - 0.12, cy_floor + 0.55, cz],  # left_hip
            [cx + 0.12, cy_floor + 0.55, cz],  # right_hip
            [cx - 0.14, cy_floor + 0.28, cz],  # left_knee
            [cx + 0.14, cy_floor + 0.28, cz],  # right_knee
            [cx - 0.14, cy_floor + 0.02, cz],  # left_ankle
            [cx + 0.14, cy_floor + 0.02, cz],  # right_ankle
        ]
        person.bounding_box = {
            "x": cx, "y": cy_floor, "z": cz,
            "w": 0.6, "h": 1.8
        }

        pf.persons = [person]
        return pf


# ---------------------------------------------------------------------------
# Orchestrator: wires pipeline → inference → stream
# ---------------------------------------------------------------------------

class StreamOrchestrator:
    """
    Top-level async loop:
      1. Receives CSI windows via asyncio.Queue (from pipeline thread)
      2. Runs inference
      3. Broadcasts PoseFrame to all connected Quest clients
    """

    def __init__(self, server: PoseStreamServer, inference: PoseInference):
        self.server = server
        self.inference = inference
        self._window_queue: asyncio.Queue = asyncio.Queue(maxsize=10)
        self._running = False
        # asyncio.Queue is not thread-safe; remember the event loop so the
        # capture thread can hand windows over via call_soon_threadsafe.
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

    def enqueue_window(self, csi_window: np.ndarray, timestamp: float):
        """Called from capture thread to submit a CSI window."""
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._put_window, csi_window, timestamp)
        else:
            self._put_window(csi_window, timestamp)

    def _put_window(self, csi_window: np.ndarray, timestamp: float):
        try:
            self._window_queue.put_nowait((csi_window, timestamp))
        except asyncio.QueueFull:
            logger.warning("Window queue full — dropping frame (inference too slow?)")

    async def run(self):
        self._running = True
        logger.info("StreamOrchestrator running")

        while self._running:
            try:
                csi_window, ts = await asyncio.wait_for(
                    self._window_queue.get(), timeout=1.0
                )
            except asyncio.TimeoutError:
                continue

            pose_frame = self.inference.infer(csi_window)
            pose_frame.timestamp = ts
            await self.server.broadcast(pose_frame)

    async def stop(self):
        self._running = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _encode_heatmap(amplitude: np.ndarray) -> Optional[str]:
    """Encode a 2D amplitude heatmap as a base64 PNG string."""
    try:
        import io
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(4, 3), dpi=72)
        ax.imshow(amplitude, aspect="auto", cmap="hot", origin="lower")
        ax.axis("off")
        buf = io.BytesIO()
        plt.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode("utf-8")
    except Exception as e:
        logger.debug("Heatmap encoding failed: %s", e)
        return None
