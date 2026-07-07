"""
csi_parser.py
Reads raw nexmon_csi UDP packets and extracts CSI matrices.

nexmon_csi sends UDP packets with a custom header followed by complex
CSI samples. Each packet corresponds to one received 802.11 frame.

Packet layout (nexmon_csi v2 format):
  Bytes 0-1:  magic number (0x1111)
  Bytes 2-3:  RSSI (int8, padded)
  Bytes 4:    frame control
  Bytes 5:    spatial streams
  Bytes 6-11: source MAC
  Bytes 12-13: sequence number
  Bytes 14-15: core + spatial stream index
  Bytes 16-17: channel (e.g., 6)
  Bytes 18:   bandwidth (20 or 40 MHz)
  Bytes 19:   subcarrier count
  Bytes 20+:  CSI data (int16 pairs: real, imag per subcarrier)

Reference: https://github.com/seemoo-lab/nexmon_csi/blob/master/utils/python/csiread.py
"""

import socket
import struct
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import logging
import time

logger = logging.getLogger(__name__)

NEXMON_MAGIC = 0x1111
NEXMON_HEADER_SIZE = 20
NEXMON_UDP_PORT = 5500


@dataclass
class CSIFrame:
    """One captured CSI measurement from one antenna."""
    timestamp: float               # Unix time of capture
    rssi: int                      # Received signal strength (dBm)
    source_mac: str                # MAC of the transmitting AP
    sequence_num: int              # 802.11 sequence number
    core: int                      # Antenna core index (0-2)
    spatial_stream: int            # Spatial stream index (0-2)
    channel: int                   # WiFi channel number
    bandwidth: int                 # MHz (20 or 40)
    num_subcarriers: int           # e.g. 256 for 20MHz nexmon
    csi: np.ndarray                # Complex array shape [num_subcarriers]
    antenna_id: int = 0            # Which RPi antenna node sent this


@dataclass
class CSISnapshot:
    """
    Aggregated CSI from all antenna nodes for one time instant.
    Intended to have shape [n_tx * n_rx, subcarriers] matching
    the DensePose-from-WiFi 3x3 MIMO tensor format.
    """
    timestamp: float
    frames: list = field(default_factory=list)   # list of CSIFrame
    complete: bool = False                        # True when all antennas reported


def parse_nexmon_packet(data: bytes, antenna_id: int = 0) -> Optional[CSIFrame]:
    """
    Parse a raw nexmon_csi UDP payload into a CSIFrame.
    Returns None if the packet is malformed or not a CSI packet.
    """
    if len(data) < NEXMON_HEADER_SIZE:
        return None

    magic = struct.unpack_from("<H", data, 0)[0]
    if magic != NEXMON_MAGIC:
        logger.debug("Skipping non-nexmon packet (magic=0x%04x)", magic)
        return None

    rssi = struct.unpack_from("<b", data, 2)[0]
    # Byte 4: frame control, Byte 5: spatial streams
    mac_bytes = data[6:12]
    source_mac = ":".join(f"{b:02x}" for b in mac_bytes)
    seq_num = struct.unpack_from("<H", data, 12)[0]
    core_stream = struct.unpack_from("<H", data, 14)[0]
    core = core_stream & 0x0F
    spatial_stream = (core_stream >> 4) & 0x0F
    channel = struct.unpack_from("<H", data, 16)[0]
    bandwidth = data[18]
    num_subcarriers = data[19]

    # CSI data starts at byte 20: pairs of int16 (real, imag)
    csi_bytes = data[NEXMON_HEADER_SIZE:]
    expected_bytes = num_subcarriers * 4  # 2 bytes real + 2 bytes imag
    if len(csi_bytes) < expected_bytes:
        logger.debug("Short CSI payload: expected %d bytes, got %d", expected_bytes, len(csi_bytes))
        return None

    raw = np.frombuffer(csi_bytes[:expected_bytes], dtype=np.int16)
    csi = raw[0::2].astype(np.float32) + 1j * raw[1::2].astype(np.float32)

    return CSIFrame(
        timestamp=time.time(),
        rssi=rssi,
        source_mac=source_mac,
        sequence_num=seq_num,
        core=core,
        spatial_stream=spatial_stream,
        channel=channel,
        bandwidth=bandwidth,
        num_subcarriers=num_subcarriers,
        csi=csi,
        antenna_id=antenna_id,
    )


class CSIReceiver:
    """
    Listens on UDP port 5500 for nexmon_csi packets from one or more
    Raspberry Pi antenna nodes. Yields CSIFrame objects.

    Each RPi sends to broadcast or directly to this collector's IP.
    The antenna_id is determined by the source IP address.
    """

    def __init__(self, port: int = NEXMON_UDP_PORT, antenna_ip_map: dict = None):
        """
        Args:
            port: UDP port to listen on.
            antenna_ip_map: dict mapping source IP -> antenna_id integer.
                            e.g. {"192.168.1.101": 0, "192.168.1.102": 1}
                            If None, all sources get antenna_id=0.
        """
        self.port = port
        self.antenna_ip_map = antenna_ip_map or {}
        self._sock: Optional[socket.socket] = None
        self.packet_count = 0
        self.parse_errors = 0

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024 * 1024)
        self._sock.bind(("0.0.0.0", self.port))
        self._sock.settimeout(1.0)
        logger.info("CSI receiver listening on UDP port %d", self.port)

    def stop(self):
        if self._sock:
            self._sock.close()
            self._sock = None

    def receive_one(self) -> Optional[CSIFrame]:
        """Block until one CSI packet arrives. Returns None on timeout."""
        try:
            data, addr = self._sock.recvfrom(4096)
        except socket.timeout:
            return None

        src_ip = addr[0]
        antenna_id = self.antenna_ip_map.get(src_ip, 0)
        frame = parse_nexmon_packet(data, antenna_id=antenna_id)

        if frame is None:
            self.parse_errors += 1
        else:
            self.packet_count += 1

        return frame

    def __iter__(self):
        """Iterate over received CSI frames indefinitely."""
        self.start()
        try:
            while True:
                frame = self.receive_one()
                if frame is not None:
                    yield frame
        finally:
            self.stop()


class PcapCSIReader:
    """
    Reads CSI frames from a nexmon_csi pcap file (for offline processing
    and testing without live hardware).

    Uses the `csiread` library which understands nexmon pcap format.
    """

    def __init__(self, pcap_path: str, antenna_id: int = 0):
        self.pcap_path = pcap_path
        self.antenna_id = antenna_id

    def frames(self):
        """Yields CSIFrame objects from the pcap file."""
        try:
            import csiread
        except ImportError:
            raise ImportError("Install csiread: pip install csiread")

        csi_data = csiread.Nexmon(self.pcap_path, chip="43455c0", bw=20)
        csi_data.read()

        for i in range(len(csi_data.csi)):
            csi_matrix = csi_data.csi[i]  # shape: [n_subcarriers, n_rx, n_tx]
            # Flatten to [n_rx*n_tx, n_subcarriers] for our pipeline
            n_sub, n_rx, n_tx = csi_matrix.shape
            flat = csi_matrix.reshape(n_sub, n_rx * n_tx).T  # [n_rx*n_tx, n_sub]

            for stream_idx in range(flat.shape[0]):
                yield CSIFrame(
                    timestamp=float(i) / 1000.0,
                    rssi=-60,
                    source_mac="00:00:00:00:00:00",
                    sequence_num=i,
                    core=stream_idx % 3,
                    spatial_stream=stream_idx // 3,
                    channel=6,
                    bandwidth=20,
                    num_subcarriers=flat.shape[1],
                    csi=flat[stream_idx].astype(np.complex64),
                    antenna_id=self.antenna_id,
                )
