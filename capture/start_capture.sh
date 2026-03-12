#!/bin/bash
# start_capture.sh
# Starts live CSI capture on a nexmon-patched RPi.
# Run on each RPi in your antenna array.
# Usage: ./start_capture.sh [channel] [bandwidth_mhz] [udp_output_ip]
#
# nexmon_csi sends CSI as UDP packets to port 5500 by default.
# This script also optionally tees into a pcap for debugging.

CHANNEL=${1:-6}
BANDWIDTH=${2:-20}       # 20 or 40 MHz
DEST_IP=${3:-"255.255.255.255"}   # broadcast by default; set to collector IP
DEST_PORT=5500
PCAP_OUT="/tmp/csi_capture_$(date +%Y%m%d_%H%M%S).pcap"
IFACE="wlan0"

echo "==> xray-specs CSI capture"
echo "    Interface : $IFACE"
echo "    Channel   : $CHANNEL"
echo "    Bandwidth : ${BANDWIDTH}MHz"
echo "    Output    : UDP $DEST_IP:$DEST_PORT"
echo "    PCAP log  : $PCAP_OUT"
echo ""

# Ensure interface is in monitor mode
CURR_TYPE=$(iw dev $IFACE info 2>/dev/null | grep type | awk '{print $2}')
if [ "$CURR_TYPE" != "monitor" ]; then
    echo "==> Switching $IFACE to monitor mode..."
    ip link set $IFACE down
    iw dev $IFACE set type monitor
    ip link set $IFACE up
fi

# Set channel
echo "==> Setting channel $CHANNEL HT${BANDWIDTH}..."
if [ "$BANDWIDTH" -eq 40 ]; then
    iw dev $IFACE set channel $CHANNEL HT40+
else
    iw dev $IFACE set channel $CHANNEL HT20
fi

# Generate CSI extraction params using makecsiparams
# Format: makecsiparams -c <channel>/<bandwidth> -C <core_mask> -N <spatial_stream_mask>
# Core mask: 0x1 = core 0, 0x3 = cores 0+1, 0x7 = all 3 cores
# Spatial stream mask: same encoding
CSI_PARAMS=$(makecsiparams -c $CHANNEL/$BANDWIDTH -C 0x7 -N 0x7 2>/dev/null)
if [ -z "$CSI_PARAMS" ]; then
    echo "ERROR: makecsiparams failed. Is nexmon firmware installed?"
    exit 1
fi
echo "==> CSI params: $CSI_PARAMS"

# Inject params into firmware via ioctl
nexutil -Iwlan0 -s500 -b -l34 -v$CSI_PARAMS

echo "==> CSI extraction active. Capturing to $PCAP_OUT"
echo "    Press Ctrl+C to stop."
echo ""

# tcpdump captures UDP CSI packets on port 5500
# -i any: capture from all interfaces (nexmon sends on lo or wlan0 depending on version)
# -w: write to pcap file AND tee to stdout for live processing
tcpdump -i any udp port $DEST_PORT -w $PCAP_OUT &
TCPDUMP_PID=$!

# Also broadcast raw packets for live collection
# (nexmon_csi sends to UDP 5500 on localhost; forward to collector if needed)
if [ "$DEST_IP" != "255.255.255.255" ] && [ "$DEST_IP" != "127.0.0.1" ]; then
    echo "==> Forwarding CSI stream to $DEST_IP:$DEST_PORT via socat..."
    which socat > /dev/null 2>&1 || apt-get install -y socat -qq
    socat UDP-RECV:$DEST_PORT UDP-SENDTO:$DEST_IP:$DEST_PORT &
    SOCAT_PID=$!
fi

trap "echo 'Stopping...'; kill $TCPDUMP_PID 2>/dev/null; [ -n '$SOCAT_PID' ] && kill $SOCAT_PID 2>/dev/null; exit 0" INT TERM

wait $TCPDUMP_PID
