#!/bin/bash
# setup_nexmon.sh
# Installs nexmon_csi firmware patch on Raspberry Pi 4 (BCM43455c0)
# Run as root on the RPi: sudo bash setup_nexmon.sh
#
# Requires: Raspberry Pi 4B, Raspberry Pi OS (32-bit or 64-bit)
# Reference: https://github.com/seemoo-lab/nexmon_csi

set -e

NEXMON_DIR="/opt/nexmon_csi"
NEXMON_REPO="https://github.com/seemoo-lab/nexmon_csi.git"

echo "==> Checking architecture..."
ARCH=$(uname -m)
echo "    Architecture: $ARCH"

echo "==> Installing build dependencies..."
apt-get update -qq
apt-get install -y git libgmp-dev gawk qpdf bison flex make \
    automake autoconf libtool tcpdump python3-pip \
    raspberrypi-kernel-headers 2>/dev/null || true

echo "==> Cloning nexmon_csi..."
if [ ! -d "$NEXMON_DIR" ]; then
    git clone --depth=1 "$NEXMON_REPO" "$NEXMON_DIR"
else
    echo "    nexmon_csi already cloned at $NEXMON_DIR"
fi

cd "$NEXMON_DIR"

echo "==> Checking chipset..."
# BCM43455c0 is the chip in RPi 3B+, RPi 4, RPi Zero W2
CHIP=$(cat /sys/class/net/wlan0/device/uevent 2>/dev/null | grep DRIVER | head -1 || echo "unknown")
echo "    Driver: $CHIP"

echo "==> Building and installing nexmon_csi..."
cd utils/makecsiparams
make
cp makecsiparams /usr/local/bin/

cd "$NEXMON_DIR"

# Backup original firmware
FW_PATH="/lib/firmware/brcm"
if [ -f "$FW_PATH/brcmfmac43455-sdio.bin" ]; then
    cp "$FW_PATH/brcmfmac43455-sdio.bin" "$FW_PATH/brcmfmac43455-sdio.bin.bak"
    echo "    Backed up original firmware to .bin.bak"
fi

# Install patched firmware (BCM43455c0 for RPi 4)
if [ -f "brcmfmac_5.10.y-nexmon/bcm43455c0/7_45_206/nexmon/brcmfmac43455-sdio.bin" ]; then
    cp "brcmfmac_5.10.y-nexmon/bcm43455c0/7_45_206/nexmon/brcmfmac43455-sdio.bin" \
       "$FW_PATH/brcmfmac43455-sdio.bin"
    echo "==> Nexmon firmware installed for BCM43455c0"
else
    echo "WARNING: Pre-built firmware not found. You may need to compile manually."
    echo "         See: $NEXMON_DIR/README.md"
fi

echo "==> Installing Python dependencies for CSI processing..."
pip3 install --quiet csiread numpy scipy websockets pyyaml

echo "==> Setting up monitor mode service..."
cat > /etc/systemd/system/nexmon-monitor.service << 'EOF'
[Unit]
Description=Nexmon CSI Monitor Mode
After=network.target

[Service]
Type=oneshot
ExecStart=/usr/local/bin/start_csi_monitor.sh
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

cat > /usr/local/bin/start_csi_monitor.sh << 'EOF'
#!/bin/bash
# Put wlan0 into monitor mode and configure CSI extraction
ip link set wlan0 down
iw dev wlan0 set type monitor
ip link set wlan0 up
# Channel 6, 20MHz bandwidth (HT20)
iw dev wlan0 set channel 6 HT20
echo "Nexmon monitor mode active on wlan0 ch6/20MHz"
EOF
chmod +x /usr/local/bin/start_csi_monitor.sh

systemctl daemon-reload
systemctl enable nexmon-monitor.service

echo ""
echo "==> Setup complete. Reboot to load nexmon firmware."
echo "    After reboot, run: capture/start_capture.sh"
echo ""
echo "    To verify nexmon is active after reboot:"
echo "    iw phy phy0 info | grep nexmon"
