"""
csi_receiver_test.py
Simple test client — connects to the pose stream server and prints
incoming pose frames. Run this on any machine on the same LAN to
verify the pipeline is working before touching the Quest 2.

Usage:
    python3 csi_receiver_test.py [host] [port]
    python3 csi_receiver_test.py 192.168.1.50 9001
"""

import asyncio
import json
import sys
import time

try:
    import websockets
except ImportError:
    print("Install: pip install websockets")
    sys.exit(1)


async def main():
    host = sys.argv[1] if len(sys.argv) > 1 else "localhost"
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 9001
    uri = f"ws://{host}:{port}"

    print(f"Connecting to {uri} ...")
    frame_count = 0
    t_start = None

    async with websockets.connect(uri) as ws:
        print("Connected.\n")
        async for raw in ws:
            msg = json.loads(raw)
            msg_type = msg.get("type")

            if msg_type == "hello":
                print(f"Server hello received. Joints: {msg.get('joint_names')}\n")
                t_start = time.time()
                continue

            if msg_type == "pose_frame":
                frame_count += 1
                elapsed = time.time() - (t_start or time.time())
                fps = frame_count / elapsed if elapsed > 0 else 0

                persons = msg.get("persons", [])
                print(f"Frame {msg['frame_id']:>6d}  |  {fps:5.1f} fps  |  "
                      f"{len(persons)} person(s) detected")

                for p in persons:
                    conf = p.get("confidence", 0)
                    head = p.get("joints", {}).get("head", [0, 0, 0])
                    print(f"  Person {p['id']}: conf={conf:.2f}  "
                          f"head=[{head[0]:.2f}, {head[1]:.2f}, {head[2]:.2f}]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\nDisconnected.")
