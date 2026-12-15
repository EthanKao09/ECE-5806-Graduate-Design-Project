#!/usr/bin/env python3
"""
Crazyflie 2.1+ 360° scan script.
Takes off, begins a 360° rotation, and captures frames from the
AI-Deck camera stream during the rotation.

Saved frames go into a timestamped folder under flight/scans/.

Usage: python scan360.py
"""

import os
import sys
import time
import socket
import struct
import threading

import numpy as np
import cv2
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.motion_commander import MotionCommander

# --- Config ---
HOVER_HEIGHT = 0.5
URI = 'radio://0/80/2M/E7E7E7E7E7'
TURN_RATE = 72.0          # degrees/second (default for MotionCommander)
DECK_IP = '192.168.4.1'
DECK_PORT = 5000

# --- Shared state for the capture thread ---
capturing = False
capture_done = threading.Event()


def rx_bytes(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Socket closed")
        data.extend(chunk)
    return data


def capture_frames(output_dir):
    """Connect to AI-Deck and save frames while `capturing` is True."""
    global capturing

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5)
    try:
        print(f"[camera] Connecting to AI-Deck at {DECK_IP}:{DECK_PORT}...")
        sock.connect((DECK_IP, DECK_PORT))
        print("[camera] Connected, waiting for rotation to start...")

        # Wait until the main thread signals rotation has begun
        while not capturing:
            time.sleep(0.01)

        frame_count = 0
        print("[camera] Capturing frames...")

        while capturing:
            try:
                packetInfoRaw = rx_bytes(sock, 4)
                [length, routing, function] = struct.unpack('<HBB', packetInfoRaw)

                imgHeader = rx_bytes(sock, length - 2)
                [magic, width, height, depth, fmt, size] = struct.unpack('<BHHBBI', imgHeader)

                if magic != 0xBC:
                    continue

                imgStream = bytearray()
                while len(imgStream) < size:
                    packetInfoRaw = rx_bytes(sock, 4)
                    [length, dst, src] = struct.unpack('<HBB', packetInfoRaw)
                    chunk = rx_bytes(sock, length - 2)
                    imgStream.extend(chunk)

                frame_count += 1

                if fmt == 0:
                    bayer_img = np.frombuffer(imgStream, dtype=np.uint8)
                    bayer_img.shape = (244, 324)
                    color_img = cv2.cvtColor(bayer_img, cv2.COLOR_BayerBG2BGRA)
                    cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:04d}_raw.png"), bayer_img)
                    cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:04d}_color.png"), color_img)
                else:
                    nparr = np.frombuffer(imgStream, np.uint8)
                    decoded = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
                    if decoded is not None:
                        cv2.imwrite(os.path.join(output_dir, f"frame_{frame_count:04d}.jpg"), decoded)

                print(f"[camera] Saved frame {frame_count} ({width}x{height})")

            except socket.timeout:
                continue
            except ConnectionError:
                print("[camera] Stream ended")
                break

        print(f"[camera] Done — {frame_count} frames saved to {output_dir}")

    except Exception as e:
        print(f"[camera] Error: {e}")
    finally:
        sock.close()
        capture_done.set()


def main():
    global capturing

    # Create output directory
    scan_dir = os.path.join(os.path.dirname(__file__), "scans",
                            time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(scan_dir, exist_ok=True)
    print(f"Frames will be saved to: {scan_dir}")

    # Start capture thread early so the socket is connected before rotation
    cam_thread = threading.Thread(target=capture_frames, args=(scan_dir,), daemon=True)
    cam_thread.start()

    # Initialize radio drivers and fly
    cflib.crtp.init_drivers()
    print(f"Connecting to Crazyflie at {URI}...")

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        print("Connected!")

        with MotionCommander(scf, default_height=HOVER_HEIGHT) as mc:
            print(f"Taking off to {HOVER_HEIGHT}m...")
            time.sleep(1)

            # Start capturing right as we begin the turn
            print("Starting 360° rotation...")
            capturing = True
            mc.turn_left(360, rate=TURN_RATE)

            # Rotation complete, stop capturing
            capturing = False
            print("Rotation complete, landing...")

        print("Landed successfully!")

    # Wait briefly for capture thread to flush
    capture_done.wait(timeout=3)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)
