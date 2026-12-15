#!/usr/bin/env python3
"""
view_stream.py
View the live camera stream from the AI-Deck over WiFi.

Prerequisites:
    pip install opencv-python numpy

Usage:
    1. Connect your Mac to the 'WiFi streaming example' network
    2. python3 view_stream.py

Press 'q' to quit.
"""

import socket
import numpy as np
import cv2
import struct
import argparse

parser = argparse.ArgumentParser(description='AI-Deck WiFi camera viewer')
parser.add_argument("-n", default="192.168.4.1", metavar="ip", help="AI-deck IP (default: 192.168.4.1)")
parser.add_argument("-p", type=int, default=5000, metavar="port", help="AI-deck port (default: 5000)")
parser.add_argument('--save', action='store_true', help="Save frames to disk")
args = parser.parse_args()

print(f"Connecting to {args.n}:{args.p}...")
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect((args.n, args.p))
print("Connected!")

def rx_bytes(size):
    data = bytearray()
    while len(data) < size:
        data.extend(client_socket.recv(size - len(data)))
    return data

frame_count = 0
print("Waiting for frames... (press 'q' in the image window to quit)")

try:
    while True:
        # Read packet header
        packetInfoRaw = rx_bytes(4)
        [length, routing, function] = struct.unpack('<HBB', packetInfoRaw)

        # Read image header
        imgHeader = rx_bytes(length - 2)
        [magic, width, height, depth, format, size] = struct.unpack('<BHHBBI', imgHeader)

        if magic == 0xBC:
            frame_count += 1
            print(f"Frame {frame_count}: {width}x{height} format={format} size={size} bytes")

            # Read image data chunks
            imgStream = bytearray()
            while len(imgStream) < size:
                packetInfoRaw = rx_bytes(4)
                [length, dst, src] = struct.unpack('<HBB', packetInfoRaw)
                chunk = rx_bytes(length - 2)
                imgStream.extend(chunk)

            # Display image
            if format == 0:
                # Raw bayer format
                bayer_img = np.frombuffer(imgStream, dtype=np.uint8)
                bayer_img.shape = (244, 324)
                color_img = cv2.cvtColor(bayer_img, cv2.COLOR_BayerBG2BGRA)
                cv2.imshow('AI-Deck Raw', bayer_img)
                cv2.imshow('AI-Deck Color', color_img)
                if args.save:
                    cv2.imwrite(f"frame_raw_{frame_count:06d}.png", bayer_img)
                    cv2.imwrite(f"frame_color_{frame_count:06d}.png", color_img)
            else:
                # JPEG format
                nparr = np.frombuffer(imgStream, np.uint8)
                decoded = cv2.imdecode(nparr, cv2.IMREAD_UNCHANGED)
                cv2.imshow('AI-Deck JPEG', decoded)
                if args.save:
                    cv2.imwrite(f"frame_{frame_count:06d}.jpg", decoded)

            key = cv2.waitKey(1)
            if key == ord('q'):
                print("Quitting...")
                break

except KeyboardInterrupt:
    print("\nStopped by user.")
except Exception as e:
    print(f"\nError: {e}")
finally:
    client_socket.close()
    cv2.destroyAllWindows()
    print(f"Total frames received: {frame_count}")
