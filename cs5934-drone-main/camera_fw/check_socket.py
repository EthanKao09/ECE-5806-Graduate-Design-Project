#!/usr/bin/env python3
"""
check_socket.py
Debug tool — check raw bytes coming from the AI-Deck over WiFi.
Useful for verifying the drone is streaming data before running the full viewer.

Usage:
    1. Connect your Mac to the 'WiFi streaming example' network
    2. python3 check_socket.py
"""

import socket
import argparse

parser = argparse.ArgumentParser(description='AI-Deck raw socket checker')
parser.add_argument("-n", default="192.168.4.1", metavar="ip", help="AI-deck IP (default: 192.168.4.1)")
parser.add_argument("-p", type=int, default=5000, metavar="port", help="AI-deck port (default: 5000)")
parser.add_argument("-c", type=int, default=10, metavar="count", help="Number of packets to receive (default: 10)")
args = parser.parse_args()

print(f"Connecting to {args.n}:{args.p}...")
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect((args.n, args.p))
client_socket.settimeout(5)
print(f"Connected! Listening for {args.c} packets...\n")

try:
    for i in range(args.c):
        data = client_socket.recv(1024)
        print(f"Packet {i+1}: {len(data)} bytes | hex: {data[:20].hex()}")
except socket.timeout:
    print("Timeout — no more data received.")
except Exception as e:
    print(f"Error: {e}")
finally:
    client_socket.close()
    print("\nDone.")
