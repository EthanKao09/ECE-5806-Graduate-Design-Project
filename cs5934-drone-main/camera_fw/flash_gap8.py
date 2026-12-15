#!/usr/bin/env python3
"""
flash_gap8.py
Flash GAP8 firmware to the AI-Deck over Crazyradio (no JTAG required).
Usage: python3 flash_gap8.py <firmware.bin>

Example:
    python3 flash_gap8.py wifi_streamer.bin
"""

import sys
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import MemoryElement
from cflib.crazyflie.mem.deck_memory import SyncDeckMemoryManager
import time
import logging
logging.basicConfig(level=logging.ERROR)

URI = "radio://0/80/2M"

if len(sys.argv) < 2:
    print("Usage: python3 flash_gap8.py <firmware.bin>")
    sys.exit(1)

BIN_FILE = sys.argv[1]

cflib.crtp.init_drivers()
cf = Crazyflie(rw_cache='./cache')

connected_event = False

def connected(uri):
    global connected_event
    print("Connected!")
    connected_event = True

def connection_failed(uri, msg):
    print("Connection failed:", msg)

def connection_lost(uri, msg):
    print("Connection lost:", msg)

cf.connected.add_callback(connected)
cf.connection_failed.add_callback(connection_failed)
cf.connection_lost.add_callback(connection_lost)
cf.open_link(URI)

timeout = 20
while not connected_event and timeout > 0:
    time.sleep(1)
    timeout -= 1

if not connected_event:
    print("Failed to connect")
    cf.close_link()
    exit(1)

time.sleep(3)

mems = cf.mem.get_mems(MemoryElement.TYPE_DECK_MEMORY)
if not mems:
    print("No deck memories found!")
    cf.close_link()
    exit(1)

manager = SyncDeckMemoryManager(mems[0])
decks = manager.query_decks()

# Find GAP8 deck
gap8_deck = None
for i, deck in decks.items():
    if deck.name and 'gap8' in deck.name.lower():
        gap8_deck = deck
        break

if not gap8_deck:
    print("GAP8 deck not found! Available decks:")
    for i, deck in decks.items():
        print(f"  [{i}] {deck.name}")
    cf.close_link()
    exit(1)

print(f"Found GAP8 deck: {gap8_deck.name}")

with open(BIN_FILE, 'rb') as f:
    fw_data = f.read()
print(f"Firmware size: {len(fw_data)} bytes")

def progress(msg, progress):
    print(f"  {msg} ({progress})", end='\r')

print("Starting flash...")
gap8_deck.set_fw_new_flash_size(len(fw_data))
result = gap8_deck.write_sync(0, fw_data, progress_cb=progress)
print()

if result:
    print("Flash SUCCESS! Power cycle the drone to load new firmware.")
else:
    print("Flash FAILED. Try power cycling the drone and running again.")

cf.close_link()
