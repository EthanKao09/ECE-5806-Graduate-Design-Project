#!/usr/bin/env python3
"""
check_deck_status.py
Check the status of AI-Deck memories over Crazyradio.
Usage: python3 check_deck_status.py
"""

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.mem import MemoryElement
from cflib.crazyflie.mem.deck_memory import SyncDeckMemoryManager
import time
import logging
logging.basicConfig(level=logging.ERROR)

URI = "radio://0/80/2M"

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

print(f"\nFound {len(decks)} deck(s):")
for i, deck in decks.items():
    print(f"  [{i}] name={deck.name}")
    print(f"       valid={deck.is_valid}")
    print(f"       started={deck.is_started}")
    print(f"       supports_write={deck.supports_write}")
    print(f"       supports_upgrade={deck.supports_fw_upgrade}")
    print(f"       bootloader_active={deck.is_bootloader_active}")
    print(f"       upgrade_required={deck.is_fw_upgrade_required}")

cf.close_link()
