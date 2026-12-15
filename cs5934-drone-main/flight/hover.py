#!/usr/bin/env python3
"""
Crazyflie 2.1+ hover script.
Takes off, hovers for X seconds, then lands.

Usage: python hover.py <seconds>
"""

import sys
import time
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.motion_commander import MotionCommander

# Default hover height in meters
HOVER_HEIGHT = 0.5

# URI for the Crazyflie (adjust channel/address if needed)
URI = 'radio://0/80/2M/E7E7E7E7E7'


def hover(duration_seconds: float):
    """Take off, hover for the specified duration, then land."""

    # Initialize the low-level drivers
    cflib.crtp.init_drivers()

    print(f"Connecting to Crazyflie at {URI}...")

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        print("Connected!")

        with MotionCommander(scf, default_height=HOVER_HEIGHT) as mc:
            print(f"Taking off to {HOVER_HEIGHT}m...")
            time.sleep(1)  # Stabilize after takeoff

            print(f"Hovering for {duration_seconds} seconds...")
            time.sleep(duration_seconds)

            print("Landing...")

        print("Landed successfully!")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <seconds>")
        print("Example: python hover.py 5")
        sys.exit(1)

    try:
        duration = float(sys.argv[1])
        if duration <= 0:
            raise ValueError("Duration must be positive")
    except ValueError as e:
        print(f"Error: Invalid duration - {e}")
        sys.exit(1)

    try:
        hover(duration)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
