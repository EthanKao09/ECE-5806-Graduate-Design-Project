#!/usr/bin/env python3
"""
Crazyflie 2.1+ box traversal script.
Takes off, flies in a square/box pattern, then lands.

Usage: python box.py <side_length_meters>
Example: python box.py 0.3  (30cm box, about 1 foot)
"""

import sys
import time
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.positioning.motion_commander import MotionCommander

# Default hover height in meters
HOVER_HEIGHT = 0.5

# Velocity for movements (m/s)
VELOCITY = 0.2

# URI for the Crazyflie (adjust channel/address if needed)
URI = 'radio://0/80/2M/E7E7E7E7E7'


def traverse_box(side_length: float):
    """Take off, fly in a box pattern, then land."""

    # Initialize the low-level drivers
    cflib.crtp.init_drivers()

    print(f"Connecting to Crazyflie at {URI}...")

    with SyncCrazyflie(URI, cf=Crazyflie(rw_cache='./cache')) as scf:
        print("Connected!")

        with MotionCommander(scf, default_height=HOVER_HEIGHT) as mc:
            print(f"Taking off to {HOVER_HEIGHT}m...")
            time.sleep(1)  # Stabilize after takeoff

            print(f"Traversing box pattern ({side_length}m sides)...")

            # Move forward
            print("  Moving forward...")
            mc.forward(side_length, velocity=VELOCITY)
            time.sleep(0.5)

            # Move left
            print("  Moving left...")
            mc.left(side_length, velocity=VELOCITY)
            time.sleep(0.5)

            # Move backward
            print("  Moving backward...")
            mc.back(side_length, velocity=VELOCITY)
            time.sleep(0.5)

            # Move right (back to starting position)
            print("  Moving right...")
            mc.right(side_length, velocity=VELOCITY)
            time.sleep(0.5)

            print("Box pattern complete!")
            print("Landing...")

        print("Landed successfully!")


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <side_length_meters>")
        print("Example: python box.py 0.3  (30cm box, about 1 foot)")
        sys.exit(1)

    try:
        side_length = float(sys.argv[1])
        if side_length <= 0:
            raise ValueError("Side length must be positive")
        if side_length > 2.0:
            raise ValueError("Side length too large (max 2m for safety)")
    except ValueError as e:
        print(f"Error: Invalid side length - {e}")
        sys.exit(1)

    try:
        traverse_box(side_length)
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
