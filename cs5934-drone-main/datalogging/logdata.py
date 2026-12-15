#!/usr/bin/env python3
# external logging not integrated
"""
log_sensors.py
Log sensor data from the Crazyflie 2.1+ over Crazyradio.
Logs barometer, IMU, and estimated state to CSV and prints live to terminal.

Usage:
    python3 log_sensors.py
    python3 log_sensors.py --uri radio://0/80/2M
    python3 log_sensors.py --output my_flight.csv
"""

import argparse
import csv
import time
import logging
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig

logging.basicConfig(level=logging.ERROR)

parser = argparse.ArgumentParser(description='Crazyflie sensor data logger')
parser.add_argument('--uri', default='radio://0/80/2M', help='Crazyflie URI (default: radio://0/80/2M)')
parser.add_argument('--output', default='sensor_log.csv', help='Output CSV file (default: sensor_log.csv)')
parser.add_argument('--rate', type=int, default=100, help='Log rate in ms (default: 100)')
args = parser.parse_args()

cflib.crtp.init_drivers()
cf = Crazyflie(rw_cache='./cache')

connected_event = False
csv_file = None
csv_writer = None

# CSV columns
FIELDS = [
    'timestamp',
    'baro.pressure',
    'baro.temp',
    'baro.asl',
    'acc.x', 'acc.y', 'acc.z',
    'gyro.x', 'gyro.y', 'gyro.z',
    'mag.x', 'mag.y', 'mag.z',
    'stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw',
    'stabilizer.thrust',
    'pm.vbat',         # battery voltage
    'pm.batteryLevel', # battery %
]

def log_callback(timestamp, data, logconf):
    row = {'timestamp': time.time()}
    row.update(data)
    csv_writer.writerow({f: row.get(f, '') for f in FIELDS})
    csv_file.flush()

    # Pretty print to terminal
    print(
        f"t={row['timestamp']:.2f} | "
        f"P={data.get('baro.pressure', 0):.1f}hPa "
        f"T={data.get('baro.temp', 0):.1f}°C "
        f"Alt={data.get('baro.asl', 0):.2f}m | "
        f"Roll={data.get('stabilizer.roll', 0):.1f}° "
        f"Pitch={data.get('stabilizer.pitch', 0):.1f}° "
        f"Yaw={data.get('stabilizer.yaw', 0):.1f}° | "
        f"Batt={data.get('pm.vbat', 0):.2f}V ({data.get('pm.batteryLevel', 0):.0f}%)"
    )

def connected(uri):
    global connected_event
    print(f"Connected to {uri}")
    connected_event = True

    # Barometer
    log_baro = LogConfig(name='Baro', period_in_ms=args.rate)
    log_baro.add_variable('baro.pressure', 'float')
    log_baro.add_variable('baro.temp', 'float')
    log_baro.add_variable('baro.asl', 'float')

    # IMU
    log_imu = LogConfig(name='IMU', period_in_ms=args.rate)
    log_imu.add_variable('acc.x', 'float')
    log_imu.add_variable('acc.y', 'float')
    log_imu.add_variable('acc.z', 'float')
    log_imu.add_variable('gyro.x', 'float')
    log_imu.add_variable('gyro.y', 'float')
    log_imu.add_variable('gyro.z', 'float')

    # Magnetometer
    log_mag = LogConfig(name='Mag', period_in_ms=args.rate)
    log_mag.add_variable('mag.x', 'float')
    log_mag.add_variable('mag.y', 'float')
    log_mag.add_variable('mag.z', 'float')

    # Stabilizer + battery
    log_stab = LogConfig(name='Stab', period_in_ms=args.rate)
    log_stab.add_variable('stabilizer.roll', 'float')
    log_stab.add_variable('stabilizer.pitch', 'float')
    log_stab.add_variable('stabilizer.yaw', 'float')
    log_stab.add_variable('stabilizer.thrust', 'float')
    log_stab.add_variable('pm.vbat', 'float')
    log_stab.add_variable('pm.batteryLevel', 'float')

    for log_conf in [log_baro, log_imu, log_mag, log_stab]:
        log_conf.data_received_cb.add_callback(log_callback)
        try:
            cf.log.add_config(log_conf)
            log_conf.start()
        except Exception as e:
            print(f"Warning: could not start {log_conf.name}: {e}")

def connection_failed(uri, msg):
    print(f"Connection failed: {msg}")

def disconnected(uri):
    print(f"\nDisconnected from {uri}")

cf.connected.add_callback(connected)
cf.connection_failed.add_callback(connection_failed)
cf.disconnected.add_callback(disconnected)

# Open CSV
csv_file = open(args.output, 'w', newline='')
csv_writer = csv.DictWriter(csv_file, fieldnames=FIELDS)
csv_writer.writeheader()
print(f"Logging to {args.output}")

print(f"Connecting to {args.uri}...")
cf.open_link(args.uri)

timeout = 20
while not connected_event and timeout > 0:
    time.sleep(1)
    timeout -= 1

if not connected_event:
    print("Failed to connect")
    csv_file.close()
    exit(1)

print("Logging... press Ctrl+C to stop.\n")
try:
    while True:
        time.sleep(0.1)
except KeyboardInterrupt:
    print("\nStopping...")
finally:
    cf.close_link()
    csv_file.close()
    print(f"Data saved to {args.output}")
