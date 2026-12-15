#!/usr/bin/env python3
# Memory profiler for rtos
# not to actually be used in the application
# might be helpful for other things
"""
profile_system.py
Profile memory, CPU, health, and system state of the Crazyflie 2.1+.

Reads:
  - Firmware version & CPU info
  - Active decks
  - FreeRTOS task stack usage (captured directly from console)
  - Storage stats (captured directly from console)
  - Battery & power state
  - Radio link quality
  - Motor health
  - Barometer / IMU health

Usage:
    python3 profile_system.py
    python3 profile_system.py --uri radio://0/80/2M
    python3 profile_system.py --output profile.csv --duration 10
"""

import argparse
import csv
import time
import logging
import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.log import LogConfig

logging.basicConfig(level=logging.ERROR)

parser = argparse.ArgumentParser(description='Crazyflie system profiler')
parser.add_argument('--uri', default='radio://0/80/2M', help='Crazyflie URI')
parser.add_argument('--output', default='profile.csv', help='Output CSV file')
parser.add_argument('--duration', type=int, default=10, help='Profile duration in seconds (default: 10)')
parser.add_argument('--rate', type=int, default=200, help='Log rate in ms (default: 200)')
args = parser.parse_args()

cflib.crtp.init_drivers()
cf = Crazyflie(rw_cache='./cache')

connected_event = False
console_lines = []
console_buffer = ""

def console_callback(text):
    global console_buffer
    console_buffer += text
    while '\n' in console_buffer:
        line, console_buffer = console_buffer.split('\n', 1)
        line = line.strip()
        if line:
            console_lines.append(line)
            print(f"  [console] {line}")

def connected(uri):
    global connected_event
    print(f"Connected to {uri}\n")
    connected_event = True

def connection_failed(uri, msg):
    print(f"Connection failed: {msg}")

def disconnected(uri):
    print(f"\nDisconnected from {uri}")

cf.connected.add_callback(connected)
cf.connection_failed.add_callback(connection_failed)
cf.disconnected.add_callback(disconnected)
cf.console.receivedChar.add_callback(console_callback)

print(f"Connecting to {args.uri}...")
cf.open_link(args.uri)

timeout = 20
while not connected_event and timeout > 0:
    time.sleep(1)
    timeout -= 1

if not connected_event:
    print("Failed to connect")
    exit(1)

time.sleep(2)

print("=" * 60)
print("STATIC SYSTEM INFO")
print("=" * 60)

def get_param(group, name):
    try:
        return cf.param.get_value(f"{group}.{name}")
    except Exception:
        return "N/A"

rev0     = get_param('firmware', 'revision0')
rev1     = get_param('firmware', 'revision1')
modified = get_param('firmware', 'modified')
print(f"Firmware:       {rev0}.{rev1} (modified={modified})")

cpu_flash = get_param('cpu', 'flash')
cpu_id0   = get_param('cpu', 'id0')
cpu_id1   = get_param('cpu', 'id1')
cpu_id2   = get_param('cpu', 'id2')
print(f"CPU Flash:      {cpu_flash} KB")
print(f"CPU ID:         {cpu_id0}-{cpu_id1}-{cpu_id2}")

print("\nActive Decks:")
decks = ['bcActiveMarker','bcAI','bcBuzzer','bcFlow','bcFlow2','bcLedRing',
         'bcLighthouse4','bcDWM1000','bcLoco','bcMultiranger','bcOA',
         'bcUSD','bcZRanger','bcZRanger2','bcColorLedBot','bcColorLedTop']
for deck in decks:
    val = get_param('deck', deck)
    if val not in ["N/A", "0", 0]:
        print(f"    {deck} = {val}")

print("\nIMU Sensors:")
for sensor in ['BMP3XX', 'AK8963', 'LPS25H']:
    val = get_param('imu_sensors', sensor)
    status = "present" if val not in ["N/A", "0", 0] else "not found"
    print(f"  {sensor}: {status}")

selftest = get_param('system', 'selftestPassed')
print(f"\nSelf Test:      {'Passed' if selftest not in ['0', 0, 'N/A'] else 'Failed'}")

low_v  = get_param('pm', 'lowVoltage')
crit_v = get_param('pm', 'criticalLowVoltage')
print(f"Battery Low:    {low_v}V  |  Critical: {crit_v}V")

# FreeRTOS task stack dump
print("\n" + "=" * 60)
print("FREERTOS TASK STACK USAGE (memory high-water marks)")
print("=" * 60)
print("Triggering taskDump...\n")

console_lines.clear()
cf.param.set_value('system.taskDump', '1')
time.sleep(3)

if console_lines:
    print("\nFull task dump output:")
    for line in console_lines:
        print(f"  {line}")
else:
    print("  No task dump output received.")

# Storage stats
print("\n" + "=" * 60)
print("STORAGE STATS")
print("=" * 60)
print("Triggering storageStats...\n")

console_lines.clear()
try:
    cf.param.set_value('system.storageStats', '1')
    time.sleep(2)
    if console_lines:
        for line in console_lines:
            print(f"  {line}")
    else:
        print("  No storage stats output received.")
except Exception as e:
    print(f"  storageStats not available: {e}")

# Live logging
print("\n" + "=" * 60)
print(f"LIVE PROFILING ({args.duration}s at {args.rate}ms intervals)")
print("=" * 60)

FIELDS = [
    'timestamp',
    'pm.vbat', 'pm.batteryLevel', 'pm.state',
    'crtp.rxRate', 'crtp.txRate', 'radio.rssi',
    # Health split into two groups
    'health.motorVarXM1', 'health.motorVarYM1',
    'health.motorVarXM2', 'health.motorVarYM2',
    'health.motorVarXM3', 'health.motorVarYM3',
    'health.motorVarXM4', 'health.motorVarYM4',
    'health.batterySag',
    'sys.canfly', 'sys.isFlying', 'sys.isTumbled',
    'supervisor.info',
    'baro.pressure', 'baro.temp', 'baro.asl',
    'stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw', 'stabilizer.thrust',
    'motor.m1', 'motor.m2', 'motor.m3', 'motor.m4',
]

current_row = {'timestamp': 0}

def make_callback(conf_name):
    def callback(timestamp, data, logconf):
        current_row['timestamp'] = round(time.time(), 3)
        current_row.update(data)
    return callback

log_configs = []

def try_add_log(name, variables, rate):
    lc = LogConfig(name=name, period_in_ms=rate)
    for var in variables:
        try:
            lc.add_variable(var, 'float')
        except Exception:
            pass
    lc.data_received_cb.add_callback(make_callback(name))
    try:
        cf.log.add_config(lc)
        lc.start()
        log_configs.append(lc)
    except Exception as e:
        print(f"  Warning: could not start log '{name}': {e}")

try_add_log('Power',   ['pm.vbat', 'pm.batteryLevel', 'pm.state'], args.rate)
try_add_log('Radio',   ['crtp.rxRate', 'crtp.txRate', 'radio.rssi'], args.rate)

# Health split into two groups of 4 to stay within 26-byte log block limit
try_add_log('Health1', [
    'health.motorVarXM1', 'health.motorVarYM1',
    'health.motorVarXM2', 'health.motorVarYM2',
], args.rate)
try_add_log('Health2', [
    'health.motorVarXM3', 'health.motorVarYM3',
    'health.motorVarXM4', 'health.motorVarYM4',
    'health.batterySag',
], args.rate)

try_add_log('Sys',     ['sys.canfly', 'sys.isFlying', 'sys.isTumbled', 'supervisor.info'], args.rate)
try_add_log('Baro',    ['baro.pressure', 'baro.temp', 'baro.asl'], args.rate)
try_add_log('Stab',    ['stabilizer.roll', 'stabilizer.pitch',
                        'stabilizer.yaw', 'stabilizer.thrust'], args.rate)
try_add_log('Motors',  ['motor.m1', 'motor.m2', 'motor.m3', 'motor.m4'], args.rate)

csv_file = open(args.output, 'w', newline='')
csv_writer = csv.DictWriter(csv_file, fieldnames=FIELDS, extrasaction='ignore')
csv_writer.writeheader()

print(f"\n{'Time':>8} | {'Batt':>7} | {'RSSI':>6} | {'RX':>6} | {'TX':>6} | {'Temp':>6} | {'Press':>8} | {'BatSag':>7} | {'canFly':>6}")
print("-" * 85)

start = time.time()
try:
    while time.time() - start < args.duration:
        time.sleep(args.rate / 1000)
        row = dict(current_row)
        csv_writer.writerow({f: row.get(f, '') for f in FIELDS})
        csv_file.flush()

        elapsed = time.time() - start
        print(
            f"{elapsed:>7.1f}s | "
            f"{row.get('pm.vbat', 0):>5.2f}V | "
            f"{row.get('radio.rssi', 0):>5.0f} | "
            f"{row.get('crtp.rxRate', 0):>5.0f} | "
            f"{row.get('crtp.txRate', 0):>5.0f} | "
            f"{row.get('baro.temp', 0):>5.1f}C | "
            f"{row.get('baro.pressure', 0):>7.1f}hPa | "
            f"{row.get('health.batterySag', 0):>6.3f}V | "
            f"{'YES' if row.get('sys.canfly', 0) else 'NO':>6}"
        )

except KeyboardInterrupt:
    print("\nStopped early.")

finally:
    for lc in log_configs:
        try:
            lc.stop()
        except Exception:
            pass
    cf.close_link()
    csv_file.close()

print(f"\n{'=' * 60}")
print(f"Profile saved to: {args.output}")
print(f"{'=' * 60}")

