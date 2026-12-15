#!/usr/bin/env python3
"""
Crazyflie Dashboard — standalone GUI application.
Streams live telemetry (position, attitude, temperature, battery, range)
and provides interactive flight controls. Auto-logs sensor data to CSV
per trip, and provides trip history visualization with matplotlib graphs.
"""

import sys
import os
import csv
import time
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from datetime import datetime

import matplotlib
matplotlib.use('TkAgg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import pandas as pd

import cflib.crtp
from cflib.crazyflie import Crazyflie
from cflib.crazyflie.syncCrazyflie import SyncCrazyflie
from cflib.crazyflie.log import LogConfig
from cflib.positioning.motion_commander import MotionCommander

# Add project root so we can import flight scripts
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

URI = 'radio://0/80/2M/E7E7E7E7E7'
HOVER_HEIGHT = 0.5
VELOCITY = 0.2
TRIPS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'trips')

# Matplotlib dark theme matching the dashboard
PLOT_RC = {
    'figure.facecolor': '#1e1e2e',
    'axes.facecolor': '#11111b',
    'axes.edgecolor': '#45475a',
    'axes.labelcolor': '#cdd6f4',
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'text.color': '#cdd6f4',
    'xtick.color': '#bac2de',
    'ytick.color': '#bac2de',
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'grid.color': '#313244',
    'grid.alpha': 0.5,
    'grid.linewidth': 0.5,
    'lines.linewidth': 1.2,
    'legend.fontsize': 8,
    'legend.facecolor': '#1e1e2e',
    'legend.edgecolor': '#45475a',
}
PLOT_COLORS = ['#89b4fa', '#a6e3a1', '#f38ba8', '#fab387', '#cba6f7', '#f9e2af']


# ============================================================================
# TripLogger — auto-logs sensor data to timestamped CSV
# ============================================================================

class TripLogger:
    """Manages writing telemetry data to a timestamped CSV file."""

    FIELDS = [
        'timestamp',
        'stateEstimate.x', 'stateEstimate.y', 'stateEstimate.z',
        'stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw',
        'baro.pressure', 'baro.temp', 'baro.asl',
        'pm.vbat', 'pm.batteryLevel',
        'acc.x', 'acc.y', 'acc.z',
        'gyro.x', 'gyro.y', 'gyro.z',
    ]

    def __init__(self, trips_dir):
        self.trips_dir = trips_dir
        os.makedirs(trips_dir, exist_ok=True)
        self._file = None
        self._writer = None
        self._current_row = {}
        self.current_filename = None

    def start(self):
        fname = f"trip_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
        self.current_filename = fname
        path = os.path.join(self.trips_dir, fname)
        self._file = open(path, 'w', newline='')
        self._writer = csv.DictWriter(self._file, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._current_row = {}

    def log_data(self, data: dict):
        """Accumulate data from a callback into the current row."""
        self._current_row.update(data)

    def flush_row(self):
        """Write accumulated row to CSV."""
        if self._writer and self._current_row:
            self._current_row['timestamp'] = time.time()
            self._writer.writerow({f: self._current_row.get(f, '') for f in self.FIELDS})
            self._file.flush()
            self._current_row = {}

    def stop(self):
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None
            self.current_filename = None


# ============================================================================
# TripViewer — Trip History tab with matplotlib graphs
# ============================================================================

class TripViewer:
    """Manages the Trip History tab: trip selection and matplotlib graphs."""

    # 'position' is handled specially as X vs Y top-down trace
    GRAPH_OPTIONS = [
        ('position', 'Flight Path (Top-Down)', [], [], ''),
        ('attitude', 'Attitude (Roll/Pitch/Yaw)', ['stabilizer.roll', 'stabilizer.pitch', 'stabilizer.yaw'],
         ['Roll', 'Pitch', 'Yaw'], 'Angle (deg)'),
        ('temperature', 'Temperature', ['baro.temp'],
         ['Temp'], 'Temperature (\u00b0C)'),
        ('pressure', 'Pressure', ['baro.pressure'],
         ['Pressure'], 'Pressure (hPa)'),
        ('battery', 'Battery', ['pm.vbat', 'pm.batteryLevel'],
         ['Voltage (V)', 'Level (%)'], 'Battery'),
        ('acceleration', 'Acceleration', ['acc.x', 'acc.y', 'acc.z'],
         ['Acc X', 'Acc Y', 'Acc Z'], 'Acceleration (g)'),
    ]

    def __init__(self, parent_frame, trips_dir):
        self.parent = parent_frame
        self.trips_dir = trips_dir
        self._df = None
        self._canvas = None
        self._figure = None

        self._build_ui()

    def _build_ui(self):
        # Top bar: trip selector + refresh
        top = tk.Frame(self.parent, bg="#1e1e2e")
        top.pack(fill=tk.X, padx=10, pady=(10, 5))

        tk.Label(top, text="Select Trip:", bg="#1e1e2e", fg="#cdd6f4",
                 font=("Helvetica", 11)).pack(side=tk.LEFT, padx=(0, 5))

        self.trip_var = tk.StringVar()
        self.trip_combo = ttk.Combobox(top, textvariable=self.trip_var, state="readonly",
                                       width=35, font=("Courier", 10))
        self.trip_combo.pack(side=tk.LEFT, padx=(0, 8))
        self.trip_combo.bind("<<ComboboxSelected>>", lambda e: self._load_trip())

        ttk.Button(top, text="Refresh", command=self._refresh_trips).pack(side=tk.LEFT, padx=3)

        # Checkbox row
        chk_frame = tk.Frame(self.parent, bg="#1e1e2e")
        chk_frame.pack(fill=tk.X, padx=10, pady=(0, 5))

        self.graph_vars = {}
        for i, (key, label, _, _, _) in enumerate(self.GRAPH_OPTIONS):
            var = tk.BooleanVar(value=(i < 4))  # default: first 4 checked
            self.graph_vars[key] = var
            cb = tk.Checkbutton(chk_frame, text=label, variable=var, bg="#1e1e2e",
                                fg="#cdd6f4", selectcolor="#313244", activebackground="#1e1e2e",
                                activeforeground="#cdd6f4", font=("Helvetica", 10),
                                command=self._redraw_graphs)
            cb.pack(side=tk.LEFT, padx=(0, 12))

        # Graph area (scrollable)
        self.graph_frame = tk.Frame(self.parent, bg="#1e1e2e")
        self.graph_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        # Placeholder label
        self._placeholder = tk.Label(self.graph_frame, text="Select a trip to view graphs",
                                     bg="#1e1e2e", fg="#585b70", font=("Helvetica", 14))
        self._placeholder.pack(expand=True)

        self._refresh_trips()

    def _refresh_trips(self):
        os.makedirs(self.trips_dir, exist_ok=True)
        files = sorted(
            [f for f in os.listdir(self.trips_dir) if f.endswith('.csv')],
            reverse=True
        )
        self.trip_combo['values'] = files
        if files and not self.trip_var.get():
            self.trip_var.set(files[0])

    def _load_trip(self):
        fname = self.trip_var.get()
        if not fname:
            return
        path = os.path.join(self.trips_dir, fname)
        try:
            self._df = pd.read_csv(path)
            if 'timestamp' in self._df.columns and len(self._df) > 0:
                t0 = self._df['timestamp'].iloc[0]
                self._df['time_s'] = self._df['timestamp'] - t0
        except Exception as e:
            self._df = None
            self._show_error(f"Error loading trip: {e}")
            return
        self._redraw_graphs()

    def _redraw_graphs(self):
        if self._df is None or self._df.empty:
            return

        # Remove old canvas
        if self._canvas:
            self._canvas.get_tk_widget().destroy()
            self._canvas = None
        if self._placeholder:
            self._placeholder.destroy()
            self._placeholder = None

        # Determine which graphs to show
        selected = [(key, label, cols, legends, ylabel)
                    for key, label, cols, legends, ylabel in self.GRAPH_OPTIONS
                    if self.graph_vars.get(key, tk.BooleanVar(value=False)).get()]

        if not selected:
            lbl = tk.Label(self.graph_frame, text="Select at least one graph",
                           bg="#1e1e2e", fg="#585b70", font=("Helvetica", 12))
            lbl.pack(expand=True)
            self._placeholder = lbl
            return

        n = len(selected)
        with matplotlib.rc_context(PLOT_RC):
            fig = Figure(figsize=(9, max(2.8 * n, 4)), dpi=100)
            fig.set_tight_layout(True)

            time_col = 'time_s' if 'time_s' in self._df.columns else 'timestamp'

            for idx, (key, label, cols, legends, ylabel) in enumerate(selected):
                ax = fig.add_subplot(n, 1, idx + 1)

                if key == 'position':
                    # Special: top-down X vs Y trace with grid
                    x_col = 'stateEstimate.x'
                    y_col = 'stateEstimate.y'
                    if x_col in self._df.columns and y_col in self._df.columns:
                        x = pd.to_numeric(self._df[x_col], errors='coerce')
                        y = pd.to_numeric(self._df[y_col], errors='coerce')
                        ax.plot(x, y, color=PLOT_COLORS[0], linewidth=1.5)
                        # Start and end markers
                        ax.plot(x.iloc[0], y.iloc[0], 'o', color=PLOT_COLORS[1],
                                markersize=8, label='Start')
                        ax.plot(x.iloc[-1], y.iloc[-1], 's', color=PLOT_COLORS[2],
                                markersize=8, label='End')
                    ax.set_xlabel('X (m)')
                    ax.set_ylabel('Y (m)')
                    ax.set_aspect('equal', adjustable='datalim')
                    ax.legend(loc='upper right')
                    ax.grid(True)
                    ax.set_title(label, fontsize=10, color='#89b4fa')
                else:
                    for ci, col in enumerate(cols):
                        if col in self._df.columns:
                            data = pd.to_numeric(self._df[col], errors='coerce')
                            ax.plot(self._df[time_col], data,
                                    color=PLOT_COLORS[ci % len(PLOT_COLORS)],
                                    label=legends[ci])
                    ax.set_ylabel(ylabel)
                    ax.set_xlabel('Time (s)' if idx == n - 1 else '')
                    ax.legend(loc='upper right')
                    ax.grid(True)
                    ax.set_title(label, fontsize=10, color='#89b4fa')

        self._figure = fig
        self._canvas = FigureCanvasTkAgg(fig, master=self.graph_frame)
        self._canvas.draw()
        widget = self._canvas.get_tk_widget()
        widget.configure(bg="#1e1e2e", highlightthickness=0)
        widget.pack(fill=tk.BOTH, expand=True)

    def _show_error(self, msg):
        if self._placeholder:
            self._placeholder.destroy()
        self._placeholder = tk.Label(self.graph_frame, text=msg,
                                     bg="#1e1e2e", fg="#f38ba8", font=("Helvetica", 11))
        self._placeholder.pack(expand=True)


# ============================================================================
# Main Dashboard
# ============================================================================

class CrazyflieDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Crazyflie Dashboard")
        self.root.geometry("1050x800")
        self.root.configure(bg="#1e1e2e")
        self.root.resizable(True, True)

        self.scf = None
        self.mc = None
        self.connected = False
        self.flying = False
        self._flight_thread = None

        # Trip logger
        self.trip_logger = None

        # Telemetry state
        self.telem = {
            "x": 0.0, "y": 0.0, "z": 0.0,
            "roll": 0.0, "pitch": 0.0, "yaw": 0.0,
            "vbat": 0.0, "temp": 0.0,
            "zrange": 0.0, "pressure": 0.0,
            "asl": 0.0, "battery_pct": 0.0,
        }
        # Position history for the canvas trail
        self.pos_history = []

        self._build_ui()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Header.TLabel", font=("Helvetica", 18, "bold"),
                        background="#1e1e2e", foreground="#cdd6f4")
        style.configure("Telem.TLabel", font=("Courier", 13),
                        background="#1e1e2e", foreground="#a6e3a1")
        style.configure("Status.TLabel", font=("Helvetica", 11),
                        background="#1e1e2e", foreground="#f38ba8")
        style.configure("Big.TButton", font=("Helvetica", 11), padding=6)

        # Notebook tab styling
        style.configure("TNotebook", background="#1e1e2e", borderwidth=0)
        style.configure("TNotebook.Tab", background="#313244", foreground="#cdd6f4",
                        font=("Helvetica", 11, "bold"), padding=[14, 6])
        style.map("TNotebook.Tab",
                  background=[("selected", "#45475a")],
                  foreground=[("selected", "#89b4fa")])

        # Header
        ttk.Label(self.root, text="Crazyflie Dashboard", style="Header.TLabel").pack(pady=(10, 2))
        self.status_var = tk.StringVar(value="Disconnected")
        ttk.Label(self.root, textvariable=self.status_var, style="Status.TLabel").pack()

        # Notebook (tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # --- Live Tab ---
        self.live_frame = tk.Frame(self.notebook, bg="#1e1e2e")
        self.notebook.add(self.live_frame, text="  Live  ")

        # --- Trip History Tab ---
        self.history_frame = tk.Frame(self.notebook, bg="#1e1e2e")
        self.notebook.add(self.history_frame, text="  Trip History  ")

        self._build_live_tab()
        self._build_history_tab()

    def _build_live_tab(self):
        """Build the live telemetry + controls tab (existing UI)."""
        # Main content — left: telemetry, right: position canvas
        main = tk.Frame(self.live_frame, bg="#1e1e2e")
        main.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        # --- Left panel: telemetry labels ---
        left = tk.Frame(main, bg="#1e1e2e", width=340)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        self.telem_vars = {}
        sections = [
            ("Position", [("X", "x", "m"), ("Y", "y", "m"), ("Z", "z", "m")]),
            ("Attitude", [("Roll", "roll", "\u00b0"), ("Pitch", "pitch", "\u00b0"), ("Yaw", "yaw", "\u00b0")]),
            ("Sensors", [("Battery", "vbat", "V"), ("Batt %", "battery_pct", "%"),
                         ("Temp", "temp", "\u00b0C"), ("Pressure", "pressure", "hPa"),
                         ("Altitude", "asl", "m"), ("Z-Range", "zrange", "mm")]),
        ]
        for section_name, fields in sections:
            sf = tk.LabelFrame(left, text=section_name, bg="#1e1e2e", fg="#89b4fa",
                               font=("Helvetica", 12, "bold"), padx=8, pady=4)
            sf.pack(fill=tk.X, pady=4)
            for label, key, unit in fields:
                row = tk.Frame(sf, bg="#1e1e2e")
                row.pack(fill=tk.X)
                tk.Label(row, text=f"{label}:", bg="#1e1e2e", fg="#bac2de",
                         font=("Courier", 12), width=10, anchor="w").pack(side=tk.LEFT)
                var = tk.StringVar(value=f"0.00 {unit}")
                self.telem_vars[key] = (var, unit)
                tk.Label(row, textvariable=var, bg="#1e1e2e", fg="#a6e3a1",
                         font=("Courier", 13, "bold"), anchor="e").pack(side=tk.RIGHT)

        # --- Right panel: position canvas ---
        right = tk.Frame(main, bg="#1e1e2e")
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        tk.Label(right, text="Position (top-down X/Y)", bg="#1e1e2e", fg="#89b4fa",
                 font=("Helvetica", 11, "bold")).pack()
        self.canvas = tk.Canvas(right, bg="#11111b", highlightthickness=1,
                                highlightbackground="#45475a")
        self.canvas.pack(fill=tk.BOTH, expand=True, pady=4)

        # --- Bottom: controls ---
        ctrl = tk.Frame(self.live_frame, bg="#1e1e2e")
        ctrl.pack(fill=tk.X, padx=10, pady=(0, 5))

        self.btn_connect = ttk.Button(ctrl, text="Connect", style="Big.TButton",
                                      command=self._on_connect)
        self.btn_connect.pack(side=tk.LEFT, padx=3)

        self.btn_takeoff = ttk.Button(ctrl, text="Take Off", style="Big.TButton",
                                      command=self._on_takeoff, state=tk.DISABLED)
        self.btn_takeoff.pack(side=tk.LEFT, padx=3)

        self.btn_land = ttk.Button(ctrl, text="Land", style="Big.TButton",
                                   command=self._on_land, state=tk.DISABLED)
        self.btn_land.pack(side=tk.LEFT, padx=3)

        self.btn_box = ttk.Button(ctrl, text="Fly Box (0.3m)", style="Big.TButton",
                                  command=self._on_box, state=tk.DISABLED)
        self.btn_box.pack(side=tk.LEFT, padx=3)

        self.btn_scan = ttk.Button(ctrl, text="Scan 360\u00b0", style="Big.TButton",
                                   command=self._on_scan, state=tk.DISABLED)
        self.btn_scan.pack(side=tk.LEFT, padx=3)

        ttk.Button(ctrl, text="Clear Trail", style="Big.TButton",
                   command=self._clear_trail).pack(side=tk.RIGHT, padx=3)

        # Recording indicator
        self.rec_var = tk.StringVar(value="")
        tk.Label(ctrl, textvariable=self.rec_var, bg="#1e1e2e", fg="#f38ba8",
                 font=("Helvetica", 10, "bold")).pack(side=tk.RIGHT, padx=10)

        # Log console
        self.log_text = tk.Text(self.live_frame, height=5, bg="#11111b", fg="#cdd6f4",
                                font=("Courier", 10), state=tk.DISABLED,
                                borderwidth=0)
        self.log_text.pack(fill=tk.X, padx=10, pady=(0, 10))

    def _build_history_tab(self):
        """Build the trip history visualization tab."""
        self.trip_viewer = TripViewer(self.history_frame, TRIPS_DIR)

    def log(self, msg):
        self.root.after(0, self._append_log, msg)

    def _append_log(self, msg):
        self.log_text.configure(state=tk.NORMAL)
        self.log_text.insert(tk.END, f"[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.configure(state=tk.DISABLED)

    # --------------------------------------------------------- Connection
    def _on_connect(self):
        if self.connected:
            self._disconnect()
        else:
            threading.Thread(target=self._connect, daemon=True).start()

    def _connect(self):
        self.log("Initializing drivers...")
        cflib.crtp.init_drivers()
        self.log(f"Connecting to {URI}...")
        self._set_status("Connecting...")

        try:
            cf = Crazyflie(rw_cache='./cache')
            self.scf = SyncCrazyflie(URI, cf=cf)
            self.scf.open_link()
            self.connected = True
            self._set_status("Connected")
            self.log("Connected!")

            # Start trip logging
            self.trip_logger = TripLogger(TRIPS_DIR)
            self.trip_logger.start()
            self.log(f"Recording trip: {self.trip_logger.current_filename}")
            self.root.after(0, lambda: self.rec_var.set("REC"))

            self.root.after(0, self._enable_controls)
            self._start_logging()
        except Exception as e:
            self.log(f"Connection failed: {e}")
            self._set_status("Disconnected")

    def _disconnect(self):
        if self.flying:
            self.log("Land before disconnecting!")
            return
        self.connected = False

        # Stop trip logging
        if self.trip_logger:
            self.trip_logger.stop()
            self.log("Trip log saved.")
            self.trip_logger = None
            self.root.after(0, lambda: self.rec_var.set(""))

        if self.scf:
            try:
                self.scf.close_link()
            except Exception:
                pass
            self.scf = None
        self._set_status("Disconnected")
        self.log("Disconnected.")
        self.root.after(0, self._disable_controls)

        # Refresh trip list in history tab
        self.root.after(100, self.trip_viewer._refresh_trips)

    def _set_status(self, text):
        self.root.after(0, lambda: self.status_var.set(text))
        self.root.after(0, lambda: (
            self.btn_connect.configure(text="Disconnect" if "Connected" in text else "Connect")
        ))

    def _enable_controls(self):
        for b in (self.btn_takeoff, self.btn_box, self.btn_scan):
            b.configure(state=tk.NORMAL)

    def _disable_controls(self):
        for b in (self.btn_takeoff, self.btn_land, self.btn_box, self.btn_scan):
            b.configure(state=tk.DISABLED)

    # --------------------------------------------------------- Telemetry
    def _start_logging(self):
        cf = self.scf.cf

        # Position + attitude (100ms)
        lg_state = LogConfig(name='State', period_in_ms=100)
        lg_state.add_variable('stateEstimate.x', 'float')
        lg_state.add_variable('stateEstimate.y', 'float')
        lg_state.add_variable('stateEstimate.z', 'float')
        lg_state.add_variable('stabilizer.roll', 'float')
        lg_state.add_variable('stabilizer.pitch', 'float')
        lg_state.add_variable('stabilizer.yaw', 'float')
        cf.log.add_config(lg_state)
        lg_state.data_received_cb.add_callback(self._on_state_data)
        lg_state.start()

        # Battery + barometer (500ms)
        lg_sensors = LogConfig(name='Sensors', period_in_ms=500)
        lg_sensors.add_variable('pm.vbat', 'float')
        lg_sensors.add_variable('pm.batteryLevel', 'float')
        lg_sensors.add_variable('baro.temp', 'float')
        lg_sensors.add_variable('baro.pressure', 'float')
        lg_sensors.add_variable('baro.asl', 'float')
        lg_sensors.add_variable('range.zrange', 'uint16_t')
        cf.log.add_config(lg_sensors)
        lg_sensors.data_received_cb.add_callback(self._on_sensor_data)
        lg_sensors.start()

        # IMU — accelerometer + gyroscope (100ms)
        lg_imu = LogConfig(name='IMU', period_in_ms=100)
        lg_imu.add_variable('acc.x', 'float')
        lg_imu.add_variable('acc.y', 'float')
        lg_imu.add_variable('acc.z', 'float')
        lg_imu.add_variable('gyro.x', 'float')
        lg_imu.add_variable('gyro.y', 'float')
        lg_imu.add_variable('gyro.z', 'float')
        cf.log.add_config(lg_imu)
        lg_imu.data_received_cb.add_callback(self._on_imu_data)
        lg_imu.start()

        # Start UI refresh loop
        self._refresh_ui()

    def _on_state_data(self, _ts, data, _logconf):
        self.telem["x"] = data["stateEstimate.x"]
        self.telem["y"] = data["stateEstimate.y"]
        self.telem["z"] = data["stateEstimate.z"]
        self.telem["roll"] = data["stabilizer.roll"]
        self.telem["pitch"] = data["stabilizer.pitch"]
        self.telem["yaw"] = data["stabilizer.yaw"]
        self.pos_history.append((self.telem["x"], self.telem["y"]))
        if len(self.pos_history) > 2000:
            self.pos_history = self.pos_history[-1000:]

        # Log to CSV (state is the "flush trigger" since it's fastest)
        if self.trip_logger:
            self.trip_logger.log_data(data)
            self.trip_logger.flush_row()

    def _on_sensor_data(self, _ts, data, _logconf):
        self.telem["vbat"] = data["pm.vbat"]
        self.telem["battery_pct"] = data["pm.batteryLevel"]
        self.telem["temp"] = data["baro.temp"]
        self.telem["pressure"] = data["baro.pressure"]
        self.telem["asl"] = data["baro.asl"]
        self.telem["zrange"] = data["range.zrange"]

        if self.trip_logger:
            self.trip_logger.log_data(data)

    def _on_imu_data(self, _ts, data, _logconf):
        if self.trip_logger:
            self.trip_logger.log_data(data)

    def _refresh_ui(self):
        if not self.connected:
            return
        # Update labels
        for key, (var, unit) in self.telem_vars.items():
            val = self.telem[key]
            if key == "zrange":
                var.set(f"{val:.0f} {unit}")
            elif key in ("roll", "pitch", "yaw"):
                var.set(f"{val:+.1f} {unit}")
            elif key == "battery_pct":
                var.set(f"{val:.0f} {unit}")
            elif key == "pressure":
                var.set(f"{val:.1f} {unit}")
            else:
                var.set(f"{val:.3f} {unit}")

        # Redraw position canvas
        self._draw_trail()

        self.root.after(100, self._refresh_ui)

    def _draw_trail(self):
        c = self.canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 10 or h < 10:
            return

        cx, cy = w // 2, h // 2
        scale = min(w, h) / 4.0  # 1 meter = scale pixels

        # Grid
        for i in range(-2, 3):
            px = cx + int(i * scale)
            py = cy + int(i * scale)
            c.create_line(px, 0, px, h, fill="#313244", dash=(2, 4))
            c.create_line(0, py, w, py, fill="#313244", dash=(2, 4))

        # Origin crosshair
        c.create_line(cx - 8, cy, cx + 8, cy, fill="#585b70")
        c.create_line(cx, cy - 8, cx, cy + 8, fill="#585b70")

        # Trail
        pts = self.pos_history[-500:]
        if len(pts) >= 2:
            coords = []
            for x, y in pts:
                coords.append(cx + x * scale)
                coords.append(cy - y * scale)  # invert Y
            c.create_line(*coords, fill="#89b4fa", width=1.5, smooth=True)

        # Current position dot
        if pts:
            x, y = pts[-1]
            px = cx + x * scale
            py = cy - y * scale
            c.create_oval(px - 5, py - 5, px + 5, py + 5, fill="#f38ba8", outline="")

    def _clear_trail(self):
        self.pos_history.clear()

    # --------------------------------------------------------- Flight controls
    def _run_flight(self, fn):
        """Run a flight function in a background thread."""
        if self._flight_thread and self._flight_thread.is_alive():
            self.log("A flight is already in progress.")
            return

        def wrapper():
            self.flying = True
            self.root.after(0, lambda: self.btn_land.configure(state=tk.NORMAL))
            self.root.after(0, lambda: self.btn_takeoff.configure(state=tk.DISABLED))
            try:
                fn()
            except Exception as e:
                self.log(f"Flight error: {e}")
            finally:
                self.flying = False
                self.mc = None
                self.root.after(0, lambda: self.btn_land.configure(state=tk.DISABLED))
                self.root.after(0, lambda: self.btn_takeoff.configure(state=tk.NORMAL))

        self._flight_thread = threading.Thread(target=wrapper, daemon=True)
        self._flight_thread.start()

    def _on_takeoff(self):
        if not self.connected:
            return

        def fly():
            self.log(f"Taking off to {HOVER_HEIGHT}m...")
            self.mc = MotionCommander(self.scf, default_height=HOVER_HEIGHT)
            self.mc.take_off()
            self.log("Hovering. Press Land when ready.")
            while self.flying:
                time.sleep(0.1)

        self._run_flight(fly)

    def _on_land(self):
        if self.mc:
            self.log("Landing...")
            try:
                self.mc.land()
            except Exception as e:
                self.log(f"Land error: {e}")
            self.flying = False

    def _on_box(self):
        if not self.connected:
            return
        side = 0.3

        def fly():
            self.log(f"Flying box pattern ({side}m sides)...")
            with MotionCommander(self.scf, default_height=HOVER_HEIGHT) as mc:
                time.sleep(1)
                mc.forward(side, velocity=VELOCITY)
                time.sleep(0.5)
                mc.left(side, velocity=VELOCITY)
                time.sleep(0.5)
                mc.back(side, velocity=VELOCITY)
                time.sleep(0.5)
                mc.right(side, velocity=VELOCITY)
                time.sleep(0.5)
                self.log("Box complete, landing...")
            self.log("Landed.")

        self._run_flight(fly)

    def _on_scan(self):
        if not self.connected:
            return

        def fly():
            self.log("Starting 360\u00b0 scan...")
            with MotionCommander(self.scf, default_height=HOVER_HEIGHT) as mc:
                time.sleep(1)
                self.log("Rotating 360\u00b0...")
                mc.turn_left(360, rate=72)
                self.log("Scan complete, landing...")
            self.log("Landed.")

        self._run_flight(fly)

    # --------------------------------------------------------- Cleanup
    def on_close(self):
        if self.flying:
            if not messagebox.askokcancel("Confirm", "Drone is flying! Land and quit?"):
                return
            self._on_land()
            time.sleep(2)
        if self.connected:
            self._disconnect()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = CrazyflieDashboard(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()


if __name__ == "__main__":
    main()
