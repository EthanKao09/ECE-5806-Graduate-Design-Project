import socket
import struct
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, render_template, Response, request, jsonify

stream_bp = Blueprint('stream', __name__)

# AI-Deck defaults
DECK_IP = '192.168.4.1'
DECK_PORT = 5000

# Shared state
_frame_lock = threading.Lock()
_current_frame = None  # JPEG bytes
_stream_thread = None
_streaming = False
_connect_event = threading.Event()
_connect_error = None


def _rx_bytes(sock, size):
    data = bytearray()
    while len(data) < size:
        chunk = sock.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Socket closed")
        data.extend(chunk)
    return data


def _stream_worker(ip, port):
    global _current_frame, _streaming, _connect_error

    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(5)
    try:
        sock.connect((ip, port))
        print(f"[stream] Connected to AI-Deck at {ip}:{port}")
        _connect_error = None
        _connect_event.set()

        while _streaming:
            try:
                packetInfoRaw = _rx_bytes(sock, 4)
                [length, routing, function] = struct.unpack('<HBB', packetInfoRaw)

                imgHeader = _rx_bytes(sock, length - 2)
                [magic, width, height, depth, fmt, size] = struct.unpack('<BHHBBI', imgHeader)

                if magic != 0xBC:
                    continue

                imgStream = bytearray()
                while len(imgStream) < size:
                    packetInfoRaw = _rx_bytes(sock, 4)
                    [length, dst, src] = struct.unpack('<HBB', packetInfoRaw)
                    chunk = _rx_bytes(sock, length - 2)
                    imgStream.extend(chunk)

                # Decode to a cv2 image
                if fmt == 0:
                    bayer_img = np.frombuffer(imgStream, dtype=np.uint8)
                    bayer_img.shape = (244, 324)
                    img = cv2.cvtColor(bayer_img, cv2.COLOR_BayerBG2BGR)
                else:
                    nparr = np.frombuffer(imgStream, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None:
                    _, jpeg = cv2.imencode('.jpg', img)
                    with _frame_lock:
                        _current_frame = jpeg.tobytes()

            except socket.timeout:
                continue

    except Exception as e:
        print(f"[stream] Error: {e}")
        _connect_error = str(e)
        _connect_event.set()
    finally:
        sock.close()
        _streaming = False
        print("[stream] Disconnected")


def _generate_mjpeg():
    """Yield MJPEG frames for the browser."""
    while _streaming:
        with _frame_lock:
            frame = _current_frame

        if frame is None:
            time.sleep(0.05)
            continue

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n'
        )
        time.sleep(0.03)  # ~30 fps cap


@stream_bp.route("/stream")
def stream_page():
    return render_template("stream.html", streaming=_streaming)


@stream_bp.route("/stream/start", methods=["POST"])
def stream_start():
    global _stream_thread, _streaming

    if _streaming:
        return jsonify(status="already running")

    ip = request.form.get("ip", DECK_IP).strip()
    port = int(request.form.get("port", DECK_PORT))

    _connect_event.clear()
    _streaming = True
    _stream_thread = threading.Thread(target=_stream_worker, args=(ip, port), daemon=True)
    _stream_thread.start()

    # Wait for actual connection result (up to 10s)
    _connect_event.wait(timeout=10)

    if _connect_error:
        _streaming = False
        return jsonify(status="error", error=_connect_error)

    if not _connect_event.is_set():
        _streaming = False
        return jsonify(status="error", error="Connection timed out")

    return jsonify(status="connected")


@stream_bp.route("/stream/stop", methods=["POST"])
def stream_stop():
    global _streaming
    _streaming = False
    return jsonify(status="stopped")


@stream_bp.route("/stream/feed")
def stream_feed():
    return Response(
        _generate_mjpeg(),
        mimetype='multipart/x-mixed-replace; boundary=frame'
    )
