"""flow.py -- shared helpers for the board runs (team 25): find ports, open, stream safely, save results."""
import json
import os
import time

import numpy as np
import serial.tools.list_ports

from board_link import Board

ROOT = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(RES, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

ESPRESSIF_VID = 0x303A                       # native USB of the ESP32-S3 ("USB" port)
BRIDGE_VIDS = {0x10C4, 0x1A86, 0x0403}       # CP210x, CH34x, FTDI: the USB-UART bridge ("COM" port)


def find_ports():
    """(usb_port, com_port) found by USB vendor id; either may be None."""
    usb = com = None
    for p in serial.tools.list_ports.comports():
        if p.vid == ESPRESSIF_VID:
            usb = usb or p.device
        elif p.vid in BRIDGE_VIDS:
            com = com or p.device
    # macOS lists each port twice (/dev/tty.* and /dev/cu.*); cu.* is the one to open
    fix = lambda d: d.replace("/dev/tty.", "/dev/cu.") if d else d
    return fix(usb), fix(com)


def open_board(port, baud=921600, tries=15):
    """Open and wait until the board answers PING (opening a port can reset the board)."""
    b = Board(port, baud, timeout=1.0)
    for _ in range(tries):
        try:
            if b.ping():
                b.ser.timeout = 5.0
                return b
        except TimeoutError:
            pass
        b.ser.reset_input_buffer()
        time.sleep(0.3)
    b.close()
    if baud != 2_000_000 and tries > 2:
        # the COM port may still be at 2 Mbaud from an earlier run (the board only resets it on reboot)
        b = open_board(port, 2_000_000, tries=2)
        b.set_baud(baud)
        return b
    raise RuntimeError(f"no PONG from {port} at {baud} baud (sketch flashed? right port? press RST)")


def resync(b):
    """After a stream that ended badly: drain whatever the board still sends, then PING until it answers."""
    old = b.ser.timeout
    b.ser.timeout = 0.5
    quiet = 0
    while quiet < 6:                     # 3 s with no bytes
        quiet = 0 if b.ser.read(65536) else quiet + 1
    b.ser.timeout = old
    for _ in range(10):
        try:
            if b.ping():
                return True
        except TimeoutError:
            pass
        b.ser.reset_input_buffer()
    return False


def stream(b, payload, **kw):
    """Board.stream that never leaves the port in a bad state; returns the dict + 'ok'."""
    try:
        r = b.stream(payload, **kw)
    except Exception as e:                # READY refused, etc.
        resync(b)
        return {"ok": False, "error": str(e)}
    r["ok"] = r["board"] is not None
    if not r["ok"]:
        resync(b)
    return r


def wire_bytes(n_bytes, bps, spp):
    """Bytes on the wire for a stream: payload + 13 bytes header/CRC per packet (+ one END frame)."""
    packets = -(-n_bytes // (bps * spp))
    return n_bytes + 13 * (packets + 1)


# ---------------------------------------------------------------- results on disk
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist() if o.size < 5000 else f"<array {o.shape}>"
    if isinstance(o, np.generic):
        return o.item()
    return o


def save_json(name, obj):
    with open(os.path.join(RES, name + ".json"), "w") as f:
        json.dump(_clean(obj), f, indent=1)


def load_json(name):
    p = os.path.join(RES, name + ".json")
    return json.load(open(p)) if os.path.exists(p) else None


def have(name):
    return os.path.exists(os.path.join(RES, name + ".json")) or os.path.exists(os.path.join(RES, name + ".npz"))


def summary_of(r):
    """The small part of a stream result worth keeping in JSON."""
    keep = ("ok", "error", "expected_features", "lost_features", "bad_crc_back", "packets_sent", "bytes_sent",
            "send_seconds", "audio_seconds", "board", "ready")
    out = {k: r[k] for k in keep if k in r}
    if "features" in r:                  # keep timings even when the summary never came (e.g. slow DFT)
        us, lag = np.asarray(r["compute_us"]), np.asarray(r["lag_s"])
        out.update(n_features=int(len(r["features"])),
                   compute_us_mean=float(us.mean()) if us.size else None,
                   compute_us_max=int(us.max()) if us.size else None,
                   lag_s_median=float(np.median(lag)) if lag.size else None,
                   lag_s_max=float(lag.max()) if lag.size else None,
                   lag_s_last=float(lag[-1]) if lag.size else None)
    return out
