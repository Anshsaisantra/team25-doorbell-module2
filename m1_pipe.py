"""Mission 1: the pipe. Data rate and data type.

    python m1_pipe.py                         # predictions only (no board)
    python run_all.py board                   # measurements (called from the flow)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import flow
from dsp import FMT_BYTES, all_clips, pack

BAUDS = (115200, 921600, 2000000)
SPPS = (8, 64, 320, 1024)
FEAT_FRAME_BYTES = 13 + 8 + 4 * 40           # header+CRC, first_sample, compute_us, 40 float32


def predictions():
    p = {"audio_Bps": {f"{fs}_{fmt}": fs * FMT_BYTES[fmt] for fs in (16000, 8000) for fmt in ("f32", "i16", "i8")},
         "uart_Bps": {b: b / 10 for b in BAUDS},          # 10 bits per byte: start + 8 data + stop
         "packet_efficiency_i16": {s: 2 * s / (2 * s + 13) for s in SPPS},
         "features_back_Bps": {"hop20ms_40mel": FEAT_FRAME_BYTES * 50,
                                "hop10ms_40mel": FEAT_FRAME_BYTES * 100,
                                "hop20ms_13mfcc": (13 + 8 + 4 * 13) * 50}}
    # real-time table from the predictions: needs audio_Bps / efficiency <= port bytes/s
    p["realtime_pred_115200"] = {k: v * (2 * 320 + 13) / (2 * 320) <= 11520 for k, v in p["audio_Bps"].items()}
    flow.save_json("m1_predictions", p)
    print("Mission 1 predictions")
    for k, v in p["audio_Bps"].items():
        print(f"  {k:10s} {v:8,d} B/s   fits 115200 UART (11,520 B/s)? {p['realtime_pred_115200'][k]}")
    for s, e in p["packet_efficiency_i16"].items():
        print(f"  samples_per_packet={s:5d}: {100 * e:5.1f}% of the wire is samples (i16)")
    print(f"  features back at hop 20 ms, 40 mels: {p['features_back_Bps']['hop20ms_40mel']:,} B/s")
    return p


def _rate(r, fmt, spp):
    """Measured bytes/s on the wire, timed by the BOARD (first byte .. last frame), so write() buffering can't lie."""
    if not r.get("ok") or not r["board"].get("ms"):
        return None
    # count only packets that arrived intact: a lossy run must not be credited with the whole payload
    good = min(r["board"]["frames_ok"], r["packets_sent"])
    return good * (FMT_BYTES[fmt] * spp + 13) / (r["board"]["ms"] / 1000)


def board(usb, com, seconds=3):
    x, _ = all_clips(16000, True)
    x = x[:16000 * seconds]
    out = {"speed0": [], "spp": [], "realtime": []}

    def run(b, port, baud, fmt="i16", fs=16000, spp=320, speed=0, xs=x):
        r = flow.stream(b, pack(xs, fmt), fs=fs, fmt=fmt, feat=False, store="none", speed=speed, samples_per_packet=spp)
        row = dict(port=port, baud=baud, fmt=fmt, fs=fs, spp=spp, speed=speed, rate_Bps=_rate(r, fmt, spp),
                   **flow.summary_of(r))
        ok = r.get("ok") and r["board"]["frames_ok"] == r["packets_sent"] + 1 and not r["board"]["bad_crc"]
        row["zero_loss"] = bool(ok)
        print(f"  {port} baud={baud:>8} fmt={fmt} fs={fs} spp={spp:5d} speed={speed}: "
              f"{(row['rate_Bps'] or 0):>10,.0f} B/s  zero_loss={row['zero_loss']}  send={r.get('send_seconds', 0):.2f}s")
        return row

    # speed=0 vs baud (COM) and the USB port. The first run warms things up and is kept separately.
    if com:
        for baud in BAUDS:
            com.set_baud(baud)
            run(com, "COM", baud)                                    # warm-up, thrown away
            out["speed0"].append(run(com, "COM", baud))
    if usb:
        run(usb, "USB", 0)
        for baud in BAUDS:                                           # the baud number means nothing to USB CDC
            try:
                usb.ser.baudrate = baud
            except OSError:                                          # some virtual ports refuse odd rates
                pass
            out["speed0"].append(run(usb, "USB", baud))
    # samples_per_packet
    for name, b, baud in (("COM", com, 2000000), ("USB", usb, 0)):
        if not b:
            continue
        if name == "COM":
            b.set_baud(baud)
        for spp in SPPS:
            out["spp"].append(run(b, name, baud, spp=spp))
    # real-time table at speed=1: 16k f32/i16/i8 and 8k i16/i8
    for name, b, bauds in (("COM", com, BAUDS), ("USB", usb, (0,))):
        if not b:
            continue
        for baud in bauds:
            if name == "COM":
                b.set_baud(baud)
            for fs, fmt in ((16000, "f32"), (16000, "i16"), (16000, "i8"), (8000, "i16"), (8000, "i8")):
                xs = all_clips(fs, True)[0][:fs * 2] if fs != 16000 else x[:32000]
                row = run(b, name, baud, fmt=fmt, fs=fs, speed=1, xs=xs)
                # real time = the whole 2 s left the laptop within ~2 s and the board got every frame
                row["keeps_up"] = bool(row["zero_loss"] and row["send_seconds"] < 1.1 * row["audio_seconds"])
                out["realtime"].append(row)
    if com:
        com.set_baud(921600)
    flow.save_json("m1_board", out)
    plot(out)
    return out


def plot(out=None):
    out = out or flow.load_json("m1_board")
    if not out:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for port, mk in (("COM", "o-"), ("USB", "s--")):
        rows = [r for r in out["speed0"] if r["port"] == port and r["rate_Bps"]]
        if rows:
            ax[0].plot([r["baud"] for r in rows], [r["rate_Bps"] for r in rows], mk, label=f"{port} measured")
    ax[0].plot(BAUDS, [b / 10 for b in BAUDS], "k:", label="UART limit baud/10")
    ax[0].set(xscale="log", yscale="log", xlabel="baud setting", ylabel="bytes/s (board-timed)", title="speed=0 throughput")
    ax[0].legend()
    for port, mk in (("COM", "o-"), ("USB", "s--")):
        rows = [r for r in out["spp"] if r["port"] == port and r["rate_Bps"]]
        if rows:
            ax[1].plot([r["spp"] for r in rows], [r["rate_Bps"] for r in rows], mk, label=port)
    ax[1].set(xscale="log", xlabel="samples_per_packet", ylabel="bytes/s", title="effect of packet size")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(f"{flow.FIG}/m1_speed_vs_baud.png", dpi=130)


if __name__ == "__main__":
    predictions()
