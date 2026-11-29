"""demo.py -- team 25 (HotBox): the recorded demo, the seven steps in one continuous run.

    .venv/bin/python demo.py                 # speed 1 = real time (144 clips take ~2.5 min)
    .venv/bin/python demo.py --speed 2       # twice real time, if the video runs long

Every line starts with [mm:ss] since the start, so the unplug/replug timestamp for the form can be read off the video.
Memo settings: COM port at 2,000,000 baud, 16 kHz, mic anti-alias filter on, int16, S = 1.0, 320 samples/packet, store = PSRAM,
features win 480 / hop 320 / nfft 512 / 40 log-mel.
"""
import argparse
import time
import zlib

import numpy as np

import flow
import m4_dataset as m4
from dsp import all_clips, pack

T0 = time.time()


def say(msg=""):
    t = int(time.time() - T0)
    print(f"[{t // 60:02d}:{t % 60:02d}] {msg}", flush=True)


MEMO_BAUD = 2_000_000   # memo: COM port (USB-UART bridge) at 2 Mbaud


def wait_for_board(tries=60):
    """Open the COM port and switch it to 2 Mbaud (the board boots its UART at 921,600)."""
    for _ in range(tries):
        usb, com = flow.find_ports()
        if com:
            try:
                b = flow.open_board(com)
                b.set_baud(MEMO_BAUD)
                return b
            except Exception:
                pass
        time.sleep(1)
    raise SystemExit("COM port not found: plug a cable into the board's COM socket and run `python board_link.py ports`")


def main(speed):
    say("STEP 1  board connected: info()")
    b = wait_for_board()
    info = b.info()
    say(f"  port {b.ser.port} (COM, USB-UART bridge) at {b.ser.baudrate:,} baud")
    for k in ("cpu_mhz", "psram_size", "psram_free", "flash_chip", "fs_total", "fs_used", "heap_largest"):
        say(f"  {k:13s} {info.get(k, 0):>12,}")

    x, clips = all_clips(16000, True)
    pay = pack(x, "i16")
    sent_crc = zlib.crc32(pay)
    pred = m4.predictions()
    say("")
    say(f"STEP 2  streaming all {len(clips)} clips: 16 kHz, filter on, int16, S=1.0, spp=320, store=psram, "
        f"speed={speed} ({'real time' if speed == 1 else f'{speed}x real time'})")
    say(f"  {len(pay):,} bytes, {pred['packets']:,} packets, laptop CRC {sent_crc:08x}; expect {pred['feature_frames']:,} feature frames")
    t = time.time()
    r = flow.stream(b, pay, fmt="i16", scale=1.0, speed=speed, store="psram", samples_per_packet=m4.SPP, **m4.CFG)
    if not r.get("ok"):
        raise SystemExit(f"stream failed: {r.get('error') or r.get('board')}")
    say(f"  done in {time.time() - t:.1f} s for {r['audio_seconds']:.0f} s of audio")

    bd = r["board"]
    say("")
    say("STEP 3  the board's own summary")
    for k in ("frames_ok", "bad_crc", "bad_len", "seq_gaps", "dup", "samples", "stored", "features", "avg_us", "max_us",
              "uart_errors", "ms"):
        say(f"  {k:12s} {bd.get(k)}")
    say(f"  compute time per frame: {bd['avg_us']} us average, {bd['max_us']} us worst, budget 20,000 us (hop 20 ms)")

    say("")
    say("STEP 4  SAVE to flash (LittleFS)")
    sv = b.save()
    say(f"  saved {sv['n']:,} bytes in {sv['us'] / 1e6:.1f} s, board CRC {sv['crc']:08x}, matches what we sent: {sv['crc'] == sent_crc}")
    b.close()

    say("")
    say("STEP 5  >>> UNPLUG the board now, wait 5 s, plug it back in, then press Enter <<<")
    t_unplug = time.time() - T0
    input()
    say("  replugged, waiting for the board")
    b = wait_for_board()
    say(f"  board is back on {b.ser.port}")

    say("")
    say("STEP 6  dump(\"flash\") and CRC check")
    c = b.crc("flash")
    say(f"  board CRC of flash: n={c.get('n'):,} crc={c.get('crc', 0):08x}")
    t = time.time()
    data = b.dump("flash")
    got = zlib.crc32(data)
    say(f"  dumped {len(data):,} bytes in {time.time() - t:.1f} s; laptop CRC of dump {got:08x}; sent {sent_crc:08x}")
    say(f"  MATCH: {got == sent_crc and data == pay}")
    p = b.crc("psram")
    say(f"  PSRAM after the power cut: n={p.get('n')} -> {'survived' if p.get('n') else 'gone (PSRAM is volatile)'}")
    b.close()

    say("")
    say("STEP 7  loss counts and the dataset")
    cnt = m4.check_counts(r, pred)
    rows = [("packets sent", cnt["packets_sent"], cnt["packets_pred"]),
            ("frames_ok (packets + END)", cnt["frames_ok"], cnt["frames_ok_pred"]),
            ("seq_gaps", cnt["seq_gaps"], 0), ("bad_crc (laptop->board)", cnt["bad_crc"], 0),
            ("bad_crc_back (board->laptop)", cnt["bad_crc_back"], 0), ("samples", cnt["samples"], cnt["samples_pred"]),
            ("feature frames received", cnt["received_features"], cnt["expected_features"]),
            ("feature frames lost", cnt["lost_features"], 0)]
    say(f"  {'count':30s} {'got':>10s} {'expected':>10s}")
    for name, g, e in rows:
        say(f"  {name:30s} {g:>10,} {e:>10,}  {'ok' if g == e else 'MISMATCH'}")
    path, per_class, dropped = m4.build_dataset(r)
    z = np.load(path, allow_pickle=False)
    say(f"  opened {path}")
    say(f"  keys {list(z.keys())}; features {z['features'].shape}")
    lab, strad = z["label"], z["straddle"]
    for cls in sorted(set(lab[~strad])):
        say(f"    {cls:9s} {int(np.sum((lab == cls) & ~strad)):5d} frames")
    say(f"    straddling two clips (flagged, not labelled): {int(strad.sum())}")
    flow.save_json("demo_run", dict(speed=speed, info=info, board=bd, save=sv, counts=cnt, sent_crc=f"{sent_crc:08x}",
                                    dump_crc=f"{got:08x}", match=got == sent_crc, psram_after=p,
                                    frames_per_class=per_class, unplug_at_s=round(t_unplug)))
    say(f"DONE. Unplug prompt was at {int(t_unplug) // 60:02d}:{int(t_unplug) % 60:02d} after the script started.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--speed", type=float, default=1.0)
    main(ap.parse_args().speed)
