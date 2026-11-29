"""run_all.py -- team 25 (HotBox) Module 2, the whole flow in one place.

    .venv/bin/python run_all.py offline              # everything that needs no board (done already, re-runnable)
    ./flash_board.sh                                 # compile + upload the sketch with the right Tools settings
    .venv/bin/python run_all.py board                # plug in BOTH USB-C ports, then run this
    .venv/bin/python run_all.py verify-flash         # only the replug/CRC check (run_all board asks you to replug)
    .venv/bin/python run_all.py report               # rebuild summary + data card from results/

Ports are found automatically (Espressif VID = USB port, CP210x/CH34x = COM port); override with --usb / --com.
Each board step writes results/<step>.json and is skipped next time; --redo <step> (or --redo all) repeats it.
"""
import argparse
import os
import subprocess
import sys
import time
import zlib

import numpy as np

import flow
import m1_pipe, m2_storage, m3_features, m4_dataset, m5_shift
from dsp import all_clips, pack

NEED_FS = 4_608_000 + 64_000          # 144 clips, 16 kHz int16, plus LittleFS overhead


def offline():
    subprocess.run([sys.executable, os.path.join(flow.ROOT, "tests", "test_features_host.py")], check=True)
    m1_pipe.predictions(); m2_storage.offline(); m3_features.offline(); m4_dataset.offline()
    m5_shift.run_all(("numpy-sim",))
    report()


def open_ports(a):
    usb, com = a.usb, a.com
    if not (usb or com):
        usb, com = flow.find_ports()
    print(f"ports: USB={usb}  COM={com}")
    if not (usb or com):
        sys.exit("no board found: plug in the USB-C ports, check `python board_link.py ports`, or pass --usb/--com")
    B = {}
    for name, p in (("USB", usb), ("COM", com)):
        if p:
            try:
                B[name] = flow.open_board(p)
            except Exception as e:
                print(f"  {name} {p}: {e}")
    return B.get("USB"), B.get("COM")


def check_info(b, name):
    info = b.info()
    print(f"  {name} INFO: " + " ".join(f"{k}={v}" for k, v in info.items()))
    problems = []
    if not info.get("psram_size"):
        problems.append("PSRAM is 0: Tools > PSRAM must be 'OPI PSRAM' (N16R8 = 16 MB flash, 8 MB octal PSRAM)")
    if info.get("fs_total", 0) < NEED_FS:
        problems.append(f"fs_total={info.get('fs_total')} < {NEED_FS}: Tools > Flash Size = 16MB and "
                        "Partition Scheme = 16M Flash (3MB APP/9.9MB FATFS), then re-flash")
    return info, problems


def step(name, a, fn):
    if flow.have(name) and name not in a.redo and "all" not in a.redo:
        print(f"[skip] {name} (in results/; --redo {name} to repeat)")
        return
    print(f"\n==== {name}")
    t = time.time()
    fn()
    print(f"==== {name} done in {time.time() - t:.0f} s")


def verify_flash(a, ask=True):
    exp = flow.load_json("m4_board")
    pay = pack(all_clips(16000, True)[0], "i16")
    if ask:
        input("\n>>> Now UNPLUG both USB cables, wait 5 s, plug them back in, then press Enter ... ")
        time.sleep(2)
    usb, com = open_ports(a)
    b = usb or com
    out = {"after_replug": ask}   # False = CRC check without a power cut
    out["crc_flash"] = b.crc("flash")
    out["crc_psram"] = b.crc("psram")
    out["laptop_crc"] = f"{zlib.crc32(pay):08x}"
    out["save_crc"] = (exp or {}).get("save", {}).get("crc")
    t = time.time()
    data = b.dump("flash")
    out["dump_seconds"] = time.time() - t
    out["dump_bytes"] = len(data)
    out["dump_crc"] = f"{zlib.crc32(data):08x}"
    out["dump_matches_sent"] = data == pay
    out["psram_survived"] = out["crc_psram"].get("n", 0) > 0
    flow.save_json("m2_replug", out)
    print(f"  flash after replug: n={out['crc_flash'].get('n')} board crc={out['crc_flash'].get('crc', 0):08x} "
          f"laptop crc={out['laptop_crc']}  dump {len(data):,} B in {out['dump_seconds']:.1f} s, identical={out['dump_matches_sent']}")
    print(f"  PSRAM after replug: n={out['crc_psram'].get('n')} -> survived={out['psram_survived']}")
    for x in (usb, com):
        if x:
            x.close()


def board(a):
    usb, com = open_ports(a)
    main = usb or com
    infos, problems = {}, []
    for name, b in (("USB", usb), ("COM", com)):
        if b:
            infos[name], p = check_info(b, name)
            problems += p
    flow.save_json("info", infos)
    if problems:
        print("\nFIX THESE FIRST (then ./flash_board.sh and run again):\n  - " + "\n  - ".join(sorted(set(problems))))
        if not a.force:
            sys.exit(1)

    step("m1_board", a, lambda: m1_pipe.board(usb, com))
    step("m3_board", a, lambda: m3_features.board(usb, com))
    step("m2_board_limits", a, lambda: m2_storage.board_limits(main))
    step("m4_speed_limits", a, lambda: m4_dataset.speed_limits(usb, com))
    # memo design: the full run goes over COM at 2 Mbaud when the COM port is there
    step("m4_board", a, lambda: m4_dataset.board(com, "COM", baud=2_000_000) if com else m4_dataset.board(usb, "USB"))
    for b in (usb, com):
        if b:
            b.close()
    if not flow.have("m2_replug") or "m2_replug" in a.redo or "all" in a.redo:
        print("\n==== m2_replug")
        verify_flash(a, ask=not a.no_replug)
    usb, com = open_ports(a)
    step("m5_board", a, lambda: flow.save_json("m5_board", m5_shift.board(usb or com)))
    for b in (usb, com):
        if b:
            b.close()
    report()


# ---------------------------------------------------------------- summary + data card
def report():
    m5_shift.run_all()
    m1_pipe.plot()
    J = {k: flow.load_json(k) for k in ("info", "m1_predictions", "m1_board", "m2_offline", "m2_board_limits", "m2_replug",
                                        "m3_offline", "m3_board", "m4_predictions", "m4_board", "m4_speed_limits", "m5_results")}
    L = ["# Team 25 (HotBox) -- results summary (auto-generated by run_all.py report)", ""]
    got = lambda k: J.get(k) is not None
    L.append("Board steps done: " + ", ".join(f"{k} {'yes' if got(k) else 'NOT YET'}" for k in
                                             ("m1_board", "m3_board", "m2_board_limits", "m4_speed_limits", "m4_board", "m2_replug")))
    if got("m1_board"):
        L += ["", "## Mission 1: speed=0 throughput (board-timed)", "| port | baud | B/s |", "|---|---|---|"]
        L += [f"| {r['port']} | {r['baud']} | {r['rate_Bps'] or 0:,.0f} |" for r in J["m1_board"]["speed0"]]
        L += ["", "| port | baud | fs | fmt | keeps up at speed=1 |", "|---|---|---|---|---|"]
        L += [f"| {r['port']} | {r['baud']} | {r['fs']} | {r['fmt']} | {r['keeps_up']} |" for r in J["m1_board"]["realtime"]]
        L += ["", "| port | samples_per_packet | B/s |", "|---|---|---|"]
        L += [f"| {r['port']} | {r['spp']} | {r['rate_Bps'] or 0:,.0f} |" for r in J["m1_board"]["spp"]]
    if got("m2_offline"):
        o = J["m2_offline"]
        L += ["", "## Mission 2", f"- whine {o['room']['whine']:.1f} Hz -> aliases to {o['whine_alias_8k']:.1f} Hz at 8 kHz; "
              f"measured peak {o['peak_8000_raw']:.0f} Hz", f"- dataset peak {o['dataset_peak']:.3f}; SQNR " +
              ", ".join(f"{k} {v:.1f} dB" for k, v in o["dataset_sqnr"].items()),
              f"- 144 clips 16 kHz i16 = {o['chosen_bytes']:,} B, laptop CRC {o['chosen_crc']}"]
    if got("m2_board_limits"):
        o = J["m2_board_limits"]
        L += [f"- SRAM largest block {o['sram_largest']:,} B = {o['sram_seconds_i16_16k']:.1f} s; "
              f"PSRAM largest {o['psram_largest']:,} B = {o['psram_seconds_i16_16k']:.1f} s (16 kHz i16)"]
    if got("m2_replug"):
        o = J["m2_replug"]
        L += [f"- after replug: flash dump identical to what we sent = {o['dump_matches_sent']} (CRC {o['dump_crc']}); "
              f"PSRAM survived = {o['psram_survived']}"]
    if got("m3_board"):
        L += ["", "## Mission 3: compute time per frame", "| port | slow DFT | speed | feat | us/frame | lag last s | zero loss |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['port']} | {r['slow']} | {r['speed']} | {r['feat']} | {r.get('compute_us_mean')} | {r.get('lag_s_last')} | {r['zero_loss']} |"
              for r in J["m3_board"]["timing"] + J["m3_board"]["sweep"]]
        L += ["", "| variant | us/frame | bytes back/s |", "|---|---|---|"]
        L += [f"| {r['variant']} | {r.get('compute_us_mean')} | {J['m3_offline'][r['variant']]['bytes_back_per_s']:,.0f} |"
              for r in J["m3_board"]["variants"]]
    if got("m4_speed_limits"):
        L += ["", "## Mission 4: fastest zero-loss speed"]
        for key in sorted({(r["port"], r["baud"]) for r in J["m4_speed_limits"]}):
            # achieved speed, not requested: a UART paces the sender, so asking for 32x may deliver 2.85x
            ok = [r["audio_seconds"] / r["send_seconds"] for r in J["m4_speed_limits"] if (r["port"], r["baud"]) == key and r["zero_loss"]]
            L.append(f"- {key[0]} baud {key[1]}: {max(ok):.2f}x real time achieved with zero loss" if ok else f"- {key[0]} baud {key[1]}: none")
    if got("m4_board"):
        o = J["m4_board"]
        L += ["", "## Mission 4: full run", f"- counts {o['full_counts']}", f"- frames per class {o['frames_per_class']}, "
              f"straddling dropped {o['straddling_dropped']}", f"- SAVE {o.get('save')}"]
        if o.get("skip"):
            s = o["skip"]
            L += [f"- skip run: missing frames {s['missing_frames']} (predicted {s['missing_pred']}), "
                  f"first_sample on grid {s['first_sample_on_grid']}, max diff vs full {s['max_feature_diff_vs_full']:.4f} dB"]
    if got("m5_results"):
        L += ["", "## Mission 5", "| setting | source | mean dB | worst dB | vs same-quantised worst | acc laptop | acc device |",
              "|---|---|---|---|---|---|---|"]
        L += [f"| {r['setting']} | {r['source']} | {r['mean_db']:.3f} | {r['worst_db']:.2f} | "
              f"{r['board_vs_same_quantised_worst_db']:.4f} | {r['acc_laptop_test']:.3f} | {r['acc_device_test']:.3f} |"
              for r in J["m5_results"]]
    open(os.path.join(flow.RES, "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    data_card(J)
    print(f"\nwrote results/SUMMARY.md and data_card.md; figures in figures/")


def data_card(J):
    o = J.get("m4_board")
    fc = o["frames_per_class"] if o else "(fills in after the board run)"
    counts = o["full_counts"] if o else {}
    sk = (o or {}).get("skip", {})
    txt = f"""# Data card: team 25 (HotBox) doorbell log-mel dataset

**File:** `results/dataset_team25.npz` -- keys `features` (frames x 40, float32 dB), `label`, `clip_id`, `first_sample`,
`frame_number`, `straddle` (True = frame crosses a clip boundary, excluded from training), `compute_us`.

**Source.** 144 one-second clips from `team_audio.py` team 25 (24 each of on, off, stop, go, _unknown, _silence).
Words are synthetic TTS voices from `speech_pool.npz`; the room adds noise, {J['m2_offline']['room']['hum']:.0f} Hz mains hum
and a {J['m2_offline']['room']['whine']:.0f} Hz regulator whine.

**Stream settings.** 16 kHz with the mic's anti-alias filter, int16, S = 1.0, 320 samples per packet, speed = 1
(real time), port {(o or {}).get('port', 'USB')}{f" at {o['baud']:,} baud" if (o or {}).get('baud') else ""}. Features computed on the ESP32-S3: win 480 (30 ms), hop 320 (20 ms),
nfft 512, 40 HTK mel bands 20 Hz..8 kHz, 10 log10(max(band, 1e-10)).

**Frames per class (clean, not straddling).** {fc}. 49 clean frames per clip; frame 49 of every clip straddles
into the next clip and is flagged, not labelled ({(o or {}).get('straddling_dropped', 143)} frames).

**What was lost and how we know.** Full run: packets sent {counts.get('packets_sent')}, board frames_ok
{counts.get('frames_ok')} (packets + END), seq_gaps {counts.get('seq_gaps')}, bad_crc {counts.get('bad_crc')},
bad_crc_back {counts.get('bad_crc_back')}, samples {counts.get('samples')} of {counts.get('samples_pred')},
features {counts.get('received_features')} of {counts.get('expected_features')} (lost {counts.get('lost_features')}).
Sequence numbers detect missing packets; CRC detects damaged ones. A deliberate skip of packets {m4_dataset.SKIP}
lost exactly frames {sk.get('missing_frames')} (predicted {sk.get('missing_pred')}), and every later frame kept its
first_sample = k*hop, so labels did not shift.

**Known problems.** Synthetic voices only; one room per team; the whine sits in the top mel bands of every clip;
silence clips are pure room noise; 49 frames per clip are not independent (clip-level splits only); int16 at S=1
wastes ~2.7 dB of range (peak {J['m2_offline']['dataset_peak']:.2f}).

**Do not use it for.** Speaker identification, real-world accuracy claims, other rooms or microphones, or
frame-level train/test splits that put frames of one clip on both sides.
"""
    open(os.path.join(flow.RES, "..", "data_card.md"), "w").write(txt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["offline", "board", "verify-flash", "report"])
    ap.add_argument("--usb"); ap.add_argument("--com")
    ap.add_argument("--redo", nargs="*", default=[])
    ap.add_argument("--force", action="store_true", help="run even if INFO shows wrong Tools settings")
    ap.add_argument("--no-replug", action="store_true", help="skip the unplug prompt (CRC check without power cycle)")
    a = ap.parse_args()
    {"offline": lambda: offline(), "board": lambda: board(a), "verify-flash": lambda: verify_flash(a),
     "report": lambda: report()}[a.what]()
