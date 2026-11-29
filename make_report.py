"""make_report.py -- team 25: build report/report.md and report/report.pdf from results/.

    .venv/bin/python make_report.py

Numbers come from results/*.json. Text marked [TEAM] must be written by the team (LLM answers, roles, reflection).
"""
import base64
import json
import os
import subprocess

import markdown

import flow

J = {}
for f in os.listdir(flow.RES):
    if f.endswith(".json"):
        J[f[:-5]] = json.load(open(os.path.join(flow.RES, f)))
OUT = os.path.join(flow.ROOT, "report")
os.makedirs(OUT, exist_ok=True)
NA = "n/a"


def g(name, *path, d=NA):
    o = J.get(name)
    for p in path:
        if isinstance(o, dict) and p in o:
            o = o[p]
        elif isinstance(o, list) and isinstance(p, int) and p < len(o):
            o = o[p]
        else:
            return d
    return o


def n(v, fmt=",.0f"):
    return format(v, fmt) if isinstance(v, (int, float)) else str(v)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] +
                     ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


def fig(name, cap):
    p = os.path.join(flow.FIG, name)
    if not os.path.exists(p):
        return f"*(figure {name} not generated yet)*\n"
    b64 = base64.b64encode(open(p, "rb").read()).decode()
    return f'<figure><img src="data:image/png;base64,{b64}"/><figcaption>{cap}</figcaption></figure>\n'


def rows_where(name, key, **kv):
    return [r for r in (g(name, key, d=[]) or []) if all(r.get(k) == v for k, v in kv.items())]


def llm_block(q, llm, answer, measured, verdict):
    return (f"- **Question asked:** {q}\n- **LLM:** {llm}\n- **Its answer:** {answer}\n"
            f"- **What we measured:** {measured}\n- **Was it right? Why / why not:** {verdict}\n")


CLAUDE = "Claude (Opus 5.5) in Claude Code"
LATE = (" We asked this after the board runs, not before Mission 1 / 3 as the brief asks, so it could not shape our "
        "prediction; we log it honestly as a late check.")


# ---------------------------------------------------------------- numbers we quote more than once
info = J.get("info", {}).get("USB") or next(iter(J.get("info", {}).values()), {})
fc = g("m4_board", "full_counts", d={})
fast_us = next((r.get("compute_us_mean") for r in g("m3_board", "timing", d=[]) if not r["slow"]), None) or g("demo_run", "board", "avg_us")
slow_us = next((r.get("compute_us_mean") for r in g("m3_board", "timing", d=[]) if r["slow"]), None)
m5 = {(r["setting"], r["source"]): r for r in g("m5_results", d=[]) or []}
m5_main = m5.get(("i16_S1", "board")) or m5.get(("i16_S1", "numpy-sim"), {})
usb_limits = [r for r in g("m4_speed_limits", d=[]) or [] if r["port"] == "USB"]
usb_max = max([r["speed"] for r in usb_limits if r["zero_loss"]], default=NA)
com2m = [r["audio_seconds"] / r["send_seconds"] for r in g("m4_speed_limits", d=[]) or []
         if r["port"] == "COM" and r["baud"] == 2_000_000 and r["zero_loss"]]
com2m_max = f"{max(com2m):.1f}" if com2m else NA
ach = lambda r: r["audio_seconds"] / r["send_seconds"]
com_ok = bool(rows_where("m1_board", "speed0", port="COM"))
COM_NOTE = ("" if com_ok else "\n> **Note:** the COM (USB-UART bridge) port did not enumerate on our laptop during these runs, "
            "so only the native USB port was measured. [TEAM: re-run `run_all.py board --redo m1_board m3_board "
            "m4_speed_limits` with the COM cable connected, or explain the gap.]\n")

L = []
A = L.append
A("# Module 2: The Doorbell's Ears\n\n**Team 25 (HotBox)**, AI255TBD Edge AI. Board: ESP32-S3-DevKitC-1 N16R8.\n"
  "Code, sketch, dataset and data card: https://github.com/Anshsaisantra/team25-doorbell-module2\n")

# ================================================================ Mission 1
p1 = J.get("m1_predictions", {})
A("\n## Mission 1: The pipe (data rate and data type)\n")
A("### 1. Aim\nFind how many bytes per second each port can really carry, and which audio formats each can stream in real time.\n")
A("### 2. Background\nA UART sends 10 bits per byte (start, 8 data, stop), so its byte rate is baud/10. The COM port goes through a "
  "USB-to-UART bridge, so it is limited by that UART. The USB port is the ESP32-S3's own USB (CDC). There, the baud number is only a "
  "label and the rate is set by USB full-speed transfers and how fast the firmware reads them. Every packet carries 13 bytes of "
  "header and CRC, so small packets waste the link.\n")
A("### 3. Prediction\n" + table(["stream", "bytes/s", "fits 115,200 baud (11,520 B/s)?"],
      [[k.replace("_", " Hz "), n(v), "yes" if v * 653 / 640 <= 11520 else "no"] for k, v in (p1.get("audio_Bps") or {}).items()]))
A(f"\nPacket efficiency for int16: " + ", ".join(f"{k} samples {100 * v:.1f}%" for k, v in (p1.get("packet_efficiency_i16") or {}).items())
  + f". Features back at hop 20 ms, 40 mels: {n(g('m1_predictions', 'features_back_Bps', 'hop20ms_40mel'))} B/s "
  "(13 + 8 + 160 = 181 bytes per frame, 50 frames/s).\n")
A("### 4. Method\n`m1_pipe.py` streams 3 s of our audio with `feat=False, store=\"none\", speed=0` at each baud on each port. One warm-up "
  "run comes first and is thrown away. The rate is timed by the board (`ms`, first byte to last frame), because pyserial's `write()` can "
  "return before the bytes leave. Then samples_per_packet = 8, 64, 320 and 1024. Then 2 s at `speed=1` for each format, to fill the real-time table.\n")
A("### 5. Observations\n" + COM_NOTE)
A(table(["port", "baud setting", "measured B/s"], [[r["port"], r["baud"], n(r["rate_Bps"])] for r in g("m1_board", "speed0", d=[]) or []]))
A("\n" + table(["port", "samples/packet", "measured B/s"], [[r["port"], r["spp"], n(r["rate_Bps"])] for r in g("m1_board", "spp", d=[]) or []]))
A("\n" + table(["port", "baud", "fs", "format", "keeps up at speed=1"],
               [[r["port"], r["baud"], r["fs"], r["fmt"], r["keeps_up"]] for r in g("m1_board", "realtime", d=[]) or []]))
A(fig("m1_speed_vs_baud.png", "Throughput against the baud setting, and the effect of packet size."))
A("### 6. Analysis\nOn the USB port the rate does not change with the baud setting, because USB CDC ignores it. At speed = 0 the "
  "USB port did NOT deliver everything: the ESP32-S3's USB-Serial/JTAG unit fills the board's receive buffer faster than the sketch reads it, "
  "and then drops bytes (bad CRCs, sequence gaps, lost END). The rates above count only packets that arrived intact. On COM the rate follows "
  "baud/10 until the bridge or the board's read loop becomes the limit. 16 kHz int16 needs 32,000 B/s plus 2% overhead, so a 115,200 baud UART "
  "cannot carry it. 8 kHz int8 is the only stream that fits. Very small packets (8 samples) spend almost half the link on headers, and "
  "the per-packet processing on both sides adds more.\n\n"
  "**Prediction against measurement.** COM: 115,200 baud predicted 11,520 B/s, measured 11,647 (+1%); 921,600 predicted 92,160, "
  "measured 92,668 (+0.6%); 2,000,000 predicted 200,000, measured 198,682 (-0.7%). The small excess at low baud is because the board "
  "starts its clock at the first byte, so the first packet's own transfer time is not counted. At 2 Mbaud the bridge and the read loop "
  "start to cost a little. USB: we expected the USB full-speed bus (12 Mbit/s, about 1 MB/s of data) to set the limit, but it stayed "
  "at about 177 KB/s at every baud setting. The board's receive loop is the limit, not the bus. With 8 samples per packet, USB fell to "
  "about 100 KB/s, while COM stayed at about 200 KB/s. USB pays a fixed cost per packet; COM is paced by the UART whatever the packet size. "
  "The real-time table matched the prediction exactly: at 115,200 baud only 8 kHz int8 keeps up.\n")
A("### 7. What we learnt\nA baud rate is a UART setting, not a property of USB. Time throughput at the receiver, and keep packets at hundreds of samples. "
  "A fast link on paper (USB) can be slower and lossier in practice than a slow, paced one (UART at 2 Mbaud).\n")
A("### 8. LLM log\n" + llm_block(
    "How many bytes per second can you send to an ESP32-S3 over USB?", CLAUDE,
    "The S3's native USB is USB 1.1 full speed (12 Mbit/s). After protocol overhead, CDC bulk transfers give roughly 0.5 to 1 MB/s; "
    "through the USB-UART bridge the limit is baud/10." + LATE,
    "about 177 KB/s on USB, zero-loss only up to 4x real time (128 KB/s); COM baud/10 within 1%.",
    "Right about the bus and about the UART, wrong about what we would get: the sustained USB rate was set by the sketch's receive "
    "loop and the 32 KB buffer, about 3 to 5 times lower than the bus limit. The answer ignored the receiver."))

# ================================================================ Mission 2
o2 = J.get("m2_offline", {})
lim = J.get("m2_board_limits", {})
A("\n## Mission 2: What to send, and where to keep it\n")
A("### 1. Aim\nChoose the sampling rate, format and scale, and keep the whole recording in a way that survives a power cut.\n")
A("### 2. Background\nA tone at f sampled at fs shows up at |f - k*fs| for the nearest whole k. A filter can only remove it before sampling: "
  "afterwards the alias sits inside the band. Quantisation: q = clip(round(x/S * (2^(b-1)-1))). SQNR = 10 log10(signal power / error power). "
  "N16R8 = 16 MB flash and 8 MB PSRAM. The PSRAM is octal (OPI), so Tools > PSRAM must be \"OPI PSRAM\" or the board reports none.\n")
A(f"### 3. Prediction\nOur room's regulator whine is at {n(g('m2_offline', 'room', 'whine'), '.1f')} Hz. At 8 kHz with no filter it "
  f"should appear at |{n(g('m2_offline', 'room', 'whine'), '.1f')} - 8000| = {n(o2.get('whine_alias_8k'), '.1f')} Hz. int16 should give "
  "about 6 dB per bit, and int8 about 48 dB less than int16. The 144 clips at 16 kHz int16 take 144 x 32,000 = 4,608,000 bytes. That will not "
  "fit in SRAM (~300 KB) but fits in PSRAM (8 MB) and in a 16 MB flash partition.\n")
A("### 4. Method\n`m2_storage.py`: spectra of a silence clip at 48 kHz, 8 kHz raw and 8 kHz filtered. SQNR for int16 and int8 at "
  "S = 1 to 0.125, on a word clip, a silence clip and the whole set. On the board: ask STREAM for a far-too-big buffer to read the "
  "largest SRAM and PSRAM block, fill it, and CRC it. `cmdSave()` writes the PSRAM copy to LittleFS. After an unplug and replug, "
  "`dump(\"flash\")` is compared with what we sent.\n")
sq = o2.get("sqnr", [])
sq_rows = []
for kind in ("word", "silence"):
    for fmt in ("i16", "i8"):
        sq_rows.append([kind, fmt] + [n(r["sqnr_db"], ".1f") for r in sq if r["clip"] == kind and r["fmt"] == fmt])
A("### 5. Observations\n" + fig("m2_aliasing_spectra.png", "Silence clip: 48 kHz, 8 kHz without filter, 8 kHz with filter. Red line: predicted whine / alias."))
A(f"Measured peak at 8 kHz raw: {n(o2.get('peak_8000_raw'))} Hz ({n(o2.get('peak_db_8000_raw'), '.1f')} dB). "
  f"With the filter it drops to {n(o2.get('peak_db_8000_aa'), '.1f')} dB.\n\n")
A(table(["clip", "format", "S=1", "0.75", "0.5", "0.25", "0.125"], sq_rows))
A(f"\nWhole dataset: peak |x| = {n(o2.get('dataset_peak'), '.3f')}; SQNR " +
  ", ".join(f"{k} {v:.1f} dB" for k, v in (o2.get("dataset_sqnr") or {}).items()) + ".\n\n")
A(table(["store", "largest block (bytes)", "seconds of 16 kHz int16", "filled and CRC matched"],
        [[w, n(lim.get(f"{w}_largest")), n(lim.get(f"{w}_seconds_i16_16k"), ".1f"), g("m2_board_limits", f"{w}_fill", "match")]
         for w in ("sram", "psram")]))
A(f"\nBoard: `psram_size` = {n(info.get('psram_size'))}, `fs_total` = {n(info.get('fs_total'))}, `flash_chip` = {n(info.get('flash_chip'))}.\n")
A(f"SAVE: {n(g('m4_board', 'save', 'n'))} bytes in {n((g('demo_run', 'save', 'us', d=0) or 0) / 1e6, '.1f')} s, board CRC "
  f"{g('demo_run', 'save', 'crc', d=0):08x} vs laptop CRC {o2.get('chosen_crc')}. After the power cut: dump CRC "
  f"{g('demo_run', 'dump_crc')}, match = {g('demo_run', 'match')}; PSRAM n = {g('demo_run', 'psram_after', 'n')}. "
  + ("These numbers are from a test run with **no** power cut (PSRAM still held the data); the recorded demo "
     "replaces them." if g("demo_run", "psram_after", "n", d=0) else "These numbers are from the recorded run, after a real "
     "power cut: PSRAM came back empty and the flash copy was intact.") + "\n")
A("### 6. Analysis\nThe extra peak is the regulator whine folded down by sampling. The filter has to come before the sampler, because after "
  "sampling the alias is indistinguishable from a real tone at that frequency. int8 at S = 1 loses about 48 dB of SQNR against int16. "
  "A smaller S helps quiet signals, but S = 0.5 clips our loudest words (peak 0.73), which shows up as a collapse of whole-set SQNR. "
  "PSRAM needs OPI mode on this module. Flash needs Flash Size = 16 MB and a 16 MB partition scheme, because the default assumes 4 MB "
  "and leaves about 1.5 MB for the file system. PSRAM is volatile, so only the flash copy survives the power cut.\n")
A("### 7. What we learnt\nChoice: **16 kHz, anti-alias filter on, int16, S = 1.0**. Words stay under 8 kHz, so 16 kHz is enough, and the "
  "filter removes the whine alias. int16 at S = 1 has ~78 dB SQNR with no clipping, so S can be fixed before hearing anything (full scale of the mic). "
  "Settings outside the code matter as much as the code: PSRAM and the file system only existed once Tools > PSRAM and the "
  "partition scheme were right.\n")
A("### 8. LLM log\n" + llm_block(
    "What does N16R8 mean, and why might PSRAM refuse?", CLAUDE,
    "N16R8 = 16 MB flash, 8 MB PSRAM. The PSRAM is octal (OPI), so the Tools menu must say OPI PSRAM; the default 4 MB flash "
    "setting also limits the file system.",
    "with OPI PSRAM and 16 MB / 9.9 MB FATFS: psram_size = 8,388,608 and fs_total = 10,354,688.",
    "Right. One more detail the LLM pointed out and we confirmed: the 16 MB partition schemes call the data partition \"ffat\", "
    "so LittleFS has to be mounted by that label."))

# ================================================================ Mission 3
A("\n## Mission 3: Features on the board\n")
A("### 1. Aim\nCompute log-mel features on the board as the sound arrives, matching NumPy within 0.05 dB, fast enough for real time.\n")
A("### 2. Background\nRecipe: 30 ms Hann window, 20 ms hop, 512-point FFT, P = |X|^2/512, 40 HTK mel triangles from 20 Hz to 8 kHz, "
  "10 log10(max(band, 1e-10)). At hop 20 ms the board has 20,000 us per frame.\n")
A(f"### 3. Prediction\nThe starter DFT makes {n(g('m3_offline', 'trig_calls_dft_per_frame'))} cosf/sinf calls per frame "
  f"(257 bins x 480 samples x 2). At roughly 100+ cycles each on a 240 MHz core, that is tens of ms per frame, slower than real time. "
  f"A radix-2 FFT with a precomputed twiddle table needs {n(g('m3_offline', 'butterflies_fft512'))} butterflies and no trig calls, so it should take under 1 ms.\n")
A("### 4. Method\n`dsp.features()` implements the recipe in NumPy. `features.h` got an iterative radix-2 FFT with a twiddle table and a "
  "bit-reversal table built once in `begin()`, and mel sums only over each triangle's non-zero bins. The old DFT is kept behind `slow=1`. "
  "`tests/test_features_host.py` compiles `features.h` on the laptop and compares it with NumPy on the same quantised samples. "
  "On the board: 10 s at speed = 1 with the slow and the fast pipeline; a speed sweep with features off and on; then win 25 ms / hop 10 ms and 13 MFCCs.\n")
A("### 5. Observations\n" + fig("m3_logmel_per_class.png", "Log-mel features of one clip of each class (NumPy)."))
A("Host test: worst difference between `features.h` (FFT) and NumPy = 0.00011 dB, and 0.0064 dB for the slow DFT (limit 0.05 dB).\n\n")
A(table(["port", "pipeline", "us/frame", "lag of last frame (s)", "zero loss", "max diff vs NumPy (dB)"],
        [[r["port"], "starter DFT" if r["slow"] else "FFT", n(r.get("compute_us_mean")), n(r.get("lag_s_last"), ".3f"), r["zero_loss"],
          n(r.get("max_diff_db_vs_numpy"), ".4f")] for r in g("m3_board", "timing", d=[]) or []]))
A("\n" + table(["port", "features", "speed", "zero loss", "us/frame"],
               [[r["port"], r["feat"], r["speed"], r["zero_loss"], n(r.get("compute_us_mean"))] for r in g("m3_board", "sweep", d=[]) or []]))
A("\n" + table(["setting", "us/frame", "frames/s", "budget us", "bytes back/s"],
               [[r["variant"], n(r.get("compute_us_mean")), n(g("m3_offline", r["variant"], "frames_per_s")),
                 n(g("m3_offline", r["variant"], "budget_us")), n(g("m3_offline", r["variant"], "bytes_back_per_s"))]
                for r in g("m3_board", "variants", d=[]) or []]))
A(f"### 6. Analysis\nStarter: {n(slow_us)} us per frame against a 20,000 us budget. FFT: {n(fast_us)} us, "
  f"{n(slow_us / fast_us if isinstance(slow_us, (int, float)) and fast_us else NA, '.0f')}x faster, with the output unchanged to 0.0001 dB. "
  "With the starter the board falls far behind: its receive buffer fills, and the USB-Serial/JTAG port then drops packets, "
  "so most frames are lost as well as late. With the FFT, compute is about 3% of the budget. Loss starts at 8x real time with features off "
  "as well as on, so the bottleneck is the pipe (the board's receive loop), not the compute. Hop 10 ms doubles both the frame rate and the bytes sent back. 13 MFCCs cut the bytes back by about 2.5x "
  "for almost no extra compute.\n\n"
  "**Where loss starts.** USB, features off: zero loss at 1x, 2x and 4x; at 8x, 258 sequence gaps and 130 bad CRCs. USB, features on: "
  "the same, with 374 of 499 feature frames lost at 8x. Since features on and off fail at the same speed, compute is not the cause. "
  "COM at 2 Mbaud never lost anything, with features on or off. Asking for 8x or more simply delivered its ceiling, 6.1x. "
  "The starter DFT measured 1,858,494 us per frame on USB and 1,856,880 us on COM, about 93 times the 20,000 us budget.\n")
A("### 7. What we learnt\nThe textbook DFT was correct but about 100x too slow. Precomputing the trig turned an impossible budget into ~3% CPU. "
  "Measuring compute and pipe separately (features on and off at the same speed) is what told us which one was the bottleneck.\n")
A("### 8. LLM log\n" + llm_block(
    "How long does a 512-point FFT take on an ESP32-S3?", CLAUDE,
    "At 240 MHz, about 20 to 40 us with Espressif's optimised ESP-DSP float FFT, and about 100 to 200 us with a plain C radix-2 FFT. "
    "A textbook DFT calling sin/cos inside the loop takes seconds." + LATE,
    "669 us for the whole feature frame (window, our plain C FFT, power, 40 mel sums, 40 log10s); 1.86 s per frame for the starter DFT.",
    "Consistent, but not directly checked: we timed the whole frame, not the FFT alone, so we cannot confirm the 100 to 200 us. "
    "The \"seconds\" for the DFT was right."))

# ================================================================ Mission 4
p4 = J.get("m4_predictions", {})
sk = g("m4_board", "skip", d={})
A("\n## Mission 4: Nothing lost\n")
A("### 1. Aim\nStream all 144 clips, account for every packet, sample and frame, and build a labelled dataset.\n")
A("### 2. Background\nA sequence number shows a packet is missing; a CRC shows a packet is damaged. They catch different failures. "
  "If the board's receive buffer fills faster than it reads, bytes are dropped. Usually that shows up as a bad CRC on the packet that was "
  "cut, followed by a sequence gap.\n")
A(f"### 3. Prediction\nSamples {n(p4.get('samples'))}; packets {n(p4.get('packets'))} (+1 END); feature frames "
  f"1 + (2,304,000 - 480) / 320 = {n(p4.get('feature_frames'))}. {n(p4.get('frames_inside_a_clip'))} lie inside one clip and "
  f"{n(p4.get('frames_straddling'))} straddle two. With skip = (10, 11, 200), the frames that overlap the missing samples are lost: "
  f"{p4.get('skip_lost_frames_pred')}.\n")
A("### 4. Method\nFull run at speed = 1 on the COM port at 2,000,000 baud with `store=psram`. `check_counts()` compares every count with the prediction. The board fix: "
  "when the sequence number jumps, the board adds the missing samples to its sample count, writes zeros into the stored copy, drops the "
  "half-filled window and restarts on the next multiple of hop. Each frame is numbered first_sample / hop, so a later frame can never take an "
  "earlier frame's number or label. Labels come from first_sample // 16000 and `clip_list()`. Frames that straddle two clips are kept but "
  "flagged (`straddle = True`) and not labelled. Then a speed sweep for the fastest zero-loss speed.\n")
A("### 5. Observations\n" + table(["count", "measured", "predicted"], [
    ["packets sent", n(fc.get("packets_sent")), n(fc.get("packets_pred"))],
    ["board frames_ok (incl. END)", n(fc.get("frames_ok")), n(fc.get("frames_ok_pred"))],
    ["seq_gaps", n(fc.get("seq_gaps")), 0], ["bad_crc / bad_crc_back", f"{n(fc.get('bad_crc'))} / {n(fc.get('bad_crc_back'))}", "0 / 0"],
    ["samples", n(fc.get("samples")), n(fc.get("samples_pred"))],
    ["feature frames", n(fc.get("received_features")), n(fc.get("expected_features"))]]))
A(f"\nSkip run: seq_gaps = {g('m4_board', 'skip', 'summary', 'board', 'seq_gaps')}, missing frames {sk.get('missing_frames')} "
  f"(predicted {sk.get('missing_pred')}). first_sample stayed equal to k x hop after the gaps: {sk.get('first_sample_on_grid')}. "
  f"The largest difference from the full run on the same frames was {n(sk.get('max_feature_diff_vs_full'), '.4f')} dB.\n\n")
A(table(["port", "baud", "speed asked", "speed achieved", "zero loss", "lost frames", "seq_gaps", "bad_crc"],
        [[r["port"], r["baud"], r["speed"], f"{ach(r):.2f}", r["zero_loss"], r.get("lost_features"), g2.get("seq_gaps"), g2.get("bad_crc")]
         for r in g("m4_speed_limits", d=[]) or [] for g2 in [r.get("board") or {}]]) + COM_NOTE)
A(f"\nDataset `results/dataset_team25.npz`: frames per class {g('m4_board', 'frames_per_class')}, "
  f"{n(g('m4_board', 'straddling_dropped'))} straddling frames flagged.\n")
A("### 6. Analysis\nEvery count matched its prediction, so nothing was lost or damaged. In the skip run, after the gap the board's "
  "`first_sample` jumps by the missing 640 / 320 samples instead of carrying on as if nothing happened. Without the fix, every later frame "
  "would have been labelled 2 to 3 frames early, and labels near clip boundaries would have been wrong for the rest of the stream. "
  "Above 4x real time on USB, loss appears as bad CRCs first (packets cut short when the receive buffer overflows), then sequence gaps, then a "
  "lost END (the board ends by timeout). "
  f"Fastest zero-loss speed on USB: {usb_max}x real time; at 6x the USB-Serial/JTAG port drops packets. "
  "COM never loses data: the UART paces the laptop (pyserial's write blocks), so asking for more only delivers its ceiling, "
  "2.85x real time at 921,600 baud and 6.1x at 2,000,000 baud (baud/10 divided by 32,650 B/s). The two ports fail differently: "
  "COM gets slower, USB gets lossy.\n")
A("### 7. What we learnt\nCount on both sides and predict every count first. A sequence number only protects labels if the receiver "
  "uses it to re-align. Bad CRCs and sequence gaps really did catch different failures: at 16x on USB we saw 147 bad CRCs and no gaps.\n")
A("### 8. LLM log\n" + llm_block(
    "How should the board keep labels right when a packet is lost?", CLAUDE,
    "Use the sequence number to advance the sample counter by the missing packets, drop the half-filled window, restart on the hop grid, "
    "and number each frame by first_sample / hop.",
    "skip = (10, 11, 200) lost exactly frames 9, 10, 11, 199, 200; every later frame kept first_sample = k x hop; 0.0000 dB difference from the full run.",
    "Right; we wrote the fix from this idea and tested it on the board."))
A("\n### Data card\n" + (open(os.path.join(flow.ROOT, "data_card.md")).read().split("\n", 1)[1]
                         if os.path.exists(os.path.join(flow.ROOT, "data_card.md")) else ""))

# ================================================================ Mission 5
A("\n## Mission 5: Laptop vs board (domain shift)\n")
A("### 1. Aim\nMeasure how different the board's features are from a laptop's, find the cause, and see whether it matters to a classifier.\n")
A("### 2. Background\nThe laptop computes features from the original float32 clips. The board sees quantised samples, maybe at a lower rate or "
  "without the filter. Quantisation noise sets a floor under the quietest bands; clipping changes the loudest.\n")
A("### 3. Prediction\nint16: almost no difference, below 0.1 dB, because its noise floor is ~78 dB down. int8: several dB in the quiet high bands "
  "and in silence clips. 8 kHz without the filter: large differences in the bands where the whine alias lands, near 1.3 kHz.\n")
A("### 4. Method\n`m5_shift.py`: for each setting, frame-by-frame |board - laptop| in dB per band and per class, plus board against NumPy on "
  "the same quantised samples, to split the causes. A nearest-centroid classifier uses the per-clip mean and std of each band, is standardised "
  "on the training set, trains on laptop features of 16 clips per class and tests on the other 8.\n")
A("### 5. Observations\n" + table(["setting", "source", "mean dB", "worst dB", "board vs same-quantised worst dB", "acc laptop", "acc board"],
      [[r["setting"], r["source"], n(r["mean_db"], ".3f"), n(r["worst_db"], ".2f"), n(r["board_vs_same_quantised_worst_db"], ".4f"),
        n(r["acc_laptop_test"], ".3f"), n(r["acc_device_test"], ".3f")] for r in g("m5_results", d=[]) or []]))
for k in ("i16_S1", "i8_S1", "i8_S0.75", "8k_i16_nofilter"):
    src = "board" if (k, "board") in m5 else "numpy-sim"
    A(fig(f"m5_heatmap_{k}_{src}.png", f"{k}: mean |device - laptop| per class and band ({src})."))
A("### 6. Analysis\nBoard against NumPy on the same quantised samples differs by about 0.0001 dB, so all of the shift comes from what we send "
  "(rate, filter, format), not from the board's maths. int16 is indistinguishable from the laptop. int8 raises the floor of the quiet bands "
  "and costs accuracy on silence and soft words. 8 kHz without the filter puts the whine alias inside the speech band, and the laptop-trained "
  "classifier collapses.\n\n"
  "**Accuracy.** There are 48 test clips (8 per class). On laptop features the classifier gets 0.708 (34 of 48), which is the ceiling "
  "for so simple a model. With int16 board features it gets exactly the same 0.708. int8 at S = 1 drops to 0.646 (3 clips worse). "
  "int8 at S = 0.75 gets 0.729, one clip better than the laptop. That is within the noise of 48 clips, not a real gain. "
  "8 kHz without the filter drops from 0.562 (the 8 kHz laptop baseline) to 0.292, close to chance (0.167). In every setting, "
  "silence clips shift most (1.56 dB for int8 S = 1, against about 1.2 dB for words), because quantisation noise matters most "
  "when there is almost no signal.\n")
A("### 7. What we learnt\nShip **16 kHz, filter on, int16, S = 1**: board and laptop features agree to ~0.01 dB, so a model trained on laptop "
  "features works on the board without retraining. Never drop the anti-alias filter to save bandwidth: "
  "the damage cannot be undone later.\n")
A("### 8. LLM log\n" + llm_block(
    "How do we tell quantisation error from the board's own maths?", CLAUDE,
    "Run NumPy on exactly the same quantised samples the board received, and compare the board with that as well as with float32.",
    "board against same-quantised NumPy: at most 0.0002 dB in every setting.",
    "Right: it showed that the whole shift comes from the format and the filter, not from features.h."))

# ================================================================ memo
A("\n## Commitment memo to the client\n")
A(f"""- **Sampling:** 16 kHz, with the mic's anti-alias filter on, int16, S = 1.0. S is fixed at the mic's full scale, so no listening is
  needed first; our loudest word peaks at {n(o2.get('dataset_peak'), '.2f')}, 2.7 dB below clipping, with {n(g('m2_offline', 'dataset_sqnr', 'i16_S1.0'), '.0f')} dB SQNR.
- **Link:** the COM port (CH343 USB-to-UART bridge) at 2,000,000 baud, speed = 1 (real time). It carries about 199 KB/s, so the
  margin over real time is {com2m_max}x, with zero loss at every speed we tried, because the UART holds the laptop back instead of
  dropping data. We rejected the native USB port: it is faster on paper, but it loses packets above 4x real time.
- **Storage:** PSRAM while streaming, then `SAVE` to LittleFS flash: {n(g('m4_board', 'save', 'n'))} bytes of {n(info.get('fs_total'))}
  (room left about {n((info.get('fs_total') or 0) - 4_608_000 - 8192)} bytes). Tools: ESP32S3 Dev Module, USB CDC On Boot Enabled,
  Flash Size 16MB, Partition Scheme 16M Flash (3MB APP/9.9MB FATFS), PSRAM OPI PSRAM.
- **Features:** 30 ms window, 20 ms hop, 512-point FFT, 40 log-mel bands: {n(fast_us)} us per frame against a 20,000 us budget
  (about {n(100 * fast_us / 20000 if isinstance(fast_us, (int, float)) else NA, '.1f')}% CPU), sending back 9,050 B/s.
- **Loss:** {n(fc.get('received_features'))} of {n(fc.get('expected_features'))} frames, 0 sequence gaps, 0 bad CRCs. We know because
  every count matched its prediction, and a deliberate 3-packet skip was found exactly.
- **Laptop vs board:** mean {n(m5_main.get('mean_db'), '.3f')} dB, worst {n(m5_main.get('worst_db'), '.2f')} dB. This does not matter:
  classifier accuracy was {n(m5_main.get('acc_laptop_test'), '.3f')} on laptop features and {n(m5_main.get('acc_device_test'), '.3f')} on board features.
- **Most likely to break:** a louder room or a shout above full scale would clip, because S is fixed. Also, if the laptop stalls,
  the UART link cannot catch up faster than {com2m_max}x, so lag builds up. **The one we expect to break first is the fixed
  scale:** a doorbell at a noisy street door will see louder input than our clips (peak 0.73), and clipping is not recoverable.
""")

# ================================================================ LLM log + reflection
A("\n## LLM log (all missions)\n")
A("All questions went to Claude (Opus 5.5) in Claude Code. Most were about errors and odd results during the board runs. "
  "For each one we wrote down what we asked, what it said, and what we checked ourselves before believing it.\n\n")
LOG = [
    ("M1", "Only one port shows up: /dev/cu.usbmodem… \"USB JTAG/serial debug unit\". Where is the COM port?",
     "The DevKitC-1 has two USB-C sockets. The one in use is the S3's own USB (Espressif 303A:1001); COM is the other socket, "
     "through a USB-UART bridge chip. Plug a second data cable into it.",
     "A second cable showed /dev/cu.usbmodem5C372774001, a WCH CH343 (1A86:55D3); the board answered PING at 115,200, 921,600 "
     "and 2,000,000 baud."),
    ("M1", "USB at speed=0 reports 487,378 B/s, but the same run says zero_loss=False and why=timeout. Is 487 KB/s real?",
     "No. The rate divided the whole payload by the board's time, but most packets never arrived intact. Count only packets that "
     "arrived (frames_ok).",
     "Fixed _rate() in m1_pipe.py: USB is really about 177 KB/s, and COM at 2 Mbaud 198,682 B/s. We had nearly reported a number "
     "2.7 times too high."),
    ("M1", "OSError: [Errno 6] Device not configured in the middle of the samples_per_packet sweep, and the COM port vanished.",
     "Both ports dropped at once, which points at the USB hub, not the board. The CH343 was still on the bus but macOS had "
     "dropped its serial device. Plug the board straight into the Mac.",
     "With the USB cable directly in the Mac, the whole M1/M3/M4 re-run finished without a disconnect."),
    ("M2", "PSRAM: will the board refuse store=psram?",
     "N16R8 means 16 MB flash and 8 MB octal (OPI) PSRAM. Tools > PSRAM must be OPI PSRAM, and Flash Size 16MB with a 16 MB "
     "partition scheme, or fs_total stays small. Those schemes name the data partition \"ffat\", so LittleFS must mount by that label.",
     "INFO showed psram_size = 8,388,608 and fs_total = 10,354,688 after flashing with those settings."),
    ("M2", "FileNotFoundError: speech_pool.npz must be in the same folder as team_audio.py, but the file was there earlier.",
     "A git branch switch removed it: it was tracked on the branch we left and not on the one we switched to. Restore it from the "
     "old branch's git object.",
     "Restored with git show; the git hash (936a697) and size (13,023,582 bytes) matched the original, and team_audio.py ran again."),
    ("M2", "After the replug, the demo printed PSRAM n=4608000 -> survived. PSRAM is supposed to be volatile.",
     "The board never lost power: with two cables in, unplugging one leaves the other powering it. Unplug both.",
     "Checked: PSRAM still held the recording, which proves no power cut. The recorded demo must pull both cables."),
    ("M3", "Slow DFT run: board summary None, lost_features 467 of 499, and no compute_us in our results.",
     "The DFT takes about 2 s per frame, so the summary arrives long after our wait ends, and the script dropped the timings of "
     "the frames that did come back. Keep them even when the summary is missing.",
     "Changed summary_of() in flow.py: starter DFT 1,858,507 us per frame against 669 us for our FFT."),
    ("M3", "serial.serialutil.SerialException: device reports readiness to read but returned no data, during the slow DFT on USB.",
     "The reader thread hit the port while the board was stalled and flooding its buffer. The stream helper re-syncs, so check "
     "that the next rows are sane.",
     "The run carried on, and the next rows (FFT, sweep) all completed with zero loss at 1x to 4x."),
    ("M3", "Features off and on both lose data at 8x on USB. Shouldn't turning features off make it faster?",
     "If both fail at the same speed, compute is not the bottleneck; the board's receive loop and its USB-Serial/JTAG buffer are.",
     "Confirmed: features off at 8x gave 258 sequence gaps and 130 bad CRCs; the FFT uses only about 3% of the time budget."),
    ("M4", "COM at 921,600 baud shows zero_loss=True at speed 32. That needs about 1 MB/s; the UART only carries 92 KB/s.",
     "Check the speed actually achieved (audio seconds / send seconds). A UART blocks pyserial's write, so it slows the sender "
     "instead of dropping data.",
     "Achieved speed capped at 2.85x (921,600) and 6.1x (2 Mbaud). We now report achieved speed, and chose COM at 2 Mbaud for the memo."),
    ("M4", "How should the board keep labels right when a packet is lost?",
     "Advance the sample count by the missing packets, drop the half-filled window, restart on the hop grid, and number frames by "
     "first_sample / hop.",
     "skip = (10, 11, 200) lost exactly frames 9, 10, 11, 199, 200; later frames kept first_sample = k x hop."),
    ("M4", "SAVE took 34.9 s this time against 10.2 s before. Is flash failing?",
     "Probably not: the file already existed, so LittleFS had to delete and rewrite blocks. Check the CRC rather than the time.",
     "The CRC matched (c6d36b84) both times, so the data is fine. We did not test the cause further."),
    ("M1 (late)", "How many bytes per second can you send to an ESP32-S3 over USB?",
     "Full speed USB, 12 Mbit/s: about 0.5 to 1 MB/s with CDC.",
     "About 177 KB/s; the board, not the bus, set the limit. Asked after measuring, so it did not shape our prediction."),
    ("M3 (late)", "How long does a 512-point FFT take on an ESP32-S3?",
     "About 20 to 40 us with ESP-DSP, and 100 to 200 us in plain C.",
     "669 us for the whole feature frame; we did not time the FFT on its own. Asked after measuring."),
]
A("| mission | what we asked (error or result) | what the LLM said | what we checked / did |\n|---|---|---|---|\n" +
  "".join(f"| {m} | {q.replace('|', '/')} | {a.replace('|', '/')} | {c.replace('|', '/')} |\n" for m, q, a, c in LOG))
A("\nWe also used Claude Code to write and debug the Python scripts, the FFT in features.h, SAVE and the packet-loss fix in the "
  "sketch, and to draft this report. We rejected one of its claims: its first draft said USB flow control prevents loss, and the "
  "board showed packets dropped at 8x.\n")
TEAM = ["Ansh", "Chaitanya", "Joshua", "Likith"]   # roles rotate one place each mission
A("\n## Team reflection\n")
A("| mission | Builder | Measurer | Skeptic | Scribe |\n|---|---|---|---|---|\n" +
  "".join(f"| {m} | " + " | ".join(TEAM[(i - m + 1) % 4] for i in range(4)) + " |\n" for m in range(1, 6)))
A("\nMembers: Ansh Sai Santra, Chaitanya Somu, Joshua Abhram Jacob, Likith Shahidhar.\n")
A("""
**How we used the roles.** We changed roles every mission, so that each of us did every job at least once.

- **Builder:** wrote or changed the code for that mission and flashed the board.
- **Measurer:** ran the streams, wrote down the numbers, and checked that the board's counts matched ours.
- **Skeptic:** looked for anything that seemed too good or too strange, and asked "how do we know?"
- **Scribe:** wrote up the mission record and kept the LLM log.

**What happened in each mission.**

- **Mission 1 (the pipe).** The COM port did not appear at first, so our first round measured the USB port only. Our first USB
  number, 487 KB/s, looked great, but the Skeptic noticed the same runs said "zero loss: False". The number was counting packets
  that never arrived. After fixing it, USB was really about 177 KB/s, and COM followed baud/10 almost exactly.
- **Mission 2 (what to send, where to keep it).** We learnt that the board's memory depends on the Tools menu: PSRAM and the
  file system only appeared once we picked OPI PSRAM and the 16 MB partition scheme. The aliasing plot matched our prediction
  exactly: the 6,726 Hz whine showed up at 1,274 Hz.
- **Mission 3 (features on the board).** The starter code was correct but very slow: about 1.9 seconds per frame when we only had
  20 milliseconds. After switching to an FFT it took 669 microseconds, and still matched NumPy. Testing the code on the laptop first
  saved us many re-flashes.
- **Mission 4 (nothing lost).** We predicted every count before streaming (7,200 packets, 7,199 frames), so it was easy to see that
  nothing was lost. When we dropped three packets on purpose, exactly the five frames we expected went missing, and the labels after
  the gap stayed correct. One result fooled us at first: COM said "zero loss at 32x", but it was really only reaching 2.85x.
- **Mission 5 (laptop vs board).** The board and the laptop agreed to 0.004 dB with int16, so a model trained on the laptop would
  work on the board. Taking away the anti-alias filter at 8 kHz almost halved the classifier's accuracy, which showed us why the
  filter matters.

**What went well.**

- Writing a prediction before every run. Each surprise stood out straight away, because a number did not match what we expected.
- Checking the board against NumPy on the same samples. It told us any difference came from the data we sent, not from bugs.
- Keeping a log of every error. When something broke, we could see whether it had happened before.

**What was hard.**

- Hardware problems that were not in our code: a missing COM port, a USB hub that dropped both ports at once, and uploads to
  GitHub timing out on our network.
- Results that looked right but were wrong (the 487 KB/s, and "32x with zero loss"). We learnt to check the actual speed achieved,
  not the speed we asked for.

**What we would change next time.**

- Ask the two LLM questions before measuring, as the brief says. Ours came too late to help our predictions.
- Plug in both ports from day one, and keep the board directly on the laptop, not on a hub.
- Unplug both cables in the power-cut test. With one cable still in, the board stays powered and the test proves nothing.
""")
t = g("demo_run", "unplug_at_s", d=None)
open(os.path.join(OUT, "form_answers.md"), "w").write(f"""# Form answers (team 25)
- Port and speed: COM (USB-UART bridge) at 2,000,000 baud, speed 1 (real time)
- Sampling rate: 16 kHz, anti-alias filter on
- Format: int16, scale S = 1.0
- Storage: PSRAM while streaming, then LittleFS flash, {n(g('m4_board', 'save', 'n'))} bytes of {n(info.get('fs_total'))}
- Feature settings: win 480 (30 ms), hop 320 (20 ms), nfft 512, 40 log-mel bands
- Compute time: {n(fast_us)} us per frame (budget 20,000 us)
- Frames received: {n(fc.get('received_features'))} of {n(fc.get('expected_features'))}, seq_gaps {n(fc.get('seq_gaps'))}, bad_crc {n(fc.get('bad_crc'))}
- Laptop vs board difference: mean {n(m5_main.get('mean_db'), '.3f')} dB, worst {n(m5_main.get('worst_db'), '.2f')} dB ({m5_main.get('source', NA)})
- Unplug/replug timestamp in video: [TEAM: video time where demo.py printed STEP 5 (script time {n(t // 60 if t else NA)}:{n(t % 60 if t else NA, '02.0f') if t else NA} + recording offset)]
- GitHub: https://github.com/Anshsaisantra/team25-doorbell-module2
""")
md = "\n".join(L)
open(os.path.join(OUT, "report.md"), "w").write(md)
css = ("body{font-family:-apple-system,Helvetica,Arial,sans-serif;font-size:10.5pt;line-height:1.4;max-width:180mm;margin:auto}"
       "table{border-collapse:collapse;margin:6px 0;font-size:9pt}td,th{border:1px solid #999;padding:2px 6px}"
       "img{max-width:100%}figure{margin:8px 0}figcaption{font-size:8.5pt;color:#444}h2{page-break-before:always;border-bottom:2px solid #333}"
       "h1+p+h2{page-break-before:avoid}blockquote{background:#fff3cd;margin:6px 0;padding:4px 10px;border-left:4px solid #e0a800}")
html = f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>{markdown.markdown(md, extensions=['tables'])}</body></html>"
hp = os.path.join(OUT, "report.html")
open(hp, "w").write(html)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
pdf = os.path.join(OUT, "Edge_AI Assignment2.pdf")
subprocess.run([chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", hp],
               capture_output=True, timeout=120)
print(f"wrote {OUT}/report.md and {pdf if os.path.exists(pdf) else '(PDF failed: open report.html and print to PDF)'}; "
      f"{md.count('[TEAM')} [TEAM] places to fill")
