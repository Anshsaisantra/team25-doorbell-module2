"""Mission 2: what to send, and where to keep it (sampling, quantisation, storage).

    python m2_storage.py        # aliasing plots, SQNR tables, storage maths (no board)
Board parts (SRAM/PSRAM limits, SAVE, replug, CRC) run from run_all.py.
"""
import zlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import flow
from dsp import TEAM, alias_freq, all_clips, dequantise, pack, quantise, spectrum_db, sqnr_db, unpack
from team_audio import _team, get_clip

SILENCE_ID, WORD_ID = 5 * 24 + 0, 0 * 24 + 3        # first _silence clip, an "on" clip


def self_check():
    x = np.array([-1.2, -1.0, -0.5, 0.0, 0.25, 1.0, 1.3], np.float32)
    assert list(quantise(x, 16)) == [-32768, -32767, -16384, 0, 8192, 32767, 32767]
    assert list(quantise(x, 8)) == [-128, -127, -64, 0, 32, 127, 127]
    for fmt in ("f32", "i16", "i8"):
        y = unpack(pack(x, fmt, 0.5), fmt, 0.5)
        assert y.dtype == np.float32 and len(y) == len(x)
    assert abs(alias_freq(6500, 8000) - 1500) < 1e-9 and abs(alias_freq(3000, 8000) - 3000) < 1e-9


def offline():
    self_check()
    room = _team(TEAM)
    out = {"room": room, "whine_alias_8k": alias_freq(room["whine"], 8000),
           "whine_alias_16k": alias_freq(room["whine"], 16000)}
    print(f"Mission 2: team {TEAM} room whine at {room['whine']:.1f} Hz (amp {room['whine_amp']:.3f}), hum {room['hum']} Hz")
    print(f"  at 8 kHz without a filter the whine lands at |{room['whine']:.1f} - 8000| = {out['whine_alias_8k']:.1f} Hz")

    # spectra of a silence clip: 48 kHz, 8 kHz no filter, 8 kHz filter
    fig, ax = plt.subplots(3, 1, figsize=(10, 9))
    for a, (fs, aa, title) in zip(ax, ((48000, False, "48 kHz (the mic)"), (8000, False, "8 kHz, no anti-alias filter"),
                                        (8000, True, "8 kHz, antialias=True"))):
        f, db = spectrum_db(get_clip(TEAM, SILENCE_ID, fs, aa), fs)
        a.plot(f, db, lw=0.6)
        pk = f[np.argmax(db[f > 300]) + np.argmax(f > 300)]
        a.set(title=f"{title}: biggest peak above 300 Hz at {pk:.0f} Hz", xlabel="Hz", ylabel="dB")
        a.axvline(room["whine"] if fs == 48000 else out["whine_alias_8k"], color="r", ls=":", lw=1)
        out[f"peak_{fs}_{'aa' if aa else 'raw'}"] = float(pk)
        out[f"peak_db_{fs}_{'aa' if aa else 'raw'}"] = float(db[np.argmin(abs(f - pk))])
    fig.tight_layout(); fig.savefig(f"{flow.FIG}/m2_aliasing_spectra.png", dpi=130)
    print(f"  measured peaks: 48k {out['peak_48000_raw']:.0f} Hz, 8k raw {out['peak_8000_raw']:.0f} Hz "
          f"({out['peak_db_8000_raw']:.1f} dB), 8k filtered {out['peak_8000_aa']:.0f} Hz ({out['peak_db_8000_aa']:.1f} dB)")

    # SQNR: int16 / int8, word vs silence, scale sweep
    sq = []
    for cid, kind in ((WORD_ID, "word"), (SILENCE_ID, "silence")):
        x = get_clip(TEAM, cid, 16000, True)
        for fmt, bits in (("i16", 16), ("i8", 8)):
            for S in (1.0, 0.75, 0.5, 0.25, 0.125):
                xh = dequantise(quantise(x, bits, S), bits, S)
                clipped = float(np.mean(np.abs(x) > S))
                sq.append(dict(clip=kind, fmt=fmt, S=S, sqnr_db=float(sqnr_db(x, xh)), clipped_frac=clipped,
                               peak=float(np.abs(x).max())))
    out["sqnr"] = sq
    print("  SQNR (dB)        S=1.0   0.75    0.5   0.25  0.125")
    for kind in ("word", "silence"):
        for fmt in ("i16", "i8"):
            v = [r["sqnr_db"] for r in sq if r["clip"] == kind and r["fmt"] == fmt]
            print(f"   {kind:7s} {fmt}  " + " ".join(f"{s:6.1f}" for s in v))

    # whole dataset: loudest sample decides how small S can go before clipping
    xall, _ = all_clips(16000, True)
    out["dataset_peak"] = float(np.abs(xall).max())
    out["dataset_sqnr"] = {f"{fmt}_S{S}": float(sqnr_db(xall, dequantise(quantise(xall, b, S), b, S)))
                           for fmt, b in (("i16", 16), ("i8", 8)) for S in (1.0, 0.75, 0.5)}
    out["dataset_clip_frac_i8_S0.5"] = float(np.mean(np.abs(xall) > 0.5))
    print(f"  dataset peak |x| = {out['dataset_peak']:.3f}; whole-set SQNR: " +
          ", ".join(f"{k} {v:.1f}" for k, v in out["dataset_sqnr"].items()))

    # storage maths
    n = xall.size
    out["bytes"] = {f"{fs}_{fmt}": 144 * fs * b for fs in (16000, 8000) for fmt, b in (("f32", 4), ("i16", 2), ("i8", 1))}
    out["chosen_bytes"] = 2 * n
    out["chosen_crc"] = f"{zlib.crc32(pack(xall, 'i16')):08x}"
    print(f"  144 clips at 16 kHz i16 = {2 * n:,} bytes; crc32 = {out['chosen_crc']}")
    flow.save_json("m2_offline", out)
    return out


def board_limits(b):
    """Biggest store=sram / store=psram the board will give, and how many seconds of 16 kHz i16 that is."""
    info = b.info()
    res = {"info": info}
    for where in ("sram", "psram"):
        rep = b.cmd(f"STREAM fs=16000 fmt=i16 feat=0 store={where} max=100000000")   # ask for far too much
        res[f"{where}_reply"] = rep
        largest = int(rep.split("largest=")[1]) if "largest=" in rep else 0
        res[f"{where}_largest"] = largest
        res[f"{where}_seconds_i16_16k"] = largest / 32000
        print(f"  {where}: {rep}")
        if largest:   # prove it: fill that buffer with real audio and check it, then once more past the limit
            secs = int(largest * 0.98 // 32000)
            x, _ = all_clips(16000, True)
            x = np.resize(x, 16000 * secs)
            pay = pack(x, "i16")
            r = flow.stream(b, pay, fs=16000, fmt="i16", feat=False, store=where, max_bytes=len(pay), speed=0)
            c = b.crc(where)
            res[f"{where}_fill"] = dict(seconds=secs, bytes=len(pay), board=r.get("board"), crc_board=c,
                                        crc_laptop=f"{zlib.crc32(pay):08x}",
                                        match=c.get("crc") == zlib.crc32(pay))
            print(f"    filled {secs} s = {len(pay):,} B in {where}: CRC match = {res[f'{where}_fill']['match']}")
    b.free()
    flow.save_json("m2_board_limits", res)
    return res


if __name__ == "__main__":
    offline()
