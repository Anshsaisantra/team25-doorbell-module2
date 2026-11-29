"""Mission 3: features on the board (windowing, log-mel/MFCC, speed of compute).

    python m3_features.py       # NumPy features + plots of one clip per class (no board)
Board timing runs from run_all.py.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import flow
from dsp import TEAM, all_clips, features, pack, unpack
from team_audio import CLASSES, get_clip

BASE = dict(fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0)
VARIANTS = {"win30_hop20_mel40": BASE,
            "win25_hop10_mel40": dict(BASE, win=400, hop=160),
            "win30_hop20_mfcc13": dict(BASE, mfcc=13),
            "win25_hop10_mfcc13": dict(BASE, win=400, hop=160, mfcc=13)}


def offline():
    fig, ax = plt.subplots(2, 3, figsize=(13, 6), sharey=True)
    for a, (c, lab) in zip(ax.flat, enumerate(CLASSES)):
        F = features(get_clip(TEAM, c * 24, 16000, True), **BASE)
        im = a.imshow(F.T, origin="lower", aspect="auto", vmin=-100, vmax=0, cmap="magma",
                      extent=[0, F.shape[0] * 0.02, 0, 40])
        a.set(title=f"clip {c * 24}: {lab}", xlabel="s", ylabel="mel band")
    fig.colorbar(im, ax=ax, label="dB")
    fig.savefig(f"{flow.FIG}/m3_logmel_per_class.png", dpi=130)
    out = {}
    for k, v in VARIANTS.items():
        dim = v["mfcc"] or v["mels"]
        fps = v["fs"] / v["hop"]
        out[k] = dict(frames_per_s=fps, budget_us=1e6 / fps, bytes_back_per_s=fps * (13 + 8 + 4 * dim))
    # a cost model for the prediction: DFT = nb*win complex MACs + 2 trig calls each; FFT = N/2*log2 N butterflies
    out["ops_dft_per_frame"] = 257 * 480
    out["trig_calls_dft_per_frame"] = 2 * 257 * 480
    out["butterflies_fft512"] = 256 * 9
    flow.save_json("m3_offline", out)
    print("Mission 3: per-frame budget and bytes back")
    for k, v in VARIANTS.items():
        print(f"  {k:20s} {out[k]['frames_per_s']:5.0f} frames/s  budget {out[k]['budget_us']:7.0f} us  "
              f"back {out[k]['bytes_back_per_s']:7,.0f} B/s")
    print(f"  starter DFT: {out['trig_calls_dft_per_frame']:,} cosf/sinf calls per frame; FFT-512: {out['butterflies_fft512']:,} butterflies")
    return out


def board(usb, com):
    x, _ = all_clips(16000, True)
    x10 = x[:160000]
    pay = pack(x10, "i16")
    ref = features(unpack(pay, "i16"), **BASE)
    out = {"timing": [], "sweep": [], "variants": []}

    def one(b, port, speed=1.0, slow=False, feat=True, cfg=BASE, payload=pay):
        r = flow.stream(b, payload, fmt="i16", feat=feat, speed=speed, extra="slow=1" if slow else "", **cfg)
        row = dict(port=port, speed=speed, slow=slow, feat=feat, **{k: v for k, v in cfg.items()}, **flow.summary_of(r))
        if r.get("ok") and feat and len(r["features"]):
            fr = r["frame_numbers"]
            ok = fr < len(ref)
            if cfg is BASE:
                row["max_diff_db_vs_numpy"] = float(np.abs(r["features"][ok] - ref[fr[ok]]).max())
        b0 = r.get("board") or {}
        row["zero_loss"] = bool(r.get("ok") and r["lost_features"] == 0 and not b0.get("seq_gaps")
                                and not b0.get("bad_crc") and not r.get("bad_crc_back")
                                and b0.get("frames_ok") == r["packets_sent"] + 1)
        print(f"  {port} speed={speed:<4} slow={slow!s:5} feat={feat!s:5} {cfg['win']}/{cfg['hop']} mfcc={cfg['mfcc']}: "
              f"us/frame={row.get('compute_us_mean')}  lag_last={row.get('lag_s_last')}  lost={row.get('lost_features')} "
              f"zero_loss={row['zero_loss']}  maxdiff={row.get('max_diff_db_vs_numpy')}")
        return row

    ports = [p for p in (("USB", usb), ("COM", com)) if p[1]]
    if com:
        com.set_baud(2000000)
    for name, b in ports:                         # before / after, at real time
        out["timing"].append(one(b, name, slow=True))
        out["timing"].append(one(b, name, slow=False))
    for name, b in ports:                         # fastest speed, features off and on
        for feat in (False, True):
            for sp in (1, 2, 4, 8, 16, 32, 0):
                row = one(b, name, speed=sp, feat=feat)
                out["sweep"].append(row)
    for name, b in ports[:1]:                     # window / MFCC variants on the first port
        for k, cfg in VARIANTS.items():
            row = one(b, name, cfg=cfg)
            row["variant"] = k
            out["variants"].append(row)
    if com:
        com.set_baud(921600)
    flow.save_json("m3_board", out)
    return out


if __name__ == "__main__":
    offline()
