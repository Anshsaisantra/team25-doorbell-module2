"""Mission 5: laptop vs board (domain shift).

    python m5_shift.py          # every setting, with NumPy-on-quantised-samples standing in for the board
After run_all.py board, the same analysis uses the board's own features (results/m5_board_<setting>.npz).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import flow
from dsp import all_clips, features, frame_labels, pack, quantise, dequantise, sqnr_db, unpack
from team_audio import CLASSES

CFG16 = dict(fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0)
CFG8 = dict(fs=8000, win=240, hop=160, nfft=256, mels=40, mfcc=0)


def small_scale():
    """The int8 scale we try: the S (from a fixed list) with the best whole-dataset SQNR."""
    x, _ = all_clips(16000, True)
    cands = (1.0, 0.75, 0.5, 0.375, 0.25)
    sq = {S: sqnr_db(x, dequantise(quantise(x, 8, S), 8, S)) for S in cands}
    best = max(sq, key=sq.get)
    return best if best != 1.0 else 0.5, sq


def settings():
    S, _ = small_scale()
    return {"i16_S1": dict(fmt="i16", S=1.0, fs=16000, aa=True, cfg=CFG16),
            "i8_S1": dict(fmt="i8", S=1.0, fs=16000, aa=True, cfg=CFG16),
            f"i8_S{S}": dict(fmt="i8", S=S, fs=16000, aa=True, cfg=CFG16),
            "8k_i16_nofilter": dict(fmt="i16", S=1.0, fs=8000, aa=False, cfg=CFG8)}


def dense(feats, frame_numbers, n):
    D = np.full((n, feats.shape[1]), np.nan)
    D[np.asarray(frame_numbers)] = feats
    return D


def clip_vectors(F, clip_id, clean, n_clips=144):
    """Per-clip mean and std of each band over its clean frames -> (144, 2*dim)."""
    V = np.zeros((n_clips, 2 * F.shape[1]))
    for c in range(n_clips):
        m = (clip_id == c) & clean & ~np.isnan(F).any(1)
        V[c] = np.r_[F[m].mean(0), F[m].std(0)] if m.any() else np.nan
    return V


def nearest_centroid(Vtr, ytr, Vte):
    mu, sd = Vtr.mean(0), Vtr.std(0) + 1e-9
    Z = (Vtr - mu) / sd
    cen = np.array([Z[ytr == c].mean(0) for c in CLASSES])
    T = (np.nan_to_num(Vte) - mu) / sd
    return np.array(CLASSES)[np.argmin(((T[:, None, :] - cen[None]) ** 2).sum(-1), 1)]


def analyse(name, st, board_F=None):
    """board_F: (frames, dim) dense board features (NaN where lost). None -> NumPy on the quantised samples."""
    cfg, fs = st["cfg"], st["fs"]
    x_lap, clips = all_clips(fs, True)                 # laptop: original float32, filter on
    lap = features(x_lap, **cfg)
    x_dev = all_clips(fs, st["aa"])[0]
    q = unpack(pack(x_dev, st["fmt"], st["S"]), st["fmt"], st["S"])
    sameq = features(q, **cfg)                         # NumPy on exactly what the board received
    dev = sameq if board_F is None else board_F
    src = "numpy-sim" if board_F is None else "board"
    n = min(len(lap), len(dev))
    lap, sameq, dev = lap[:n], sameq[:n], dev[:n]
    clip_id, labels, clean = frame_labels(np.arange(n) * cfg["hop"], cfg["win"], fs, clips)
    ok = clean & ~np.isnan(dev).any(1)
    d = np.abs(dev - lap)
    res = dict(setting=name, source=src, frames=int(n), frames_used=int(ok.sum()),
               mean_db=float(d[ok].mean()), worst_db=float(d[ok].max()),
               per_band_mean_db=d[ok].mean(0).round(3).tolist(), per_band_worst_db=d[ok].max(0).round(3).tolist(),
               per_class_mean_db={c: float(d[ok & (labels == c)].mean()) for c in CLASSES},
               board_vs_same_quantised_worst_db=float(np.abs(dev - sameq)[ok].max()),
               board_vs_same_quantised_mean_db=float(np.abs(dev - sameq)[ok].mean()),
               quantised_vs_laptop_mean_db=float(np.abs(sameq - lap)[ok].mean()))
    # heat map: class x band, mean |diff|
    H = np.array([d[ok & (labels == c)].mean(0) for c in CLASSES])
    fig, ax = plt.subplots(figsize=(10, 3.2))
    im = ax.imshow(H, aspect="auto", cmap="viridis")
    ax.set(yticks=range(len(CLASSES)), yticklabels=CLASSES, xlabel="mel band",
           title=f"{name} ({src}): mean |device - laptop| dB, overall {res['mean_db']:.2f}, worst {res['worst_db']:.1f}")
    fig.colorbar(im, ax=ax, label="dB"); fig.tight_layout()
    fig.savefig(f"{flow.FIG}/m5_heatmap_{name}_{src}.png", dpi=130); plt.close(fig)

    # nearest centroid: train on laptop features of 2/3 of the clips (k < 16 of each class)
    y = np.array([lab for _, lab in clips])
    train = np.array([cid % 24 < 16 for cid, _ in clips])
    Vlap, Vdev = clip_vectors(lap, clip_id, clean), clip_vectors(dev, clip_id, clean)
    res["acc_laptop_test"] = float(np.mean(nearest_centroid(Vlap[train], y[train], Vlap[~train]) == y[~train]))
    res["acc_device_test"] = float(np.mean(nearest_centroid(Vlap[train], y[train], Vdev[~train]) == y[~train]))
    return res


def run_all(sources=("numpy-sim", "board")):
    out = []
    for name, st in settings().items():
        if "numpy-sim" in sources:
            out.append(analyse(name, st))
        p = f"{flow.RES}/m5_board_{name}.npz"
        if "board" in sources and os.path.exists(p):
            z = np.load(p)
            n = 1 + (144 * st["fs"] - st["cfg"]["win"]) // st["cfg"]["hop"]
            out.append(analyse(name, st, dense(z["features"], z["frame_numbers"], n)))
    flow.save_json("m5_results", out)
    print("Mission 5: device vs laptop (laptop = float32 16 kHz filtered; 8 kHz row vs 8 kHz filtered)")
    print(f"  {'setting':18s} {'source':9s} {'mean dB':>8s} {'worst dB':>9s} {'dev-vs-sameQ worst':>19s} {'acc lap':>8s} {'acc dev':>8s}")
    for r in out:
        print(f"  {r['setting']:18s} {r['source']:9s} {r['mean_db']:8.3f} {r['worst_db']:9.2f} "
              f"{r['board_vs_same_quantised_worst_db']:19.4f} {r['acc_laptop_test']:8.3f} {r['acc_device_test']:8.3f}")
    return out


def board(b):
    """Stream all 144 clips once per extra setting and keep the board's features."""
    for name, st in settings().items():
        p = f"{flow.RES}/m5_board_{name}.npz"
        if name == "i16_S1" and os.path.exists(f"{flow.RES}/m4_full_raw.npz"):
            z = np.load(f"{flow.RES}/m4_full_raw.npz")       # the Mission 4 run is this setting already
            np.savez_compressed(p, features=z["features"], frame_numbers=z["frame_numbers"])
            continue
        if os.path.exists(p):
            continue
        x, _ = all_clips(st["fs"], st["aa"])
        print(f"  M5 stream {name}: {len(x) / st['fs']:.0f} s at speed=1")
        r = flow.stream(b, pack(x, st["fmt"], st["S"]), fmt=st["fmt"], scale=st["S"], speed=1.0, store="none", **st["cfg"])
        if not r.get("ok"):
            print(f"    failed: {r.get('error') or r.get('board')}")
            continue
        np.savez_compressed(p, features=r["features"], frame_numbers=r["frame_numbers"], first_sample=r["first_sample"])
        flow.save_json(f"m5_board_{name}_summary", flow.summary_of(r))
    return run_all(("board",))


if __name__ == "__main__":
    run_all(("numpy-sim",))
