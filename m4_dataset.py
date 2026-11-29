"""Mission 4: nothing lost (loss accounting, labelled dataset, data card).

    python m4_dataset.py        # predictions + a dry run of the labelling on NumPy features (no board)
Board streams run from run_all.py; the dataset is written to results/dataset_team25.npz.
"""
import zlib

import numpy as np

import flow
from dsp import TEAM, all_clips, features, frame_labels, pack, unpack
from team_audio import CLASSES

CFG = dict(fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0)
SPP = 320
SKIP = (10, 11, 200)


def predictions(n_clips=144, cfg=CFG, spp=SPP):
    n = n_clips * cfg["fs"]
    p = dict(samples=n, packets=-(-n // spp), end_frames=1,
             feature_frames=1 + (n - cfg["win"]) // cfg["hop"],
             frames_per_clip=cfg["fs"] // cfg["hop"])
    # per clip: frames fully inside the clip vs straddling into the next one
    inside = sum(1 for k in range(p["feature_frames"]) if (k * cfg["hop"]) // cfg["fs"] == (k * cfg["hop"] + cfg["win"] - 1) // cfg["fs"])
    p["frames_inside_a_clip"], p["frames_straddling"] = inside, p["feature_frames"] - inside
    # with SKIP: each lost packet of 320 samples kills the frames that overlap it
    lost = set()
    for s in SKIP:
        a, b = s * spp, (s + 1) * spp - 1
        lost |= {k for k in range(p["feature_frames"]) if k * cfg["hop"] <= b and k * cfg["hop"] + cfg["win"] - 1 >= a}
    p["skip_lost_frames_pred"] = sorted(lost)
    return p


def build_dataset(r, cfg=CFG, name="dataset_team25"):
    """Label every board frame from first_sample and save features, label, clip id, first_sample."""
    _, clips = all_clips(cfg["fs"], True)
    clip_id, labels, clean = frame_labels(r["first_sample"], cfg["win"], cfg["fs"], clips)
    path = f"{flow.RES}/{name}.npz"
    np.savez_compressed(path, features=np.asarray(r["features"], np.float32), label=labels.astype(str),
                        clip_id=clip_id, first_sample=np.asarray(r["first_sample"]), frame_number=np.asarray(r["frame_numbers"]),
                        straddle=~clean, compute_us=np.asarray(r["compute_us"]), cfg=str(cfg), team=TEAM)
    per_class = {c: int(np.sum((labels == c) & clean)) for c in CLASSES}
    return path, per_class, int((~clean).sum())


def check_counts(r, pred, skip=()):
    b = r["board"] or {}
    c = dict(packets_sent=r["packets_sent"], packets_pred=pred["packets"] - len(skip),
             frames_ok=b.get("frames_ok"), frames_ok_pred=pred["packets"] - len(skip) + 1,
             seq_gaps=b.get("seq_gaps"), seq_gaps_pred=len(skip), bad_crc=b.get("bad_crc"), bad_crc_back=r["bad_crc_back"],
             samples=b.get("samples"), samples_pred=pred["samples"], dup=b.get("dup"), uart_errors=b.get("uart_errors"),
             expected_features=r["expected_features"], received_features=len(r["features"]), lost_features=r["lost_features"])
    c["all_match"] = (c["packets_sent"] == c["packets_pred"] and c["frames_ok"] == c["frames_ok_pred"]
                      and c["seq_gaps"] == c["seq_gaps_pred"] and c["bad_crc"] == 0 and c["bad_crc_back"] == 0
                      and c["samples"] == c["samples_pred"])
    return c


def offline():
    p = predictions()
    flow.save_json("m4_predictions", p)
    print("Mission 4 predictions for 144 clips, 16 kHz i16, spp 320, win 480 hop 320:")
    for k in ("samples", "packets", "feature_frames", "frames_inside_a_clip", "frames_straddling"):
        print(f"  {k:22s} {p[k]:,}")
    print(f"  skip={SKIP} should lose frames {p['skip_lost_frames_pred']}")
    # dry run of the labelling with NumPy features in place of the board's
    x, clips = all_clips(16000, True)
    F = features(unpack(pack(x, "i16"), "i16"), **CFG)
    fake = dict(features=F, first_sample=np.arange(len(F)) * CFG["hop"], frame_numbers=np.arange(len(F)),
                compute_us=np.zeros(len(F), int))
    path, per_class, dropped = build_dataset(fake, name="dataset_team25_numpy_preview")
    print(f"  labelling dry run -> {path}: {per_class}, {dropped} straddling frames flagged")
    return p


def board(b, port="USB", speed=1.0, store="psram", baud=None):
    if baud:
        b.set_baud(baud)
    x, clips = all_clips(16000, True)
    pay = pack(x, "i16")
    pred = predictions()
    out = {"pred": pred, "port": port, "baud": baud}

    print(f"  full run: 144 clips at speed={speed} on {port}, store={store} (about {len(x) / 16000 / max(speed, 1e-9):.0f} s)")
    r = flow.stream(b, pay, fmt="i16", speed=speed, store=store, samples_per_packet=SPP, **CFG)
    if not r.get("ok"):
        raise RuntimeError(f"full stream failed: {r.get('error')}")
    out["full"] = flow.summary_of(r)
    out["full_counts"] = check_counts(r, pred)
    path, per_class, dropped = build_dataset(r)
    out.update(dataset=path, frames_per_class=per_class, straddling_dropped=dropped)
    np.savez_compressed(f"{flow.RES}/m4_full_raw.npz", features=r["features"], first_sample=r["first_sample"],
                        frame_numbers=r["frame_numbers"], compute_us=r["compute_us"], lag_s=r["lag_s"])
    print(f"    counts match predictions: {out['full_counts']['all_match']}  {out['full_counts']}")
    print(f"    dataset -> {path}  frames per class {per_class}")
    full_feats = dict(zip(r["frame_numbers"].tolist(), r["features"]))
    crc_store = b.crc(store)
    out["store_crc"] = dict(board=crc_store, laptop=f"{zlib.crc32(pay):08x}", match=crc_store.get("crc") == zlib.crc32(pay))

    # SAVE now, while the full recording is in PSRAM (live-check order: stream, SAVE, replug, dump, CRC)
    try:
        out["save"] = b.save()
        print(f"    SAVE: {out['save']}")
    except Exception as e:
        out["save"] = {"error": str(e)}
        print(f"    SAVE failed: {e}")
    flow.save_json("m4_board", out)

    # the skip run: stored in SRAM? no -- store none, so the PSRAM copy we just saved is left alone
    print(f"  skip run: skip={SKIP}")
    r2 = flow.stream(b, pay, fmt="i16", speed=speed, store="none", samples_per_packet=SPP, skip=SKIP, **CFG)
    if r2.get("ok"):
        got = set(r2["frame_numbers"].tolist())
        missing = sorted(set(range(r2["expected_features"])) - got)
        # labels can't shift: every frame number that came back has the same first_sample and the same features
        same_first = bool(np.all(r2["first_sample"] == r2["frame_numbers"] * CFG["hop"]))
        common = [k for k in r2["frame_numbers"].tolist() if k in full_feats]
        drift = float(max((np.abs(full_feats[k] - f).max() for k, f in zip(r2["frame_numbers"].tolist(), r2["features"])
                           if k in full_feats), default=np.nan))
        out["skip"] = dict(summary=flow.summary_of(r2), counts=check_counts(r2, pred, SKIP), missing_frames=missing,
                           missing_pred=pred["skip_lost_frames_pred"], missing_match=missing == pred["skip_lost_frames_pred"],
                           first_sample_on_grid=same_first, frames_compared=len(common), max_feature_diff_vs_full=drift)
        print(f"    seq_gaps={r2['board']['seq_gaps']} missing frames {missing} (predicted {pred['skip_lost_frames_pred']})")
        print(f"    first_sample still k*hop after the gaps: {same_first}; max diff vs full run on the same frames {drift:.4f} dB")
    flow.save_json("m4_board", out)
    if baud:
        b.set_baud(921600)          # leave the UART at its boot speed for the next step
    return out


def speed_limits(usb, com):
    """Fastest zero-loss speed on each port (features on, 10 s of audio)."""
    x, _ = all_clips(16000, True)
    pay = pack(x[:160000], "i16")
    out = []
    for name, b, bauds in (("COM", com, (921600, 2000000)), ("USB", usb, (0,))):
        if not b:
            continue
        for baud in bauds:
            if name == "COM":
                b.set_baud(baud)
            for sp in (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32):
                r = flow.stream(b, pay, fmt="i16", speed=sp, samples_per_packet=SPP, **CFG)
                bd = r.get("board") or {}
                zero = bool(r.get("ok") and r["lost_features"] == 0 and not bd.get("seq_gaps") and not bd.get("bad_crc")
                            and not r["bad_crc_back"] and bd.get("frames_ok") == r["packets_sent"] + 1)
                out.append(dict(port=name, baud=baud, speed=sp, zero_loss=zero, **flow.summary_of(r)))
                print(f"  {name} baud={baud} speed={sp}: zero_loss={zero} lost={r.get('lost_features')} "
                      f"gaps={bd.get('seq_gaps')} bad_crc={bd.get('bad_crc')} uart_err={bd.get('uart_errors')}")
                if not zero:
                    break
    if com:
        com.set_baud(921600)
    flow.save_json("m4_speed_limits", out)
    return out


if __name__ == "__main__":
    offline()
