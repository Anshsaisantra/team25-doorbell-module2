"""Compile features.h for the laptop and check it against dsp.features (README: within 0.05 dB).
Run:  .venv/bin/python tests/test_features_host.py"""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dsp import TEAM, features, pack, unpack
from team_audio import get_clip

HERE = os.path.dirname(os.path.abspath(__file__))
EXE = os.path.join(HERE, "feat_host")
subprocess.run(["c++", "-O2", "-std=c++17", "-o", EXE, os.path.join(HERE, "feat_host.cpp")], check=True)


def host(x, slow, fs, win, hop, nfft, mels, mfcc):
    r = subprocess.run([EXE, *map(str, (fs, win, hop, nfft, mels, mfcc, int(slow)))],
                       input=np.asarray(x, "<f4").tobytes(), capture_output=True, check=True)
    return np.frombuffer(r.stdout, "<f4").reshape(-1, mfcc or mels)


worst = 0.0
for cid in (0, 30, 60, 90, 110, 130):                  # one clip of each class
    for fs, win, hop, nfft, mels, mfcc in [(16000, 480, 320, 512, 40, 0), (16000, 400, 160, 512, 40, 0),
                                           (16000, 480, 320, 512, 40, 13), (8000, 240, 160, 256, 40, 0)]:
        x = unpack(pack(get_clip(TEAM, cid, fs, True), "i16"), "i16")   # same quantised samples as the board
        ref = features(x, fs, win, hop, nfft, mels, mfcc)
        for slow in (False, True):
            if slow and cid != 0:
                continue                                 # the slow DFT is slow on the laptop too; one clip is enough
            d = np.abs(host(x, slow, fs, win, hop, nfft, mels, mfcc) - ref).max()
            worst = max(worst, d)
            print(f"clip {cid:3d} fs={fs} win={win} hop={hop} mfcc={mfcc:2d} {'dft' if slow else 'fft'}: max |diff| = {d:.5f} dB")
assert worst < 0.05, worst
print(f"PASS worst {worst:.5f} dB < 0.05 dB")
