"""fake_board.py -- a pretend ESP32 on a pseudo-terminal, speaking the sketch's protocol.
Only for testing the laptop flow without hardware. Timings and port speeds are NOT real.

    .venv/bin/python tests/fake_board.py        # prints the port name, then serves until Ctrl-C
"""
import os, struct, sys, time, tty, zlib
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dsp import features

PSRAM, SRAM, FS_TOTAL = 8_386_000, 310_000, 10_000_000
flash = {"data": None}
store = {"buf": None, "where": "none", "cap": 0}


def frame(t, seq, pl):
    body = t + struct.pack("<IH", seq, len(pl)) + pl
    return b"\xB5\x5B" + body + struct.pack("<I", zlib.crc32(body))


def kv(line):
    return dict(t.split("=", 1) for t in line.split()[1:] if "=" in t)


class Fake:
    def __init__(self, fd):
        self.fd, self.buf = fd, bytearray()

    def read(self, n=1, timeout=None):
        t0 = time.time()
        while len(self.buf) < n:
            try:
                self.buf += os.read(self.fd, 65536)
            except BlockingIOError:
                if timeout is not None and time.time() - t0 > timeout:
                    return None
                time.sleep(0.0005)
        out = bytes(self.buf[:n]); del self.buf[:n]; return out

    def w(self, b):
        while b:
            try:
                k = os.write(self.fd, b); b = b[k:]
            except BlockingIOError:
                time.sleep(0.001)

    def line(self):
        s = b""
        while not s.endswith(b"\n"):
            s += self.read(1)
        return s.decode().strip()

    def stream(self, line):
        o = kv(line)
        fs, win, hop, nfft = int(o.get("fs", 16000)), int(o.get("win", 480)), int(o.get("hop", 320)), int(o.get("nfft", 512))
        mels, mfcc, featon = int(o.get("mels", 40)), int(o.get("mfcc", 0)), o.get("feat", "1") != "0"
        fmt, S, where, want = o.get("fmt", "i16"), float(o.get("scale", 1)), o.get("store", "none"), int(o.get("max", 0))
        bps = {"f32": 4, "i16": 2, "i8": 1}[fmt]
        store.update(buf=None, where="none", cap=0)
        if where != "none":
            lim = PSRAM if where == "psram" else SRAM
            if want > lim:
                self.w(f"ERR alloc {where} want={want} largest={lim}\n".encode()); return
            store.update(buf=bytearray(), where=where, cap=want)
        self.w(f"READY fs={fs} fmt={fmt} win={win} hop={hop} nfft={nfft} out={mfcc or mels} feat={int(featon)} "
               f"store={store['where']} cap={store['cap']}\n".encode())
        st = dict(ok=0, gaps=0, samples=0, feats=0, last=-1, t0=None, tl=0)
        x = np.zeros(0, np.float32); x0 = 0; skip_until = 0; spp = 0
        while True:
            m = self.read(1, timeout=3.0)
            if m is None:
                why = "timeout"; break
            if m != b"\xA5" or self.read(1) != b"\x5A":
                continue
            st["t0"] = st["t0"] or time.time()
            h = self.read(7); t = h[:1]; seq, ln = struct.unpack("<IH", h[1:])
            pl = self.read(ln) if ln else b""; (crc,) = struct.unpack("<I", self.read(4))
            if zlib.crc32(h + pl) != crc:
                continue
            missing = seq - (st["last"] + 1); st["last"] = seq; st["ok"] += 1; st["tl"] = time.time()
            if t == b"E":
                st["gaps"] += missing; why = "end"; break
            spp = spp or ln // bps
            if missing:
                st["gaps"] += missing; lost = missing * spp
                if store["buf"] is not None:
                    store["buf"] += bytes(min(lost * bps, store["cap"] - len(store["buf"])))
                st["samples"] += lost; x = np.zeros(0, np.float32)
                x0 = skip_until = -(-st["samples"] // hop) * hop
            if store["buf"] is not None:
                store["buf"] += pl[: store["cap"] - len(store["buf"])]
            v = (np.frombuffer(pl, "<f4") if fmt == "f32" else
                 np.frombuffer(pl, "<i2" if fmt == "i16" else np.int8).astype(np.float32) / (32767 if fmt == "i16" else 127) * S)
            g0 = st["samples"]; st["samples"] += len(v)
            if not featon:
                continue
            if g0 < skip_until:
                v = v[skip_until - g0:]
            if len(x) == 0:
                x0 = max(g0, skip_until)
            x = np.r_[x, v]
            while len(x) >= win:
                f = features(x[:win], fs, win, hop, nfft, mels, mfcc)[0].astype("<f4")
                self.w(frame(b"F", x0 // hop, struct.pack("<II", x0, 150) + f.tobytes()))
                st["feats"] += 1; x = x[hop:]; x0 += hop
        n = len(store["buf"]) if store["buf"] is not None else 0
        txt = (f"why={why} frames_ok={st['ok']} bad_crc=0 bad_len=0 seq_gaps={st['gaps']} dup=0 samples={st['samples']} "
               f"stored={n} where={store['where']} store_full=0 features={st['feats']} max_us=160 avg_us=150 uart_errors=0 "
               f"ms={int(1000 * (st['tl'] - (st['t0'] or st['tl'])))}")
        self.w(frame(b"S", 0, txt.encode()))

    def serve(self):
        while True:
            line = self.line(); c = line.split()
            if not c:
                continue
            a = c[1] if len(c) > 1 else ""
            if c[0] == "PING": self.w(b"PONG\n")
            elif c[0] == "INFO":
                self.w(f"INFO cpu_mhz=240 heap_free=330000 heap_largest={SRAM} psram_size=8388608 psram_free={PSRAM} "
                       f"psram_largest={PSRAM} flash_chip=16777216 fs_total={FS_TOTAL} fs_used=0 "
                       f"stored={len(store['buf'] or b'')} where={store['where']}\n".encode())
            elif c[0] == "BAUD": self.w(f"OK BAUD {a}\n".encode())
            elif c[0] == "STREAM": self.stream(line)
            elif c[0] == "FREE": store.update(buf=None, where="none"); self.w(b"OK FREE\n")
            elif c[0] == "SAVE":
                b = bytes(store["buf"] or b"")
                if not b: self.w(b"ERR nothing stored\n")
                else: flash["data"] = b; self.w(f"OK SAVE n={len(b)} us=1 crc={zlib.crc32(b):08x}\n".encode())
            elif c[0] in ("DUMP", "CRC"):
                b = flash["data"] if a == "flash" else (bytes(store["buf"]) if store["where"] == a and store["buf"] is not None else b"")
                b = b or b""
                if c[0] == "CRC": self.w(f"CRC where={a} n={len(b)} crc={zlib.crc32(b) if b else 0:08x}\n".encode())
                else: self.w(f"DATA {len(b)}\n".encode() + b)
            else: self.w(f"ERR unknown command: {line}\n".encode())


if __name__ == "__main__":
    m, s = os.openpty()
    tty.setraw(s); tty.setraw(m)
    os.set_blocking(m, False)
    print(os.ttyname(s), flush=True)
    Fake(m).serve()
