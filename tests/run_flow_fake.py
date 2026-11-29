"""Dry-run run_all.py board against tests/fake_board.py (pty). Speeds forced to 0, baud fixed: tests code paths only."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import glob, shutil
import serial.serialposix
import board_link, flow
serial.serialposix.Serial._set_special_baudrate = lambda self, b: None   # a pty has no baud rate
out = sys.argv[2]
flow.RES, flow.FIG = out, out
os.makedirs(out, exist_ok=True)
for f in glob.glob(os.path.join(flow.ROOT, 'results', '*_offline.json')) + glob.glob(os.path.join(flow.ROOT, 'results', '*_predictions.json')):
    shutil.copy(f, out)
board_link.Board.set_baud = lambda self, r: None
_open, _stream = flow.open_board, board_link.Board.stream
flow.open_board = lambda p, baud=921600, tries=15: _open(p, 115200, tries)
board_link.Board.stream = lambda self, pay, **kw: _stream(self, pay, **{**kw, "speed": 0})
import run_all
port = sys.argv[1]
run_all.__dict__["__name__"] = "x"
import argparse
a = argparse.Namespace(usb=port, com=None, redo=[], force=False, no_replug=True)
run_all.board(a)
