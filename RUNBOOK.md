# Team 25 (HotBox) -- Module 2 runbook

**Setup after cloning:** copy the course's `speech_pool.npz` (13 MB, not in this repo) next to `team_audio.py`, then
`python3 -m venv .venv && .venv/bin/pip install numpy pyserial matplotlib`.

## Already done (no board needed)

| Part | Where |
|---|---|
| Python env (numpy, pyserial, matplotlib) | `.venv/` |
| `quantise`, `dequantise`, `pack`, `unpack`, `sqnr_db`, `features` (README recipe) | `dsp.py` |
| Fast `features.h`: radix-2 FFT + twiddle table, max 0.0001 dB from NumPy (limit 0.05) | `doorbell_board_starter/features.h`, test `tests/test_features_host.py` |
| `cmdSave()` with LittleFS, mounts on the 16 MB "ffat" partition too | `doorbell_board_starter/doorbell_board_starter.ino` |
| A lost packet can't shift labels: board advances its sample count by the lost packets, restarts the window on the hop grid, frame number = first_sample / hop | same `.ino` |
| `slow=1` STREAM option = original DFT, for the "before" timing | `.ino` + `board_link.py` `extra=` |
| Mission 1-5 predictions, aliasing plots, SQNR, storage maths, features plots, labelling, simulated Mission 5 | `results/`, `figures/` |
| Data card (counts fill in after the board run) | `data_card.md` |
| Whole flow tested against a fake board on a pty | `tests/fake_board.py`, `tests/run_flow_fake.py` |

Originals are kept as `*.orig`.

## When the board arrives

1. Plug in **both** USB-C ports (USB and COM).
2. Flash the sketch with the right Tools settings:
   ```
   ./flash_board.sh
   ```
   Tools settings it uses (write these in the memo): ESP32S3 Dev Module, USB CDC On Boot = Enabled,
   Flash Size = 16MB, Partition Scheme = 16M Flash (3MB APP/9.9MB FATFS), PSRAM = OPI PSRAM.
   If it says "Failed to connect": hold **BOOT**, run it again, let go when it says "Connecting...".
3. Run every board measurement in order:
   ```
   .venv/bin/python run_all.py board
   ```
   It takes about 25-35 minutes. Halfway through it asks you to **unplug both cables, wait 5 s, replug, press Enter**
   (the power-cut test). Each step saves to `results/`; if something stops it, run the same command again and
   it carries on from the step that failed. To repeat one step: `--redo m3_board` (or `--redo all`).
4. Read `results/SUMMARY.md`, `data_card.md` and `figures/`. The dataset is `results/dataset_team25.npz`.

If the board's INFO shows `psram_size=0` or a small `fs_total`, the flow stops and tells you which Tools
setting is wrong.

## Still yours to do (needs people, not code)

- LLM log: before Mission 1, ask an LLM "bytes per second over USB to an ESP32-S3"; before Mission 3, ask
  "how long does a 512-point FFT take on an ESP32-S3". Log the answers next to our measured numbers.
- Mission records (8 headings each), the commitment memo, team reflection and roles, then the PDF.
- Zip as `team_25_module2/`.

## Order of the board flow

| Step | What it measures |
|---|---|
| `m1_board` | speed=0 at 115200 / 921600 / 2000000 on COM and on USB; samples_per_packet 8/64/320/1024; real-time table |
| `m3_board` | 10 s at speed=1: slow DFT vs FFT on USB and COM (compute_us, lag); speed sweep features on/off; win 25/hop 10, 13 MFCC |
| `m2_board_limits` | biggest SRAM and PSRAM buffer, filled and CRC-checked |
| `m4_speed_limits` | fastest zero-loss speed on COM (921600, 2 M) and USB |
| `m4_board` | all 144 clips at speed=1 into PSRAM, counts vs predictions, dataset, SAVE, skip=(10,11,200) run |
| `m2_replug` | after the power cut: CRC and dump of flash vs what we sent; did PSRAM survive |
| `m5_board` | 144 clips each as i8 S=1, i8 smaller S, 8 kHz without filter; heat maps; nearest-centroid accuracy |
