# Data card: team 25 (HotBox) doorbell log-mel dataset

**File:** `results/dataset_team25.npz` -- keys `features` (frames x 40, float32 dB), `label`, `clip_id`, `first_sample`,
`frame_number`, `straddle` (True = frame crosses a clip boundary, excluded from training), `compute_us`.

**Source.** 144 one-second clips from `team_audio.py` team 25 (24 each of on, off, stop, go, _unknown, _silence).
Words are synthetic TTS voices from `speech_pool.npz`; the room adds noise, 50 Hz mains hum
and a 6726 Hz regulator whine.

**Stream settings.** 16 kHz with the mic's anti-alias filter, int16, S = 1.0, 320 samples per packet, speed = 1
(real time), port COM at 2,000,000 baud. Features computed on the ESP32-S3: win 480 (30 ms), hop 320 (20 ms),
nfft 512, 40 HTK mel bands 20 Hz..8 kHz, 10 log10(max(band, 1e-10)).

**Frames per class (clean, not straddling).** {'on': 1176, 'off': 1176, 'stop': 1176, 'go': 1176, '_unknown': 1176, '_silence': 1176}. 49 clean frames per clip; frame 49 of every clip straddles
into the next clip and is flagged, not labelled (143 frames).

**What was lost and how we know.** Full run: packets sent 7200, board frames_ok
7201 (packets + END), seq_gaps 0, bad_crc 0,
bad_crc_back 0, samples 2304000 of 2304000,
features 7199 of 7199 (lost 0).
Sequence numbers detect missing packets; CRC detects damaged ones. A deliberate skip of packets (10, 11, 200)
lost exactly frames [9, 10, 11, 199, 200] (predicted [9, 10, 11, 199, 200]), and every later frame kept its
first_sample = k*hop, so labels did not shift.

**Known problems.** Synthetic voices only; one room per team; the whine sits in the top mel bands of every clip;
silence clips are pure room noise; 49 frames per clip are not independent (clip-level splits only); int16 at S=1
wastes ~2.7 dB of range (peak 0.73).

**Do not use it for.** Speaker identification, real-world accuracy claims, other rooms or microphones, or
frame-level train/test splits that put frames of one clip on both sides.
