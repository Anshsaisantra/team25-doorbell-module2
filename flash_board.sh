#!/bin/zsh
# flash_board.sh -- compile and upload doorbell_board_starter with team 25's Tools settings.
#   ./flash_board.sh            compile + upload (port found automatically)
#   ./flash_board.sh compile    compile only
#   PORT=/dev/cu.usbserial-XXXX ./flash_board.sh
#
# Tools settings (Arduino IDE equivalent):
#   Board: ESP32S3 Dev Module | USB CDC On Boot: Enabled | Flash Size: 16MB (128Mb)
#   Partition Scheme: 16M Flash (3MB APP/9.9MB FATFS) | PSRAM: OPI PSRAM
set -e
cd "$(dirname "$0")"
FQBN="esp32:esp32:esp32s3:CDCOnBoot=cdc,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,PSRAM=opi"

if ! arduino-cli core list | grep -q '^esp32:esp32'; then
  echo "installing esp32 core (one time, ~500 MB)..."
  arduino-cli core update-index
  arduino-cli core install esp32:esp32
fi

arduino-cli compile --fqbn "$FQBN" --output-dir build doorbell_board_starter
[[ "$1" == "compile" ]] && exit 0

if [[ -z "$PORT" ]]; then
  # prefer the COM (USB-UART bridge) port: its auto-reset makes uploads reliable
  PORT=$(ls /dev/cu.usbserial-* /dev/cu.wchusbserial* /dev/cu.SLAB_USBtoUART* 2>/dev/null | head -1)
  [[ -z "$PORT" ]] && PORT=$(ls /dev/cu.usbmodem* 2>/dev/null | head -1)
fi
[[ -z "$PORT" ]] && { echo "no board port found; plug it in or set PORT=..."; exit 1; }
echo "uploading to $PORT (if it says 'Failed to connect', hold BOOT and run again)"
arduino-cli upload --fqbn "$FQBN" -p "$PORT" --input-dir build doorbell_board_starter
sleep 2
.venv/bin/python board_link.py --port "$PORT" info || true
