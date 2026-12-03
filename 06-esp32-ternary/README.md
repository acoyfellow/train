# 06 — `esp32-ternary`: 3-Brain 8 KB Micro-Model Lab on a $15 M5StickC Plus

Native C ESP-IDF firmware running **3 real `03-frozen-ternary` models (24.8 KB total, `0` linear multiplications)** on a **$15 M5StickC Plus (`ESP32-PICO-D4`, 0 PSRAM)** with live ST7789V2 LCD dashboard, AXP192 battery %, physical buttons, and **8 KB Over-the-Air (`POST /weights`) RAM brain hot-swap**.

## Measured Hardware Receipts (M5StickC Plus, ESP32-PICO-D4, 0 PSRAM)

- **Cold boot → Wi-Fi SoftAP + HTTP + LCD live:** `2.21 s` (including 50× on-chip boot benchmark)
- **Inference latency (50× avg on-chip):** **`3.20 ms` (`3,205 µs`)**, **`0` linear multiplications**
- **Embedded models (24.8 KB total in flash, active 8 KB in RAM):**
  - `ROUTER` (`05-layer05/router.tbin`, `8,256 B`, `94%` high-conf acc)
  - `GUARD` (`05-layer05/guard.tbin`, `8,256 B`, `93%` acc / `93%` unsafe recall)
  - `NIGHTGLS` (`nightglass.tbin`, `8,272 B`, `92%` pure / `90%` hybrid on 50 locked unseen receipts)
- **Free internal DRAM with Wi-Fi SoftAP + HTTP + LCD + 8 KB RAM model:** **`206,268 bytes` free**
- **Note on `espworkerd` (0-PSRAM finding):** Trimming Wi-Fi/lwIP buffers in `sdkconfig.defaults` got full `kossnocorp/espworkerd` (`KJ` + `JSG` + `QuickJS-NG`) past Web API class registration at `177 KB` free DRAM, but parsing a 30 KB JS module hit QuickJS-NG's internal heap ceiling. Native C `03-frozen-ternary` leaves **206 KB free**.

## Controls & HTTP API

Join open Wi-Fi SoftAP **`ternary-esp32`** (`http://192.168.4.1`):

- **`BtnA` (big front, `GPIO 37`):** runs a live 50× on-chip benchmark, blinks red LED (`GPIO 10`), updates `US` & `RUNS` on screen.
- **`BtnB` (side, `GPIO 39`):** cycles the active 8 KB brain (`ROUTER` → `GUARD` → `NIGHTGLS`) and re-benchmarks it.
- **`GET /info`:** returns `{ board, brain, bytes, weightGen, avgUs, runs, batteryPct, freeHeap }`.
- **`POST /route`:** sends text body, runs active 8 KB ternary model on-chip, returns `{ brain, class, topic, confidence, us, weightGen }`.
- **`POST /weights`:** streams raw `8,256` or `8,272` byte `.tbin` payload straight into live RAM (`weightGen++`, zero re-flash).

## Build & Flash (ESP-IDF v5.4.1)

```bash
# Optional: regenerate main/models_tbin.h from .tbin files
node scripts/gen-models-header.mjs

source ~/esp/esp-idf/export.sh
idf.py set-target esp32
idf.py build

# M5StickC Plus FTDI chip flashes reliably at 115200 baud
esptool.py --chip esp32 -p /dev/cu.usbserial-<serial> -b 115200 \
  --before=default_reset --after=hard_reset write_flash \
  --flash_mode dio --flash_freq 40m --flash_size 4MB \
  0x1000 build/bootloader/bootloader.bin \
  0x10000 build/ternary_esp32.bin \
  0x8000 build/partition_table/partition-table.bin
```
