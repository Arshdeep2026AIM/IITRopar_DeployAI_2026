# Edge AI Winter School — Train Once, Deploy Everywhere

Updated deployment guide | Ubuntu laptop, ESP32-S3, Raspberry Pi 5 and NVIDIA Jetson

## 1. Overview

Train one grayscale CNN in TensorFlow/Keras, export FP32 and full-integer INT8 TFLite, and benchmark the same model across devices. ONNX export is an optional parallel route for ONNX Runtime and TensorRT; it is not required for ESP32.

| Architecture | Input | Parameters |
|---|---|---:|
| Nano | 32 × 32 × 1 | 1,762 |
| Tiny (current default) | 64 × 64 × 1 | 25,442 |

Tiny uses Conv2D (16, 32, 64 filters), three max pools, average pooling, flatten, Dense(32), dropout (training only), and two output logits. Inputs are grayscale pixels normalized to [0,1]. INT8 calibration uses training samples only.

## 2. Install or update the project

If your current project already runs, skip extraction and proceed to section 3. Do not overwrite your working PSRAM firmware or trained models. For a fresh installation, place the four previously supplied ZIP files in Downloads and run:

```bash
cd ~/Downloads
unzip EdgeAI_ESP32_Arduino.zip
cd EdgeAI_ESP32_Arduino
unzip -o ../Indian_Face_Dataset_Update.zip
unzip -o ../EdgeAI_CNN_Upgrade.zip
unzip -o ../ESP32_Live_Update.zip
```

Order matters: the CNN upgrade replaces the older 32-pixel utilities, and the live update replaces the serial client. The CNN upgrade ZIP contains the older static-arena sketch; apply section 7 before flashing. Keep the complete upgraded `common/` directory.

```text
EdgeAI_ESP32_Arduino/
  data/fairface_indian/{train,val,test}/{class_0,class_1}/
  common/
  training/{train.py,export.py,verify_manifest.py}
  download_indian_dataset.py
  train_model.py
  embed_model.py
  models/
  laptop/infer.py
  raspberry_pi/infer.py
  jetson/infer.py
  esp32/{serial_infer.py,webcam_infer.py}
  arduino/ESP32_Inference/{ESP32_Inference.ino,model_data.h}
  benchmark/
```

## 3. Python environment (Ubuntu laptop)

For your existing environment:

```bash
conda activate edgeai
cd ~/Downloads/EdgeAI_ESP32_Arduino
```

For a new environment, assuming Conda is installed:

```bash
conda create -n edgeai python=3.11 -y
conda activate edgeai
cd ~/Downloads/EdgeAI_ESP32_Arduino
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import tensorflow as tf, numpy as np, cv2, serial; print(tf.__version__, np.__version__, cv2.__version__)'
```

Training dependencies: TensorFlow 2.15.1, NumPy 1.26.4, OpenCV 4.10.0.84, pyserial 3.5, Pillow and datasets. Use a graphical desktop for webcam windows.

## 4. Dataset preparation

FairFace (Kärkkäinen and Joo, WACV 2021), 0.25 crop configuration, adult (20+) Indian-labelled subset, balanced class counts. Review https://github.com/joojs/fairface and obtain appropriate approval before downloading/using the data. Labels are dataset appearance annotations, not actual gender identity or nationality. Do not use this demonstration for surveillance, access or consequential decisions. Webcam demos should be local, voluntary and limited to consenting adults; use the bundled circle/square dataset for a non-person alternative.

If `data/fairface_indian` already exists, do not download again.

```bash
python download_indian_dataset.py --accept-dataset-terms
cat data/fairface_indian/dataset_info.json
for s in train val test; do
  for c in class_0 class_1; do
    echo "$s/$c: $(find data/fairface_indian/$s/$c -type f | wc -l)"
  done
done
```

Class 0 = Male (dataset annotation); class 1 = Female (dataset annotation). The script keeps original training separate from holdout and divides holdout into validation/test; exact pixel duplicates are filtered, but identity-disjoint splits are not guaranteed. Existing dataset directories are not overwritten.

## 5. Train and export

Skip training if you want to retain the already benchmarked model. Training overwrites outputs. Back up first:

```bash
stamp=$(date +%Y%m%d-%H%M%S)
[ ! -d models ] || cp -a models "models_backup_$stamp"
[ ! -d benchmark ] || cp -a benchmark "benchmark_backup_$stamp"
[ ! -f arduino/ESP32_Inference/model_data.h ] || cp arduino/ESP32_Inference/model_data.h "model_data_$stamp.h"
```

Before training, inspect `training/train.py`. If it still contains `'history':history.history`, replace that expression with `'history':{k:[float(v) for v in values] for k,values in history.history.items()}` to prevent the reported NumPy float32 JSON serialization error.

```bash
python train_model.py --dataset fairface_indian --architecture tiny --epochs 50
```

Optional baseline (overwrites model outputs): `python train_model.py --dataset fairface_indian --architecture nano --epochs 50`. Synthetic rehearsal: `python train_model.py --dataset demo --architecture tiny --epochs 5`.

Expected outputs: `models/model.keras`, `model_fp32.tflite`, `model_int8.tflite`, `calibration.npy`, `test_set.npz`, `labels.json`, `training_metrics.json`, `manifest.json`, and `arduino/ESP32_Inference/model_data.h`.

```bash
python training/verify_manifest.py
ls -lh models/
cat models/labels.json
```

If training completed and saved Keras, calibration and test files but failed at JSON serialization, fix the source for future runs; export the saved weights without retraining (training metrics may still be missing):

```bash
python training/export.py --skip-onnx
python training/verify_manifest.py
python embed_model.py
```

## 6. Laptop inference

```bash
python laptop/infer.py --model models/model_fp32.tflite --benchmark --output benchmark/tiny_laptop_fp32.json
python laptop/infer.py --model models/model_int8.tflite --benchmark --output benchmark/tiny_laptop_int8.json
python laptop/infer.py --model models/model_int8.tflite --image "$(find data/fairface_indian/test/class_0 -type f | head -1)"
```

The benchmark uses matching `test_set.npz`, ten warmups and one thread by default. JSON and CSV are saved. Do not mix test vectors, labels and weights from different runs.

## 7. ESP32-S3 firmware and memory fix

Install Arduino IDE 2.x, Espressif ESP32 board package (Boards Manager URL if needed: https://espressif.github.io/arduino-esp32/package_esp32_index.json), and `Chirale_TensorFlowLite` via Library Manager. Select ESP32S3 Dev Module if appropriate for your board. Match flash size and PSRAM mode to actual module; OPI PSRAM only for octal PSRAM hardware. Select the correct USB port. For native USB enable USB CDC On Boot as appropriate; USB-to-UART uses UART0. Start at 115200 baud.

Open `arduino/ESP32_Inference/ESP32_Inference.ino`. Ensure `model_data.h` is beside it. If necessary regenerate with `python embed_model.py`.

If using the static-arena upgrade sketch, make these changes (skip if already applied):

1. Include `#include "esp_heap_caps.h"`.
2. Replace `alignas(16) static uint8_t arena[kArenaBytes];` with `static uint8_t* arena = nullptr;`.
3. In setup, before constructing the interpreter, insert:

```cpp
if (psramFound()) {
  arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(
      16, kArenaBytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
}
if (!arena) {
  arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(
      16, kArenaBytes, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
}
if (!arena) { Serial.println("ERROR arena allocation"); return; }
memset(arena, 0, kArenaBytes);
```

4. Replace `sizeof(arena)` in interpreter construction with `kArenaBytes`. Retain all six registered operators, including AveragePool2D. Default arena is 96 KiB; actual reported usage was 23,268 bytes. If allocation fails, inspect the library error before increasing arena size.
5. Verify, upload, open Serial Monitor at matching baud and reset. Expect `READY <sha256> <arena_used_bytes>`. Close Serial Monitor before running Python.

## 8. ESP32 inference and live benchmark

```bash
ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
python esp32/serial_infer.py --port /dev/ttyUSB0 --image "$(find data/fairface_indian/test/class_0 -type f | head -1)"
python esp32/serial_infer.py --port /dev/ttyUSB0 --benchmark --output benchmark/tiny_esp32_int8.json
```

Replace the port as needed (Windows example COM5). The host checks the embedded SHA256, sends 0xA5 0x5A followed by 4096 pixel bytes, and receives two logits and MCU Invoke time. The firmware quantizes inputs and executes the CNN. Live benchmark prints every sample, predicted/expected class, correctness, running accuracy, MCU and round-trip time. CSV rows are flushed incrementally; JSON summary is written on successful completion.

## 9. Webcam demo

```bash
python esp32/webcam_infer.py --port /dev/ttyUSB0 --camera 0 --interval 0
```

Press Space to start/pause; Q or Esc to exit. Use `--camera 1` for another camera, `--interval 0.5` for a half-second pause after each completed request. The laptop detects one face with OpenCV, crops and resizes it, sends pixels to ESP32 and displays the returned dataset class and latency. CNN execution occurs on ESP32. No images are saved by this script. Live accuracy has not been measured. The GUI is synchronous and may appear slow during serial requests.

## 10. Baud rate optimization and READY troubleshooting

The validated baseline uses 115200. For an optional speed experiment change `Serial.begin(115200)` to `Serial.begin(921600)` in firmware, reflash, and change `serial.Serial(port,115200,timeout=0.5)` to `serial.Serial(port,921600,timeout=0.5)` in `esp32/serial_infer.py`. Webcam inherits the MCU class, so no separate change is required. Upload speed is not the runtime baud rate. The latest reported READY timeout remains unresolved; do not claim 921600 has been validated.

If no READY response:

```bash
grep -nE 'Serial.begin|serial.Serial' arduino/ESP32_Inference/ESP32_Inference.ino esp32/serial_infer.py
ls -l /dev/ttyUSB* /dev/ttyACM* 2>/dev/null
sudo fuser -v /dev/ttyUSB0
```

Check both rates, close other serial programs, reset the board with Serial Monitor at the matching rate, check startup errors and correct port, then close monitor. If necessary revert both ends to 115200 and reflash. The client sends its READY query after two seconds; if board startup is slower, increase `time.sleep(2)` to `time.sleep(4)` in MCU initialization. For permission errors use `sudo usermod -aG dialout "$USER"`, then log out/in. For SHA mismatch regenerate header and flash matching model. For missing headers check Chirale library; for `.dram0.bss` overflow apply section 7.

## 11. Optional ONNX conversion (no retraining)

The supplied `training/export.py` already implements FP32 ONNX export (opset 13) and static QDQ INT8 ONNX quantization. `train_model.py` currently passes `--skip-onnx`. The following optional commands are proposed for the existing Python 3.11 / TF 2.15 environment; dependency compatibility and actual export have not been tested here. Use a cloned environment to protect the working one.

```bash
conda create -n edgeai-onnx --clone edgeai
conda activate edgeai-onnx
python -m pip install 'tf2onnx==1.16.1' 'onnx==1.16.1' 'onnxruntime==1.18.1'
python -m pip check
cp -a models "models_before_onnx_$(date +%Y%m%d-%H%M%S)"
python training/export.py
python training/verify_manifest.py
ls -lh models/*.onnx
```

This exporter also regenerates TFLite files. Check whether INT8 SHA256 changed; if so, run `python embed_model.py` and reflash before ESP32 use, or restore the original matching model set. ONNX INT8 QDQ is not the same binary or input contract as TFLite INT8. For future automatic ONNX export, remove `--skip-onnx` from the `run('training/export.py','--skip-onnx')` call after validating dependencies.

Quick ONNX Runtime validation using the held-out set (CPU, batch 1):

```bash
python - <<'PY'
import numpy as np, onnxruntime as ort, time
with np.load('models/test_set.npz') as d:
    x,y=d['x'],d['y'].reshape(-1)
for name in ('fp32','int8'):
    opt=ort.SessionOptions(); opt.intra_op_num_threads=1; opt.inter_op_num_threads=1
    s=ort.InferenceSession(f'models/model_{name}.onnx',sess_options=opt,providers=['CPUExecutionProvider'])
    key=s.get_inputs()[0].name
    for _ in range(10): s.run(None,{key:x[:1].astype(np.float32)})
    pred=[]; ms=[]
    for sample in x:
        feed={key:sample[None].astype(np.float32)}
        t=time.perf_counter(); out=s.run(None,feed)[0]; ms.append((time.perf_counter()-t)*1000)
        pred.append(np.argmax(out))
    print(name,'accuracy',np.mean(np.array(pred)==y),'median_ms',np.median(ms),'p95_ms',np.percentile(ms,95))
PY
conda activate edgeai
```

## 12. Raspberry Pi 5 and Jetson CPU deployment

Copy the project with matching generated models to each device (USB drive or scp; substitute actual account and host):

```bash
scp -r ~/Downloads/EdgeAI_ESP32_Arduino USER@DEVICE_IP:~/
```

On each device:

```bash
cd ~/EdgeAI_ESP32_Arduino
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install 'numpy<2' opencv-python
python -m pip install ai-edge-litert
```

If LiteRT has no wheel for the OS/Python/ARM64 combination, use a compatible `tflite-runtime` or TensorFlow distribution instead. The existing `common/lite.py` tries LiteRT, TFLite Runtime, then TensorFlow. Do not install desktop TensorFlow blindly on Jetson; use a JetPack-compatible runtime. These hardware environments have not been tested.

On Pi:

```bash
python raspberry_pi/infer.py --model models/model_fp32.tflite --benchmark
python raspberry_pi/infer.py --model models/model_int8.tflite --benchmark
```

On Jetson (CPU TFLite, not GPU):

```bash
python jetson/infer.py --model models/model_fp32.tflite --benchmark
python jetson/infer.py --model models/model_int8.tflite --benchmark
```

Optional Jetson GPU path after ONNX export: use JetPack-provided TensorRT and check `trtexec --help` (binary may be under `/usr/src/tensorrt/bin/`). Example for compatible versions:

```bash
trtexec --onnx=models/model_fp32.onnx --fp16 --saveEngine=models/model_fp16.engine
trtexec --loadEngine=models/model_fp16.engine
```

For INT8, a compatible TensorRT version may accept explicit QDQ ONNX directly; check supported operators and precision settings for your version. Do not assume successful conversion. `trtexec` timing alone does not measure held-out accuracy; a separate TensorRT inference runner is required. Build engines on target hardware. No TensorRT runner is included in the Arduino edition.

## 13. Measured results and next experiments

| Metric | ESP32-S3 measured (115200 baseline) |
|---|---:|
| Model size | 33,304 bytes |
| Test samples | 556 |
| Correct / incorrect | 456 / 100 |
| Accuracy | 82.0144% |
| Median Invoke | 173.998 ms |
| P95 Invoke | 174.015 ms |
| Median round trip | 538.110 ms |
| Arena used | 23,268 bytes |
| Reciprocal median Invoke | 5.75 FPS |
| Reciprocal median round trip | 1.86 FPS |

Webcam logs show 96 consecutive responses at about 174 ms MCU and 536.6–537.7 ms round trip. This is not a webcam accuracy test. The theoretical 921600-baud payload transfer is 44.44 ms (8N1), versus 355.56 ms at 115200; higher-rate results remain unmeasured. Compare laptop/Pi/Jetson on the same test vectors and thread settings; record runtime, hardware, latency, accuracy, power and energy per inference. Keep Invoke latency distinct from end-to-end latency. No power measurements or other device benchmark results are asserted here.

## 14. Validation and limitations

This README consolidates the original Arduino package, Indian dataset overlay, CNN upgrade, live inference overlay, firmware changes and user-reported hardware logs. The original project and overlay archives were inspected to confirm command names and ONNX export behavior. No local changes to your actual Ubuntu machine were made. Optional ONNX dependencies, Pi/Jetson deployment and higher baud rates require testing. The current physical board variant and latest READY timeout cause are not confirmed. This file is documentation, not a replacement firmware or Python source package.
