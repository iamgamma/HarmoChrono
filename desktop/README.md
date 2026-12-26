# HarmoChrono Studio Desktop — Windows & Linux (Tauri v2 + Native Rust Engine)

High-performance cross-platform desktop application for **HarmoChrono v1.2** combining the **HarmoChrono Studio** interface (Tauri v2 WebView2 / WebKitGTK) with a **100% Native Rust** audio & ONNX Runtime engine (`hc-engine`).

- **Zero-GC Real-Time Audio Path**: Wait-free SPSC ring buffers (`rtrb`), pre-allocated SIMD-friendly FP32 RealFFT STFT/iSTFT + Exact OLA, Kaiser FIR streaming resampler, Windows **WASAPI + MMCSS (`"Pro Audio"`)**, and Linux native **PipeWire / PulseAudio (`libpulse-simple`)** + ALSA fallback.
- **Lowest Live Call Latency**: Supports **10 ms 1-frame (`B1`)** models (**50.0 ms** algorithmic delay at 16 kHz / **52.67 ms** at 48 kHz) alongside Studio `B4`/`B8` GPU graphs.
- **Hardware Acceleration**:
  - **CPU INT8 SIMD** (AVX2 / AVX-512 — lowest per-hop latency for live Mic → Virtual Mic on both Windows and Linux)
  - **Windows DirectML GPU** (DX12 — works across NVIDIA, AMD Radeon, and Intel Arc/Iris GPUs)
  - **NVIDIA CUDA GPU** (Windows & Linux via `--features cuda`)
- **All 4 HarmoChrono Studio Tools**:
  1. **Voice Clean** — real-time noise removal & voice isolation (16 kHz / 48 kHz mono)
  2. **Music Splitter** — real-time stereo vocal/accompaniment separation (`vocals + accomp == original`)
  3. **Voice Lock** — 16 kHz target speaker extraction (`Keep` / `Mute` / `Clean all`) with CAM++ voiceprint kept strictly in volatile RAM
  4. **Local Files Lab** — native multi-format decoding (`WAV`, `MP3`, `FLAC`, `OGG`, `M4A/AAC`, `MP4`) via `symphonia` and atomic WAV export via `hound`
- **Virtual Microphone Routing + Independent Headphone Monitor**:
  - **Linux**: **1-Click native PipeWire / PulseAudio Virtual Microphone** created directly inside the app (zero `sudo`, zero external driver!).
  - **Windows**: Auto-detects WHQL-signed virtual audio cables (`CABLE Input (VB-Audio Virtual Cable)`, `VoiceMeeter Input`, `Virtual Audio Cable`, etc.).
  - **System Tray**: Closing the window while live Mic → Virtual Mic filtering is active minimizes cleanly to the system tray.

---

## Linux — Native Build, 1-Click Virtual Mic & Packages

### 1. Build & Run Locally (Arch / CachyOS / Ubuntu / Fedora)

```bash
# Build optimized release binary: desktop/target/release/harmochrono-studio
./desktop/scripts/build-linux.sh

# Build and install directly to ~/.local/bin + Application Menu (no sudo needed)
./desktop/scripts/build-linux.sh --install-local

# Optional: enable NVIDIA CUDA acceleration
./desktop/scripts/build-linux.sh --cuda --install-local

# Build distribution packages (.deb, .rpm, .AppImage, or Arch/CachyOS pacman)
./desktop/scripts/build-linux.sh --packages deb,rpm,appimage
./desktop/scripts/build-linux.sh --packages pacman
```

### 2. 1-Click Virtual Microphone on Linux (PipeWire / PulseAudio)

No root privileges or external drivers are required on Linux:

1. Open **HarmoChrono Studio** and click **Create Virtual Mic** (or run `./desktop/scripts/setup-linux-virtual-mic.sh create`).
   - Creates virtual sink `HarmoChrono_Virtual_Sink` and real virtual microphone source `HarmoChrono_Virtual_Mic` (using `module-remap-source` so Chrome/Meet, Discord, Zoom, Slack, Teams, and OBS list it as a normal Microphone).
2. HarmoChrono Studio automatically routes processed audio to **`[Virtual Mic] HarmoChrono_Virtual_Sink`**.
3. Load **Base 16k · 10ms** (50 ms delay) and click **Start Mic → Virtual Mic**.
4. In **Zoom, Discord, Google Meet (Chrome/Firefox), OBS, or Telegram**, select **`HarmoChrono_Virtual_Mic`** as your Microphone.
5. Remove the virtual microphone anytime via **Settings → Remove Virtual Mic** or `./desktop/scripts/setup-linux-virtual-mic.sh remove`.

### 3. Automated GitHub Actions Linux Release

Trigger **Actions → Linux Desktop Build (Tauri v2)** (`.github/workflows/linux-desktop.yml`) to build and download `.deb`, `.rpm`, and `.AppImage` packages built on `ubuntu-24.04`.

---

## Windows — Build `.exe`/`.msi` & Virtual Mic Setup

### 1. Virtual Microphone Setup (Zoom / Discord / Teams / OBS)

1. Install free WHQL-signed **VB-Audio Virtual Cable**:
   ```powershell
   powershell -ExecutionPolicy Bypass -File desktop\scripts\install-vbcable.ps1
   ```
2. In **HarmoChrono Studio**, select your physical **Microphone** as Input and **`[Virtual Mic] CABLE Input (VB-Audio Virtual Cable)`** as Output, load **Base 16k · 10ms**, and click **Start Mic → Virtual Mic**.
3. In **Zoom / Discord / Microsoft Teams / Google Meet / OBS**, select **`CABLE Output (VB-Audio Virtual Cable)`** as Microphone.

### 2. Build Windows Installers (`.exe` NSIS + `.msi`)

```powershell
# Build with DirectML GPU + CPU INT8 support
powershell -ExecutionPolicy Bypass -File desktop\scripts\build-windows.ps1

# Optional: include NVIDIA CUDA alongside DirectML
powershell -ExecutionPolicy Bypass -File desktop\scripts\build-windows.ps1 -Cuda
```

Or run **Actions → Windows Desktop Build (Tauri v2)** (`.github/workflows/windows-desktop.yml`) on GitHub to download `HarmoChrono-Studio-Windows-x64` artifacts.

---

## Hướng dẫn nhanh cho Linux & Windows (Tiếng Việt)

### Trên Linux (Arch / CachyOS / Ubuntu / Fedora)
1. **Biên dịch và cài vào menu ứng dụng (không cần `sudo`)**:
   ```bash
   ./desktop/scripts/build-linux.sh --install-local
   ```
   (Hoặc chạy trực tiếp file biên dịch sẵn tại `desktop/target/release/harmochrono-studio`).
2. **Tạo Micro ảo trong 1 cú nhấp (PipeWire / PulseAudio)**:
   - Mở **HarmoChrono Studio** → bấm **Tạo Mic ảo ngay** (hoặc chạy `./desktop/scripts/setup-linux-virtual-mic.sh create`).
   - Chọn **Micro đầu vào** là micro thật, tải model **Base 16k · 10ms** (trễ chỉ 50 ms) và bấm **Bắt đầu lọc Mic → Virtual Mic**.
   - Trong **Zoom, Discord, Google Meet (Chrome/Firefox), OBS, Telegram**, chọn Microphone là **`HarmoChrono_Virtual_Mic`**.

### Trên Windows
1. Cài VB-Cable bằng `desktop\scripts\install-vbcable.ps1` và build bộ cài `.exe` / `.msi` bằng `desktop\scripts\build-windows.ps1` (hoặc GitHub Actions).
2. Trong HarmoChrono Studio chọn đầu ra **`CABLE Input (VB-Audio Virtual Cable)`**, và trong Zoom / Discord / Teams chọn Microphone là **`CABLE Output (VB-Audio Virtual Cable)`**.
