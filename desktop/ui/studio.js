/**
 * HarmoChrono Studio Desktop — Frontend UI Controller (Tauri v2 + Native Rust Engine).
 *
 * Preserves the exact HarmoChrono Studio visual experience & workflow while routing
 * 100% of audio DSP, ONNX inference, Microphone -> Virtual Mic I/O, and file I/O
 * directly through the zero-GC Native Rust `hc-engine` backend.
 */

import {
  IS_TAURI,
  invokeCmd,
  listenEvent,
  packPcm16Base64,
  unpackPcm16Base64,
} from "./desktop_bridge.js";
import {
  explain,
  fillPage,
  initI18n,
  setLanguagePref,
  tr,
} from "./text.js";

const $ = (id) => document.getElementById(id);

const ui = {
  consoleCard: $("console-card"),
  captureBadge: $("capture-badge"),
  tabTitle: $("tab-title"),
  btnPower: $("btn-power"),
  powerLabel: document.querySelector(".power-label"),
  btnCapture: $("btn-capture"),
  btnStop: $("btn-stop"),
  waveCanvas: $("wave-canvas"),
  lblDbIn: $("lbl-db-in"),
  lblDbOut: $("lbl-db-out"),
  meterIn: $("meter-in"),
  meterOut: $("meter-out"),
  alertBox: $("alert-box"),

  selMicDevice: $("sel-mic-device"),
  selOutDevice: $("sel-out-device"),
  chkMonitor: $("chk-monitor"),
  selMonitorDevice: $("sel-monitor-device"),
  btnRefreshDevices: $("btn-refresh-devices"),
  vmicBanner: $("vmic-banner"),
  vmicBannerText: $("vmic-banner-text"),
  btnCreateVmic: $("btn-create-vmic"),
  btnVmicHelp: $("btn-vmic-help"),
  vmicGuide: $("vmic-guide"),
  linuxVmicActions: $("linux-vmic-actions"),
  btnDrawerCreateVmic: $("btn-drawer-create-vmic"),
  btnDrawerRemoveVmic: $("btn-drawer-remove-vmic"),
  linuxVmicGuide: $("linux-vmic-guide"),

  modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
  panelVoiceClean: $("panel-voice-clean"),
  panelMusicSep: $("panel-music-sep"),
  panelVoiceLock: $("panel-voice-lock"),
  panelSandbox: $("panel-sandbox"),

  selSeModel: $("sel-se-model"),
  rngWet: $("rng-wet"),
  valWet: $("val-wet"),
  btnLoadSe: $("btn-load-se"),
  seCacheBadge: $("se-cache-badge"),

  presetBtns: Array.from(document.querySelectorAll(".preset-btn")),
  rngVocals: $("rng-vocals"),
  valVocals: $("val-vocals"),
  rngMusic: $("rng-music"),
  valMusic: $("val-music"),
  btnLoadSep: $("btn-load-sep"),
  sepCacheBadge: $("sep-cache-badge"),

  tseModelBadge: $("tse-model-badge"),
  btnTseGrab: $("btn-tse-grab"),
  btnTseUpload: $("btn-tse-upload"),
  fileTseClip: $("file-tse-clip"),
  tseQaBox: $("tse-qa-box"),
  tseClipSrc: $("tse-clip-src"),
  tseQaBadge: $("tse-qa-badge"),
  tseQaMsg: $("tse-qa-msg"),
  tseQaMetrics: $("tse-qa-metrics"),
  btnTseAudition: $("btn-tse-audition"),
  btnTseLock: $("btn-tse-lock"),
  btnTseClear: $("btn-tse-clear"),
  tseModeBtns: Array.from(document.querySelectorAll(".seg-btn[data-tse-mode]")),
  tseTsadLed: $("tse-tsad-led"),
  tseTsadLabel: $("tse-tsad-label"),
  tseTsadPct: $("tse-tsad-pct"),
  tseTsadBar: $("tse-tsad-bar"),
  btnLoadTse: $("btn-load-tse"),
  tseCacheBadge: $("tse-cache-badge"),

  labModel: $("lab-model"),
  sandboxDrop: $("sandbox-drop"),
  sandboxFileName: $("sandbox-file-name"),
  sandboxFileMeta: $("sandbox-file-meta"),
  fileSandbox: $("file-sandbox"),
  btnSandboxRun: $("btn-sandbox-run"),
  sandboxStatus: $("sandbox-status"),
  sandboxPlayer: $("sandbox-player"),
  sandboxAbBtns: $("sandbox-ab-btns"),
  labMixer: $("lab-mixer"),
  labVocals: $("lab-vocals"),
  labMusic: $("lab-music"),
  btnSandboxPlay: $("btn-sandbox-play"),
  sandboxProgFill: $("sandbox-prog-fill"),
  sandboxTime: $("sandbox-time"),
  sandboxExportBtns: $("sandbox-export-btns"),

  btnCompare: $("btn-compare"),
  btnReplayProc: $("btn-replay-proc"),
  btnReplayOrig: $("btn-replay-orig"),
  btnBackLive: $("btn-back-live"),

  telBackend: $("tel-backend"),
  btnResetState: $("btn-reset-state"),
  telDelay: $("tel-delay"),
  telInfer: $("tel-infer"),
  telBuf: $("tel-buf"),
  telRtf: $("tel-rtf"),
  telUnder: $("tel-under"),
  telLim: $("tel-lim"),
  telPath: $("tel-path"),
  telTail: $("tel-tail"),
  telDrops: $("tel-drops"),

  btnDrawer: $("btn-drawer"),
  btnCloseDrawer: $("btn-close-drawer"),
  drawer: $("drawer"),
  drawerAlert: $("drawer-alert"),
  selLang: $("sel-lang"),
  selBackend: $("sel-backend"),
  selThreads: $("sel-threads"),
  deviceSummary: $("device-summary"),
  btnMicroBench: $("btn-micro-bench"),
  benchOutput: $("bench-output"),
  modelList: $("model-list"),
  btnClearVoiceDrawer: $("btn-clear-voice-drawer"),
  btnClearCache: $("btn-clear-cache"),
};

// Default fallback catalog for standalone browser preview mode
const FALLBACK_CATALOG = [
  { id: "se_base_16k_b1", mode: "voice_clean", name: "Voice Clean 16k Native (10ms · B1)", shortName: "Base 16k · 10ms", kind: "se", algorithmicDelayMs: 50.0, recommended: true, variants: { int8: { approxSizeMb: 13.2 } } },
  { id: "se_base_48k_b1", mode: "voice_clean", name: "Heavy SE 48k Native (10ms · B1)", shortName: "SE Base 48k · 10ms", kind: "se", algorithmicDelayMs: 52.67, recommended: false, variants: { int8: { approxSizeMb: 15.6 } } },
  { id: "pro_48k_b1", mode: "voice_clean", name: "Voice Clean Pro 48k Native (10ms · B1)", shortName: "Pro 48k · 10ms", kind: "se", algorithmicDelayMs: 52.67, recommended: false, variants: { int8: { approxSizeMb: 27.6 } } },
  { id: "sep_base_48k_b1", mode: "music_sep", name: "Music Sep 48k Stereo Native (10ms · B1)", shortName: "Sep Base 48k · 10ms", kind: "sep", algorithmicDelayMs: 52.67, recommended: true, variants: { int8: { approxSizeMb: 17.5 } } },
  { id: "tse_base_16k_b1", mode: "voice_lock", name: "Voice Lock 16k TSE Native (10ms · B1 + CAM++)", shortName: "TSE 16k · 10ms", kind: "tse", algorithmicDelayMs: 50.0, recommended: true, requiresSpeakerEncoder: true, variants: { int8: { approxSizeMb: 16.5 } } },
];

let catalog = [...FALLBACK_CATALOG];
let cachedMap = new Map();
let currentState = null;
let currentMode = "voice_clean";
let initialHydrated = false;
let pendingModel = null;
let sandboxBusy = false;
let fileCancelled = false;
let engineNotice = "";

// Local Files Lab state
let sandboxNativeInfo = null; // returned by pick_sandbox_file (native Rust path)
let sandboxBrowserInput = null; // drag-and-drop browser File fallback
let sandboxResult = null; // { kind, modelId, sampleRate, a?, b?, peaksA?, peaksB?, native: bool }
let sandboxAudioCtx = null;
let sandboxSrcA = null;
let sandboxSrcB = null;
let sandboxGainA = null;
let sandboxGainB = null;
let sandboxPlaying = false;
let sandboxPlayStart = 0;
let sandboxListenMode = "clean";
let sandboxProgRaf = 0;
let sandboxPosition = 0;

// --- Static Cover Engraving ---
for (let i = 0; i < 28; i++) {
  const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
  const y = 22 + i * 1.65;
  path.setAttribute(
    "d",
    `M-4 ${y} C75 ${y + 76 - i * 5} 104 ${-60 + i * 6} 178 ${56 - i} S278 ${145 - i * 7} 364 ${y - 5}`
  );
  path.setAttribute("stroke", i < 14 ? "#cfbaff" : "#88efd0");
  $("engraving").append(path);
}

function paintRange(el) {
  const progress = (Number(el.value) - Number(el.min)) / (Number(el.max) - Number(el.min));
  el.style.setProperty("--fill", progress * 100 + "%");
}
for (const el of document.querySelectorAll('input[type="range"]')) {
  el.addEventListener("input", () => paintRange(el));
  paintRange(el);
}

// --- 60fps Dual Waveform Visualizer ---
const WAVE_HISTORY = 128;
const waveInHist = new Float32Array(WAVE_HISTORY);
const waveOutHist = new Float32Array(WAVE_HISTORY);
let waveTargetIn = 0;
let waveTargetOut = 0;
let waveSmoothIn = 0;
let waveSmoothOut = 0;
let waveLastPush = 0;
let waveRafId = 0;

function rmsToNorm(rms) {
  if (!rms || rms < 1e-5) return 0;
  const db = 20 * Math.log10(rms);
  return Math.max(0, Math.min(1, (db + 55) / 55));
}

function rmsToDbLabel(rms) {
  if (!rms || rms < 1e-5) return "-∞";
  const db = 20 * Math.log10(rms);
  return `${Math.max(-60, db).toFixed(0)} dB`;
}

function drawWaveform(ts) {
  const canvas = ui.waveCanvas;
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const cssW = Math.max(200, Math.round(rect.width || 360));
  const cssH = Math.max(50, Math.round(rect.height || 68));
  if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const alpha = 0.28;
  waveSmoothIn += (waveTargetIn - waveSmoothIn) * alpha;
  waveSmoothOut += (waveTargetOut - waveSmoothOut) * alpha;
  if (!currentState?.capturing) {
    waveTargetIn *= 0.85;
    waveTargetOut *= 0.85;
  }

  if (ts - waveLastPush >= 33) {
    waveLastPush = ts;
    waveInHist.copyWithin(0, 1);
    waveOutHist.copyWithin(0, 1);
    waveInHist[WAVE_HISTORY - 1] = waveSmoothIn;
    waveOutHist[WAVE_HISTORY - 1] = waveSmoothOut;
  }

  ctx.save();
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, cssW, cssH);
  ctx.fillStyle = "#0a1114";
  ctx.fillRect(0, 0, cssW, cssH);

  const midY = cssH * 0.5;
  ctx.strokeStyle = "rgba(255, 255, 255, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(0, Math.round(midY) + 0.5);
  ctx.lineTo(cssW, Math.round(midY) + 0.5);
  ctx.stroke();

  const drawRibbon = (hist, strokeColor, fillColor) => {
    const maxAmp = midY - 4;
    const stepX = cssW / (WAVE_HISTORY - 1);
    ctx.beginPath();
    for (let i = 0; i < WAVE_HISTORY; i++) {
      const x = i * stepX;
      const y = midY - hist[i] * maxAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = WAVE_HISTORY - 1; i >= 0; i--) {
      ctx.lineTo(i * stepX, midY + hist[i] * maxAmp);
    }
    ctx.closePath();
    ctx.fillStyle = fillColor;
    ctx.fill();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.5;
    ctx.stroke();
  };

  drawRibbon(waveInHist, "rgba(201, 185, 255, 0.85)", "rgba(201, 185, 255, 0.16)");
  drawRibbon(waveOutHist, "rgba(128, 239, 208, 0.95)", "rgba(128, 239, 208, 0.22)");
  ctx.restore();

  let maxEnergy = waveSmoothIn + waveSmoothOut;
  for (let i = 0; i < WAVE_HISTORY; i += 8) maxEnergy += waveInHist[i] + waveOutHist[i];
  if (currentState?.capturing || maxEnergy > 0.005) {
    waveRafId = requestAnimationFrame(drawWaveform);
  } else {
    waveRafId = 0;
  }
}

function kickWaveformLoop() {
  if (!waveRafId) waveRafId = requestAnimationFrame(drawWaveform);
}

// --- Helpers ---
function showAlert(text) {
  for (const box of [ui.alertBox, ui.drawerAlert]) {
    box.textContent = text || "";
    box.classList.toggle("hidden", !text);
  }
}

function getEntry(id) {
  return catalog.find((m) => m.id === id) || null;
}

function toolName(mode) {
  return { voice_clean: tr("voiceClean"), music_sep: tr("musicSplitter"), voice_lock: tr("voiceLock") }[mode] || tr("audio");
}

function lightLabel(modeSign) {
  return tr(modeSign > 0.5 ? "targetActive" : "voiceActivity");
}

function clock(seconds) {
  const s = Math.max(0, Math.floor(seconds || 0));
  return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
}

function populateModelSelects() {
  const prevSe = ui.selSeModel.value;
  const prevLab = ui.labModel.value;
  ui.selSeModel.innerHTML = "";
  ui.labModel.innerHTML = "";
  for (const m of catalog) {
    const labOpt = new Option(m.shortName, m.id);
    if (m.recommended && m.kind === "se") labOpt.selected = true;
    ui.labModel.append(labOpt);
    if (m.mode === "voice_clean") {
      const opt = new Option(`${m.shortName} (${m.algorithmicDelayMs}ms)`, m.id);
      if (m.recommended) opt.selected = true;
      ui.selSeModel.append(opt);
    }
  }
  if (prevSe && [...ui.selSeModel.options].some((o) => o.value === prevSe)) ui.selSeModel.value = prevSe;
  if (prevLab && [...ui.labModel.options].some((o) => o.value === prevLab)) ui.labModel.value = prevLab;
}

function renderDevices(devices, st) {
  if (!devices) return;
  const fillSelect = (sel, list, selectedId, tagVirtual) => {
    sel.innerHTML = "";
    if (!list || list.length === 0) {
      sel.append(new Option(tr("noDevicesFound"), ""));
      return;
    }
    for (const d of list) {
      const label = tagVirtual && d.isVirtualMic ? `${tr("virtualMicTag")} ${d.name}` : d.name;
      const opt = new Option(label, d.id);
      if (d.id === selectedId) opt.selected = true;
      sel.append(opt);
    }
  };

  fillSelect(ui.selMicDevice, devices.inputs, st?.selectedMicId, false);
  fillSelect(ui.selOutDevice, devices.outputs, st?.selectedOutputId, true);
  fillSelect(ui.selMonitorDevice, devices.outputs, st?.selectedMonitorId, false);

  ui.chkMonitor.checked = !!st?.monitorEnabled;
  ui.selMonitorDevice.disabled = !st?.monitorEnabled || !!st?.capturing;
  ui.selMicDevice.disabled = !!st?.capturing;
  ui.selOutDevice.disabled = !!st?.capturing;
  ui.vmicBanner.classList.toggle("hidden", !!devices.virtualMicDetected);
  const isLinux = st?.deviceInfo?.os === "linux";
  ui.vmicBannerText.textContent = tr(isLinux ? "noVirtualMicNoticeLinux" : "noVirtualMicNotice");
  ui.btnCreateVmic.classList.toggle("hidden", !isLinux);
  ui.linuxVmicActions.classList.toggle("hidden", !isLinux);
  ui.linuxVmicGuide.classList.toggle("hidden", !isLinux);
  ui.vmicGuide.classList.toggle("hidden", isLinux);
  ui.btnDrawerRemoveVmic.disabled = !st?.linuxVirtualMicActive;
  ui.btnCapture.textContent = tr(st?.outputIsVirtualMic ? "captureTab" : "startLiveAudio");
}

async function refreshCacheList() {
  if (!IS_TAURI) {
    renderModelDrawer();
    renderCacheBadges();
    return;
  }
  try {
    const items = await invokeCmd("list_cached_models");
    cachedMap = new Map((items || []).map((it) => [it.id, it]));
  } catch (err) {
    showAlert(explain(err));
  }
  renderModelDrawer();
  renderCacheBadges();
}

function approxModelSizeMb(entry) {
  if (!entry?.variants) return 20;
  const v = entry.variants.int8 || entry.variants.fp16 || entry.variants.fp32;
  return v ? v.approxSizeMb : 20;
}

function needsVoice(entry) {
  const tse = currentState?.tse;
  return entry?.kind === "tse" && tse?.modeSign !== 0 && !tse?.enrolled;
}

function renderCacheBadges() {
  const loaded = currentState?.modelLoaded?.id;
  const busy = !!pendingModel || !!currentState?.loadingModel || sandboxBusy;
  const entries = [
    [ui.selSeModel.value || "se_base_16k_b1", ui.seCacheBadge, ui.btnLoadSe],
    ["sep_base_48k_b1", ui.sepCacheBadge, ui.btnLoadSep],
    ["tse_base_16k_b1", ui.tseCacheBadge, ui.btnLoadTse],
  ];
  for (const [id, badge, btn] of entries) {
    const entry = getEntry(id);
    if (!entry) continue;
    const active = loaded === id;
    const needsEnc = entry.requiresSpeakerEncoder && !cachedMap.has("campp_192");
    const cached = cachedMap.has(id) && !needsEnc;
    const size = (cachedMap.has(id) ? 0 : approxModelSizeMb(entry)) + (needsEnc ? 27 : 0);
    const canEnable = !needsVoice(entry) && currentState?.capturing && (!currentState.enabled || currentState.failSafe);
    badge.textContent = active ? tr("loaded") : cached ? tr("onDevice") : tr("aboutMb", Math.ceil(size));
    badge.className = "badge" + (active || cached ? " ok" : "");
    const name = toolName(entry.mode);
    btn.textContent =
      pendingModel === id
        ? tr("preparing")
        : active
          ? tr(canEnable ? "turnOnTool" : "toolReady", name)
          : tr(cached ? "loadTool" : "downloadTool", name);
    btn.disabled = busy || (active && !canEnable);
  }

  ui.tseModelBadge.textContent = currentState?.tse?.enrolled ? tr("voiceLocked") : "16 kHz";
  ui.selSeModel.disabled = busy;
  ui.labModel.disabled = busy;
  const hasFile = !!sandboxNativeInfo || !!sandboxBrowserInput;
  ui.btnSandboxRun.disabled = sandboxBusy ? fileCancelled : !hasFile || busy;
  ui.btnSandboxRun.textContent = tr(
    sandboxBusy
      ? fileCancelled
        ? "cancelling"
        : "cancel"
      : ui.labModel.value === loaded || cachedMap.has(ui.labModel.value)
        ? "processFile"
        : "downloadAndProcess"
  );
  ui.btnTseGrab.disabled = !currentState?.capturing || sandboxBusy;
  ui.btnTseGrab.title = tr(currentState?.capturing ? "grabReady" : "grabFirst");
  ui.btnTseUpload.disabled = sandboxBusy;
  ui.tseModeBtns.forEach((b) => {
    b.disabled = sandboxBusy;
  });
  ui.btnPower.disabled = busy || !currentState?.capturing || !loaded || needsVoice(getEntry(loaded));
  for (const btn of ui.modelList.querySelectorAll("button")) btn.disabled = busy;
}

function renderModelDrawer() {
  ui.modelList.innerHTML = "";
  for (const m of catalog) {
    const cached = cachedMap.get(m.id);
    const loaded = currentState?.modelLoaded?.id === m.id;
    const item = document.createElement("div");
    item.className = "model-item";
    const sizeText = cached
      ? `${(cached.sizeBytes / 1048576).toFixed(1)} MB · ${cached.precision.toUpperCase()} · sha256:${cached.sha256.slice(0, 8)}`
      : `HF v1.2 · ≈ ${approxModelSizeMb(m)} MB`;
    const badgeCls = loaded || cached ? "ok" : "warn";
    const badgeLbl = tr(loaded ? "loaded" : cached ? "cached" : "available");

    item.innerHTML = `
      <div class="model-item-top">
        <span class="model-item-name">${m.name}</span>
        <span class="badge ${badgeCls}">${badgeLbl}</span>
      </div>
      <div class="model-item-meta mono">${tr("delayMs", m.algorithmicDelayMs)} · ${sizeText}</div>
      <div class="model-item-btns">
        ${!cached ? `<button class="btn-chip" data-act="download" data-id="${m.id}">${tr("download")}</button>` : ""}
        ${cached ? `<button class="btn-chip" data-act="activate" data-id="${m.id}">${tr("load")}</button>` : ""}
        <button class="btn-chip" data-act="import" data-id="${m.id}">${tr("importOnnx")}</button>
        ${cached ? `<button class="btn-chip" data-act="delete" data-id="${m.id}">${tr("remove")}</button>` : ""}
      </div>
    `;
    ui.modelList.appendChild(item);
  }
}

function renderDeviceInfo(info) {
  if (!info) return;
  const isLinux = info.os === "linux";
  const dmlOpt = ui.selBackend.querySelector('option[value="directml"]');
  if (dmlOpt) {
    dmlOpt.hidden = isLinux;
    dmlOpt.disabled = isLinux;
  }
  const gpu = info.directmlCompiled
    ? "DirectML DX12"
    : info.cudaCompiled
      ? "NVIDIA CUDA"
      : "CPU SIMD";
  ui.deviceSummary.textContent =
    `${tr("desktopEngineTitle")} (${info.os.toUpperCase()})\n` +
    `Accelerator: ${gpu} · CPU: ${info.cpuThreads}T\n` +
    `Recommended: Base 16 kHz · 10ms (${info.recommendedPrecision.toUpperCase()})`;
}

function renderTseState(tse) {
  if (!tse) return;
  const modeSign = typeof tse.modeSign === "number" ? tse.modeSign : 1.0;
  for (const btn of ui.tseModeBtns) {
    const active = Number(btn.dataset.tseMode) === modeSign;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-checked", String(active));
  }
  ui.tseTsadLabel.textContent = lightLabel(modeSign);
  const pct = Math.round(Math.max(0, Math.min(1, tse.tsadProb || 0)) * 100);
  ui.tseTsadPct.textContent = `${pct}%`;
  ui.tseTsadBar.style.width = `${pct}%`;
  ui.tseTsadLed.classList.toggle("active", !!tse.tsadActive || pct >= 50);

  if (tse.qa) {
    const qa = tse.qa;
    ui.tseQaBox.classList.remove("hidden", "pass", "warn", "fail");
    ui.tseQaBox.classList.add(qa.status);
    ui.tseClipSrc.textContent = `${tse.clipSource || tr("clipFromTab")} (${tse.clipSeconds || qa.metrics.totalSec}s)`;
    ui.tseQaBadge.textContent = tr("badge_" + qa.badge);
    ui.tseQaBadge.className = "badge " + (qa.status === "pass" ? "ok" : qa.status === "warn" ? "warn" : "bad");
    ui.tseQaMsg.textContent = tr(...qa.message);
    const m = qa.metrics;
    ui.tseQaMetrics.textContent = tr("sampleFigures", m.activeSec, m.totalSec, m.rmsDb, m.snrDb, m.stabilityScore);
  } else {
    ui.tseQaBox.classList.add("hidden");
  }

  const clipReady = !!tse.clipReady;
  const canLock = clipReady && tse.qa && tse.qa.status !== "fail" && modeSign !== 0;
  ui.btnTseAudition.disabled = !clipReady;
  ui.btnTseLock.disabled = !canLock || tse.enrolled || !!pendingModel || sandboxBusy;
  ui.btnTseLock.textContent = tr(tse.enrolled ? "locked" : "lockVoice");
  ui.btnTseClear.disabled = !clipReady && !tse.enrolled;
}

function renderState(st) {
  if (!st) return;
  const previous = currentState;
  currentState = st;

  document.body.classList.toggle("live", st.capturing);
  ui.consoleCard.classList.toggle("capturing", st.capturing);
  if (previous?.capturing && !st.capturing) {
    releaseCompare();
    waveInHist.fill(0);
    waveOutHist.fill(0);
    waveSmoothIn = waveSmoothOut = 0;
  }

  ui.tabTitle.textContent = st.capturing ? st.tabTitle || tr("tabAudio") : tr("tabAudio");
  ui.tabTitle.title = ui.tabTitle.textContent;

  if (!initialHydrated) {
    initialHydrated = true;
    if (st.mode && ["voice_clean", "music_sep", "voice_lock"].includes(st.mode)) setModeTab(st.mode);
    if (st.modelId && getEntry(st.modelId)?.mode === "voice_clean") ui.selSeModel.value = st.modelId;
    if (st.preferredBackend) ui.selBackend.value = st.preferredBackend;
    if (st.cpuThreads) ui.selThreads.value = String(st.cpuThreads);
  }

  if (!previous || previous.devices !== st.devices || previous.capturing !== st.capturing || previous.monitorEnabled !== st.monitorEnabled) {
    renderDevices(st.devices, st);
  }

  if (document.activeElement !== ui.rngWet && typeof st.wet === "number") {
    const wp = Math.round(st.wet * 100);
    ui.rngWet.value = String(wp);
    ui.valWet.textContent = `${wp}%`;
  }
  if (document.activeElement !== ui.rngVocals && typeof st.vocalGain === "number") {
    const vp = Math.round(st.vocalGain * 100);
    ui.rngVocals.value = String(vp);
    ui.valVocals.textContent = `${vp}%`;
  }
  if (document.activeElement !== ui.rngMusic && typeof st.musicGain === "number") {
    const mp = Math.round(st.musicGain * 100);
    ui.rngMusic.value = String(mp);
    ui.valMusic.textContent = `${mp}%`;
  }
  [ui.rngWet, ui.rngVocals, ui.rngMusic].forEach(paintRange);
  if (st.sepPreset) {
    ui.presetBtns.forEach((b) => b.classList.toggle("active", b.dataset.preset === st.sepPreset));
  }

  const isOn = st.capturing && st.enabled && !!st.modelLoaded && !st.failSafe;
  ui.consoleCard.classList.toggle("on", isOn);
  ui.btnPower.setAttribute("aria-checked", String(isOn));
  ui.powerLabel.textContent = tr(st.loadingModel ? "loadShort" : isOn ? "on" : "off");
  ui.btnCapture.classList.toggle("hidden", st.capturing);
  ui.btnStop.classList.toggle("hidden", !st.capturing);

  const activeTool = toolName(getEntry(st.modelLoaded?.id)?.mode);
  ui.captureBadge.textContent = st.replaying
    ? tr("replayOf", tr({ proc: "processed", orig: "original", enroll: "speakerSample" }[st.replaying] || "processed"))
    : !st.capturing
      ? tr("readyToCapture")
      : isOn
        ? tr("liveTool", activeTool)
        : tr("liveOriginal");
  $("quick-tip").textContent = tr(
    !st.capturing
      ? "tipCapture"
      : st.failSafe
        ? "tipFailSafe"
        : !st.modelLoaded
          ? "tipLoadModel"
          : isOn
            ? "tipSwitchOff"
            : "tipSwitchOn",
    activeTool
  );

  ui.btnReplayOrig.setAttribute("aria-pressed", String(st.replaying === "orig"));
  ui.btnReplayProc.setAttribute("aria-pressed", String(st.replaying === "proc"));
  if (!isOn || st.replaying) releaseCompare();
  ui.btnCompare.disabled = !isOn || !!st.replaying;
  ui.btnReplayProc.disabled = !st.capturing;
  ui.btnReplayOrig.disabled = !st.capturing;
  ui.btnBackLive.classList.toggle("hidden", !st.replaying);

  // Meters & 60fps Dual Waveform
  const t = st.telemetry || {};
  const inNorm = rmsToNorm(Math.max(t.rmsIn || 0, (t.peakIn || 0) * 0.65));
  const outNorm = rmsToNorm(Math.max(t.rmsOut || 0, (t.peakOut || 0) * 0.65));
  waveTargetIn = inNorm;
  waveTargetOut = outNorm;
  ui.lblDbIn.textContent = rmsToDbLabel(t.rmsIn);
  ui.lblDbOut.textContent = rmsToDbLabel(t.rmsOut);
  ui.meterIn.style.width = `${(inNorm * 100).toFixed(1)}%`;
  ui.meterOut.style.width = `${(outNorm * 100).toFixed(1)}%`;
  kickWaveformLoop();

  // Honest Telemetry
  const threadsTag = t.provider === "cpu" && st.modelLoaded?.cpuThreads ? ` · ${st.modelLoaded.cpuThreads}T` : "";
  ui.telBackend.textContent =
    t.provider && t.provider !== "-"
      ? `${t.provider.toUpperCase()} ${String(t.precision || "").toUpperCase()}${threadsTag}`
      : "-";
  ui.telDelay.textContent = t.algorithmicDelayMs ? `${t.algorithmicDelayMs.toFixed(1)} ms` : "-";
  ui.telInfer.textContent = t.hopP50Ms ? `${t.hopP50Ms.toFixed(2)} ms` : "-";
  ui.telBuf.textContent = st.capturing ? `${(t.bufferMs || 0).toFixed(1)} ms` : "-";
  ui.telUnder.textContent = String(t.underruns || 0);
  ui.telPath.textContent = isOn && t.pathMs ? `~${t.pathMs} ms` : "–";
  ui.telTail.textContent = t.sessionP99 ? `${t.sessionP99.toFixed(2)} ms` : "–";
  ui.telDrops.textContent = String(t.droppedBlocks || 0);
  ui.telLim.textContent = `${(t.limDb || 0).toFixed(1)} dB`;
  ui.telRtf.textContent = t.rtf ? `${t.rtf.toFixed(2)}x` : "-";
  ui.telRtf.className = "tel-v mono " + (!t.rtf ? "" : t.rtf <= 0.65 ? "good" : t.rtf <= 0.85 ? "warn" : "bad");

  const warning = explain(st.lastError) || (t.overloadWarning ? tr("highLoad") : "");
  if (warning !== engineNotice && !pendingModel) {
    if (warning || ui.alertBox.textContent === engineNotice) showAlert(warning);
    engineNotice = warning;
  }
  if (!previous) renderDeviceInfo(st.deviceInfo);
  if (previous?.modelLoaded?.id !== st.modelLoaded?.id) {
    renderModelDrawer();
    if (st.modelLoaded?.id && !sandboxNativeInfo && !sandboxBrowserInput) {
      ui.labModel.value = st.modelLoaded.id;
    }
  }
  renderTseState(st.tse);
  renderCacheBadges();
}

function setModeTab(mode) {
  if (mode !== currentMode) {
    releaseCompare();
    if (currentMode === "sandbox") stopSandboxPlayback(false);
    if (!pendingModel && !engineNotice) showAlert("");
    if (currentState?.replaying && IS_TAURI) invokeCmd("back_to_live").catch(() => {});
  }
  document.body.classList.toggle("files", mode === "sandbox");
  currentMode = mode;
  for (const btn of ui.modeTabs) {
    const active = btn.dataset.mode === mode;
    btn.tabIndex = active ? 0 : -1;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  }
  ui.panelVoiceClean.classList.toggle("hidden", mode !== "voice_clean");
  ui.panelMusicSep.classList.toggle("hidden", mode !== "music_sep");
  ui.panelVoiceLock.classList.toggle("hidden", mode !== "voice_lock");
  ui.panelSandbox.classList.toggle("hidden", mode !== "sandbox");
}

async function activateModel(modelId, forFile = false) {
  const entry = getEntry(modelId);
  if (!entry || pendingModel || (sandboxBusy && !forFile)) return false;
  pendingModel = modelId;
  renderCacheBadges();
  try {
    const needsEnc = entry.requiresSpeakerEncoder && !cachedMap.has("campp_192");
    if (currentState?.modelLoaded?.id !== modelId || needsEnc) {
      if (!cachedMap.has(modelId) || needsEnc) {
        showAlert(tr("downloading", entry.shortName));
        await invokeCmd("download_model", { modelId });
        await refreshCacheList();
      }
      showAlert(tr("loadingModel", entry.shortName));
      const loadedState = await invokeCmd("load_model", { modelId });
      renderState(loadedState);
    }
    const enabled =
      !forFile &&
      !!currentState?.capturing &&
      (entry.kind !== "tse" || currentState.tse?.enrolled || currentState.tse?.modeSign === 0);
    const updated = await invokeCmd("set_params", {
      patch: { mode: entry.mode, enabled, resetFailSafe: true },
    });
    if (entry.kind === "se") ui.selSeModel.value = modelId;
    renderState(updated);
    showAlert("");
    return true;
  } catch (err) {
    showAlert(tr("couldNotPrepare", entry.shortName, explain(err)));
    return false;
  } finally {
    pendingModel = null;
    renderCacheBadges();
    if (currentState?.tse) renderTseState(currentState.tse);
  }
}

// --- Files Lab Playback & Waveform ---
function drawFileWave() {
  const canvas = $("lab-wave");
  const ctx = canvas.getContext("2d");
  const { width, height } = canvas;
  ctx.clearRect(0, 0, width, height);
  if (!sandboxResult) return;

  const raw = sandboxListenMode === "original";
  let levels;
  if (sandboxResult.peaksA && sandboxResult.peaksB) {
    const pA = sandboxResult.peaksA;
    const pB = sandboxResult.peaksB;
    levels = new Float32Array(pA.length);
    if (sandboxResult.kind === "sep") {
      const a = sandboxListenMode === "mix" ? Number(ui.labVocals.value) / 100 : Number(sandboxListenMode !== "karaoke");
      const b = sandboxListenMode === "mix" ? Number(ui.labMusic.value) / 100 : Number(sandboxListenMode !== "acapella");
      for (let i = 0; i < levels.length; i++) levels[i] = a * pA[i] + b * pB[i];
    } else {
      for (let i = 0; i < levels.length; i++) levels[i] = raw ? pB[i] : pA[i];
    }
  } else if (sandboxResult.a && sandboxResult.b) {
    const aL = sandboxResult.a.getChannelData(0);
    const bL = sandboxResult.b.getChannelData(0);
    levels = new Float32Array(width / 6);
    const stride = Math.max(1, Math.floor(aL.length / levels.length / 2000));
    for (let i = 0; i < levels.length; i++) {
      const end = Math.floor(((i + 1) * aL.length) / levels.length);
      for (let j = Math.floor((i * aL.length) / levels.length); j < end; j += stride) {
        levels[i] = Math.max(levels[i], Math.abs(raw ? bL[j] : aL[j]));
      }
    }
  } else {
    return;
  }

  let peak = 0.01;
  for (const v of levels) peak = Math.max(peak, v);
  ctx.fillStyle = raw ? "#cfbaff" : "#88efd0";
  const barW = Math.max(2, width / levels.length - 2);
  levels.forEach((val, i) => {
    const h = Math.max(2, Math.pow(val / peak, 0.75) * (height - 24));
    ctx.fillRect((i * width) / levels.length + 1, (height - h) / 2, barW, h);
  });
}

function updatePosition(seconds) {
  sandboxPosition = seconds;
  ui.sandboxProgFill.value = String(seconds);
  paintRange(ui.sandboxProgFill);
  ui.sandboxTime.textContent = clock(seconds);
}

function stopSandboxPlayback(reset = true) {
  if (reset) updatePosition(0);
  if (sandboxProgRaf) {
    cancelAnimationFrame(sandboxProgRaf);
    sandboxProgRaf = 0;
  }
  for (const s of [sandboxSrcA, sandboxSrcB]) {
    if (s) {
      try {
        s.onended = null;
        s.stop();
        s.disconnect();
      } catch {}
    }
  }
  sandboxSrcA = sandboxSrcB = sandboxGainA = sandboxGainB = null;
  sandboxPlaying = false;
  ui.btnSandboxPlay.textContent = tr("play");
}

function updateSandboxGains(initial = false) {
  if (!sandboxGainA || !sandboxGainB || !sandboxResult) return;
  const now = sandboxAudioCtx ? sandboxAudioCtx.currentTime : 0;
  let gA = 1.0;
  let gB = 0.0;
  if (sandboxResult.kind === "sep") {
    if (sandboxListenMode === "karaoke") {
      gA = 0.0;
      gB = 1.0;
    } else if (sandboxListenMode === "acapella") {
      gA = 1.0;
      gB = 0.0;
    } else if (sandboxListenMode === "mix") {
      gA = Number(ui.labVocals.value) / 100;
      gB = Number(ui.labMusic.value) / 100;
    } else {
      gA = 1.0;
      gB = 1.0;
    }
  } else if (sandboxListenMode === "original") {
    gA = 0.0;
    gB = 1.0;
  }
  if (initial) {
    sandboxGainA.gain.value = gA;
    sandboxGainB.gain.value = gB;
  } else {
    sandboxGainA.gain.setTargetAtTime(gA, now, 0.008);
    sandboxGainB.gain.setTargetAtTime(gB, now, 0.008);
  }
}

async function startSandboxPlayback() {
  if (!sandboxResult?.a || !sandboxResult?.b) return;
  stopSandboxPlayback(false);
  if (!sandboxAudioCtx || sandboxAudioCtx.state === "closed") {
    sandboxAudioCtx = new AudioContext({ sampleRate: sandboxResult.sampleRate });
  }
  if (sandboxAudioCtx.state === "suspended") await sandboxAudioCtx.resume();

  sandboxSrcA = sandboxAudioCtx.createBufferSource();
  sandboxSrcB = sandboxAudioCtx.createBufferSource();
  sandboxSrcA.buffer = sandboxResult.a;
  sandboxSrcB.buffer = sandboxResult.b;

  sandboxGainA = sandboxAudioCtx.createGain();
  sandboxGainB = sandboxAudioCtx.createGain();
  sandboxSrcA.connect(sandboxGainA).connect(sandboxAudioCtx.destination);
  sandboxSrcB.connect(sandboxGainB).connect(sandboxAudioCtx.destination);
  updateSandboxGains(true);

  const dur = sandboxResult.a.duration;
  const offset = sandboxPosition < dur ? sandboxPosition : 0;
  const when = sandboxAudioCtx.currentTime;
  sandboxPlayStart = when - offset;
  sandboxPlaying = true;
  ui.btnSandboxPlay.textContent = tr("pause");
  sandboxSrcA.onended = () => {
    if (sandboxPlaying) stopSandboxPlayback();
  };
  sandboxSrcA.start(when, offset);
  sandboxSrcB.start(when, offset);

  const tick = () => {
    if (!sandboxPlaying || !sandboxAudioCtx) return;
    const elapsed = Math.min(dur, Math.max(0, sandboxAudioCtx.currentTime - sandboxPlayStart));
    updatePosition(elapsed);
    sandboxProgRaf = requestAnimationFrame(tick);
  };
  sandboxProgRaf = requestAnimationFrame(tick);
}

function renderSandboxControls() {
  if (!sandboxResult) {
    ui.sandboxPlayer.classList.add("hidden");
    return;
  }
  ui.sandboxPlayer.classList.remove("hidden");
  const isSep = sandboxResult.kind === "sep";
  drawFileWave();
  ui.labMixer.hidden = !isSep;
  const dur = sandboxResult.a ? sandboxResult.a.duration : sandboxResult.durationSec || 0;
  ui.sandboxProgFill.max = String(Math.max(0.01, dur));
  ui.btnSandboxPlay.disabled = !sandboxResult.a;

  if (sandboxResult.kind === "preview") {
    ui.sandboxAbBtns.replaceChildren();
    ui.sandboxExportBtns.replaceChildren();
    return;
  }

  const modes = isSep
    ? [
        { id: "karaoke", label: tr("karaoke") },
        { id: "acapella", label: tr("vocals") },
        { id: "mix", label: tr("mix") },
        { id: "original", label: tr("original") },
      ]
    : [
        { id: "clean", label: tr("processed") },
        { id: "original", label: tr("original") },
      ];
  if (!modes.some((m) => m.id === sandboxListenMode)) sandboxListenMode = modes[0].id;

  ui.sandboxAbBtns.innerHTML = modes
    .map(
      (m) =>
        `<button class="btn-chip ${m.id === sandboxListenMode ? "active-chip" : ""}" aria-pressed="${m.id === sandboxListenMode}" data-sb-mode="${m.id}">${m.label}</button>`
    )
    .join("");

  ui.sandboxExportBtns.innerHTML = isSep
    ? `<button class="btn-chip accent" data-sb-exp="mix">${tr("saveMix")}</button>
       <button class="btn-chip" data-sb-exp="vocals">${tr("saveVocals")}</button>
       <button class="btn-chip" data-sb-exp="accomp">${tr("saveMusic")}</button>`
    : `<button class="btn-chip accent" data-sb-exp="clean">${tr("saveWav")}</button>`;
}

function setFileMix(mode) {
  sandboxListenMode = mode;
  drawFileWave();
  for (const btn of ui.sandboxAbBtns.children) {
    const sel = btn.dataset.sbMode === mode;
    btn.classList.toggle("active-chip", sel);
    btn.setAttribute("aria-pressed", String(sel));
  }
  updateSandboxGains();
}

function buildAudioBuffer(left, right, sampleRate) {
  const ch = right ? 2 : 1;
  const buf = new AudioBuffer({ length: left.length, numberOfChannels: ch, sampleRate });
  buf.copyToChannel(left, 0);
  if (right) buf.copyToChannel(right, 1);
  return buf;
}

// --- Hold to Compare ---
function setCompare(holding) {
  ui.btnCompare.classList.toggle("holding", holding);
  ui.btnCompare.textContent = tr(holding ? "playingOriginal" : "holdOriginal");
  if (IS_TAURI) invokeCmd("set_params", { patch: { compareOriginal: holding } }).catch(() => {});
}

function releaseCompare() {
  if (ui.btnCompare.classList.contains("holding")) setCompare(false);
}

// --- Event Wiring ---
ui.modeTabs.forEach((btn, idx) => {
  btn.addEventListener("click", () => setModeTab(btn.dataset.mode));
  btn.addEventListener("keydown", (e) => {
    const n = ui.modeTabs.length;
    const dest = { ArrowRight: (idx + 1) % n, ArrowLeft: (idx + n - 1) % n, Home: 0, End: n - 1 }[e.key];
    if (dest === undefined) return;
    e.preventDefault();
    ui.modeTabs[dest].focus();
    ui.modeTabs[dest].click();
  });
});

async function pushRoutingUpdate() {
  if (!IS_TAURI) return;
  try {
    const st = await invokeCmd("set_audio_routing", {
      routing: {
        micId: ui.selMicDevice.value,
        outputId: ui.selOutDevice.value,
        monitorId: ui.selMonitorDevice.value,
        monitorEnabled: ui.chkMonitor.checked,
      },
    });
    renderState(st);
  } catch (err) {
    showAlert(explain(err));
  }
}

ui.selMicDevice.addEventListener("change", pushRoutingUpdate);
ui.selOutDevice.addEventListener("change", pushRoutingUpdate);
ui.selMonitorDevice.addEventListener("change", pushRoutingUpdate);
ui.chkMonitor.addEventListener("change", pushRoutingUpdate);

ui.btnRefreshDevices.addEventListener("click", async () => {
  ui.btnRefreshDevices.classList.add("spin");
  setTimeout(() => ui.btnRefreshDevices.classList.remove("spin"), 450);
  if (!IS_TAURI) return;
  try {
    await invokeCmd("list_audio_devices_cmd");
  } catch (err) {
    showAlert(explain(err));
  }
});

ui.btnVmicHelp.addEventListener("click", () => {
  ui.drawer.showModal();
  const guide = currentState?.deviceInfo?.os === "linux" ? ui.linuxVmicGuide : ui.vmicGuide;
  guide.open = true;
  guide.scrollIntoView({ block: "center" });
});

async function createLinuxVirtualMicAction() {
  if (!IS_TAURI) return;
  ui.btnCreateVmic.disabled = true;
  ui.btnDrawerCreateVmic.disabled = true;
  ui.btnCreateVmic.textContent = tr("creatingVirtualMic");
  try {
    const st = await invokeCmd("create_virtual_mic");
    renderState(st);
    showAlert(tr("virtualMicCreated"));
  } catch (err) {
    showAlert(explain(err));
  } finally {
    ui.btnCreateVmic.disabled = false;
    ui.btnDrawerCreateVmic.disabled = false;
    ui.btnCreateVmic.textContent = tr("createVirtualMic");
  }
}

async function removeLinuxVirtualMicAction() {
  if (!IS_TAURI) return;
  ui.btnDrawerRemoveVmic.disabled = true;
  try {
    const st = await invokeCmd("remove_virtual_mic");
    renderState(st);
    showAlert(tr("virtualMicRemoved"));
  } catch (err) {
    showAlert(explain(err));
  }
}

ui.btnCreateVmic.addEventListener("click", createLinuxVirtualMicAction);
ui.btnDrawerCreateVmic.addEventListener("click", createLinuxVirtualMicAction);
ui.btnDrawerRemoveVmic.addEventListener("click", removeLinuxVirtualMicAction);

ui.btnCapture.addEventListener("click", async () => {
  showAlert("");
  releaseCompare();
  ui.btnCapture.disabled = true;
  try {
    const st = await invokeCmd("start_capture");
    renderState(st);
  } catch (err) {
    showAlert(explain(err) || tr("couldNotCapture"));
  } finally {
    ui.btnCapture.disabled = false;
  }
});

ui.btnStop.addEventListener("click", async () => {
  releaseCompare();
  try {
    const st = await invokeCmd("stop_capture");
    showAlert("");
    renderState(st);
  } catch (err) {
    showAlert(explain(err) || tr("couldNotStop"));
  }
});

ui.btnPower.addEventListener("click", async () => {
  if (!currentState || !IS_TAURI) return;
  const next = currentState.failSafe || !currentState.enabled;
  const st = await invokeCmd("set_params", { patch: { enabled: next, resetFailSafe: true } });
  renderState(st);
});

ui.selSeModel.addEventListener("change", () => renderCacheBadges());

ui.rngWet.addEventListener("input", () => {
  const v = Number(ui.rngWet.value);
  ui.valWet.textContent = `${v}%`;
  if (IS_TAURI) invokeCmd("set_params", { patch: { wet: v / 100 } }).catch(() => {});
});

ui.btnLoadSe.addEventListener("click", () => activateModel(ui.selSeModel.value));
ui.btnLoadSep.addEventListener("click", () => activateModel("sep_base_48k_b1"));
ui.btnLoadTse.addEventListener("click", () => activateModel("tse_base_16k_b1"));

const SEP_PRESETS = {
  karaoke: { vocals: 0, music: 100 },
  acapella: { vocals: 100, music: 0 },
  dialogue: { vocals: 135, music: 40 },
  balanced: { vocals: 100, music: 100 },
};

function applySepSliders(vPct, mPct, presetName = "custom") {
  ui.rngVocals.value = String(vPct);
  ui.rngMusic.value = String(mPct);
  ui.valVocals.textContent = `${vPct}%`;
  ui.valMusic.textContent = `${mPct}%`;
  [ui.rngVocals, ui.rngMusic].forEach(paintRange);
  if (IS_TAURI) {
    invokeCmd("set_params", {
      patch: { sepPreset: presetName, vocalGain: vPct / 100, musicGain: mPct / 100 },
    }).catch(() => {});
  }
}

ui.presetBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    ui.presetBtns.forEach((b) => b.classList.toggle("active", b === btn));
    const p = SEP_PRESETS[btn.dataset.preset];
    if (p) applySepSliders(p.vocals, p.music, btn.dataset.preset);
  });
});
ui.rngVocals.addEventListener("input", () => {
  ui.presetBtns.forEach((b) => b.classList.remove("active"));
  applySepSliders(Number(ui.rngVocals.value), Number(ui.rngMusic.value), "custom");
});
ui.rngMusic.addEventListener("input", () => {
  ui.presetBtns.forEach((b) => b.classList.remove("active"));
  applySepSliders(Number(ui.rngVocals.value), Number(ui.rngMusic.value), "custom");
});

// --- Voice Lock Events ---
ui.btnTseGrab.addEventListener("click", async () => {
  showAlert("");
  try {
    const st = await invokeCmd("tse_grab_sample");
    renderState(st);
  } catch (err) {
    showAlert(explain(err) || tr("couldNotSample"));
  }
});

ui.btnTseUpload.addEventListener("click", async () => {
  if (IS_TAURI) {
    try {
      const st = await invokeCmd("tse_pick_clip_file");
      if (st) renderState(st);
    } catch (err) {
      showAlert(tr("couldNotOpenSample", explain(err)));
    }
  } else {
    ui.fileTseClip.click();
  }
});

ui.btnTseAudition.addEventListener("click", async () => {
  try {
    const st = await invokeCmd("tse_audition_clip");
    renderState(st);
  } catch (err) {
    showAlert(explain(err) || tr("couldNotListen"));
  }
});

ui.btnTseLock.addEventListener("click", async () => {
  showAlert("");
  if (!currentState?.tse?.modelLoaded && !(await activateModel("tse_base_16k_b1"))) return;
  ui.btnTseLock.disabled = true;
  ui.btnTseLock.textContent = tr("locking");
  try {
    const st = await invokeCmd("tse_lock_voice", { modeSign: currentState?.tse?.modeSign ?? 1.0 });
    renderState(st);
    if (st.capturing && !st.enabled) {
      const en = await invokeCmd("set_params", { patch: { enabled: true, resetFailSafe: true } });
      renderState(en);
    }
  } catch (err) {
    showAlert(explain(err) || tr("couldNotLock"));
    renderTseState(currentState?.tse);
  }
});

async function clearVoiceprintAction() {
  if (!IS_TAURI) return;
  const st = await invokeCmd("tse_clear_voiceprint");
  renderState(st);
}
ui.btnTseClear.addEventListener("click", clearVoiceprintAction);
ui.btnClearVoiceDrawer.addEventListener("click", async () => {
  await clearVoiceprintAction();
  showAlert(tr("voiceCleared"));
});

ui.tseModeBtns.forEach((btn) => {
  btn.addEventListener("click", async () => {
    const modeSign = Number(btn.dataset.tseMode);
    ui.tseTsadLabel.textContent = lightLabel(modeSign);
    if (IS_TAURI) {
      const st = await invokeCmd("tse_set_mode", { modeSign });
      renderState(st);
    }
  });
});

// --- Local Files Lab (Native Rust Path + Drag-Drop Fallback) ---
async function openNativeSandboxFile() {
  if (sandboxBusy) return;
  try {
    const info = await invokeCmd("pick_sandbox_file");
    if (!info) return;
    stopSandboxPlayback();
    sandboxBrowserInput = null;
    sandboxNativeInfo = info;
    ui.sandboxFileName.textContent = info.name;
    ui.sandboxFileMeta.textContent = `${clock(info.durationSec)} · ${info.sampleRate / 1000} kHz · ${info.channels}ch`;
    ui.sandboxStatus.classList.remove("hidden");
    ui.sandboxStatus.textContent = "";
    sandboxResult = {
      kind: "preview",
      sampleRate: info.sampleRate,
      durationSec: info.durationSec,
      peaksA: info.previewPeaks,
      peaksB: info.previewPeaks,
      native: true,
    };
    renderSandboxControls();
    renderCacheBadges();
  } catch (err) {
    ui.sandboxStatus.classList.remove("hidden");
    ui.sandboxStatus.textContent = tr("errorLine", explain(err));
  }
}

async function handleDroppedBrowserFile(file) {
  if (!file || sandboxBusy) return;
  stopSandboxPlayback();
  sandboxNativeInfo = null;
  ui.sandboxStatus.classList.remove("hidden");
  ui.sandboxStatus.textContent = tr("openingFile");
  try {
    const arr = await file.arrayBuffer();
    const ctx = new AudioContext();
    const decoded = await ctx.decodeAudioData(arr);
    await ctx.close().catch(() => {});
    sandboxBrowserInput = {
      name: file.name,
      sampleRate: decoded.sampleRate,
      channels: decoded.numberOfChannels,
      durationSec: decoded.duration,
      buffer: decoded,
    };
    ui.sandboxFileName.textContent = file.name;
    ui.sandboxFileMeta.textContent = `${clock(decoded.duration)} · ${decoded.sampleRate / 1000} kHz · ${decoded.numberOfChannels}ch`;
    ui.sandboxStatus.textContent = "";
    sandboxResult = { kind: "preview", sampleRate: decoded.sampleRate, a: decoded, b: decoded, native: false };
    renderSandboxControls();
    renderCacheBadges();
  } catch {
    ui.sandboxStatus.textContent = tr("fileUnreadable");
  }
}

ui.sandboxDrop.addEventListener("click", () => {
  if (IS_TAURI) openNativeSandboxFile();
  else ui.fileSandbox.click();
});
ui.sandboxDrop.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    ui.sandboxDrop.click();
  }
});
ui.sandboxDrop.addEventListener("dragover", (e) => {
  e.preventDefault();
  ui.sandboxDrop.classList.add("dragover");
});
ui.sandboxDrop.addEventListener("dragleave", () => ui.sandboxDrop.classList.remove("dragover"));
ui.sandboxDrop.addEventListener("drop", (e) => {
  e.preventDefault();
  ui.sandboxDrop.classList.remove("dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) handleDroppedBrowserFile(file);
});
ui.fileSandbox.addEventListener("change", () => {
  const file = ui.fileSandbox.files?.[0];
  ui.fileSandbox.value = "";
  if (file) handleDroppedBrowserFile(file);
});

ui.btnSandboxRun.addEventListener("click", async () => {
  if (sandboxBusy) {
    fileCancelled = true;
    renderCacheBadges();
    if (IS_TAURI) invokeCmd("cancel_native_file").catch(() => {});
    return;
  }
  const id = ui.labModel.value;
  if (currentState?.capturing && currentState.modelLoaded?.id !== id) {
    showAlert(tr("stopBeforeSwitch"));
    return;
  }
  if (getEntry(id)?.kind === "tse" && currentState?.tse?.modeSign !== 0 && !currentState?.tse?.enrolled) {
    showAlert(tr("sampleFirst"));
    return;
  }

  sandboxBusy = true;
  fileCancelled = false;
  showAlert("");
  stopSandboxPlayback();
  renderCacheBadges();
  ui.sandboxStatus.classList.remove("hidden");
  ui.sandboxStatus.textContent = tr("preparingModel");

  try {
    if (currentState?.modelLoaded?.id !== id && !(await activateModel(id, true))) {
      ui.sandboxStatus.textContent = tr("modelUnavailable");
      return;
    }

    if (sandboxNativeInfo) {
      const resp = await invokeCmd("process_native_file");
      const s = resp.summary;
      const aBuf = resp.aLB64
        ? buildAudioBuffer(
            unpackPcm16Base64(resp.aLB64),
            resp.aRB64 ? unpackPcm16Base64(resp.aRB64) : null,
            s.sampleRate
          )
        : null;
      const bBuf = resp.bLB64
        ? buildAudioBuffer(
            unpackPcm16Base64(resp.bLB64),
            resp.bRB64 ? unpackPcm16Base64(resp.bRB64) : null,
            s.sampleRate
          )
        : null;
      sandboxResult = {
        kind: s.kind,
        modelId: s.modelId,
        sampleRate: s.sampleRate,
        durationSec: s.durationSec,
        a: aBuf,
        b: bBuf,
        peaksA: resp.peaksA,
        peaksB: resp.peaksB,
        native: true,
      };
      sandboxListenMode = s.kind === "sep" ? "karaoke" : "clean";
      const secs = (s.stepMs / 1000).toFixed(2);
      const compNote = s.kind === "sep" ? ` · compErr ${s.maxComplementErr.toExponential(1)}` : "";
      ui.sandboxStatus.textContent = tr(
        "doneIn",
        clock(s.durationSec),
        secs,
        s.rtf.toFixed(3),
        `${s.provider.toUpperCase()} ${s.precision.toUpperCase()}${compNote}`
      );
      renderSandboxControls();
    } else if (sandboxBrowserInput) {
      // Chunked fallback for drag-and-drop File objects
      const dec = sandboxBrowserInput.buffer;
      const left = dec.getChannelData(0);
      const right = dec.numberOfChannels > 1 ? dec.getChannelData(1) : null;
      const info = await invokeCmd("file_begin", { sampleRate: dec.sampleRate });
      const stereo = info.kind === "sep";
      const aLChunks = [];
      const aRChunks = [];
      const bLChunks = [];
      const bRChunks = [];
      const seg = Math.round(5 * dec.sampleRate);
      let stats = null;
      for (let from = 0; from < left.length; from += seg) {
        if (fileCancelled) {
          await invokeCmd("file_cancel");
          ui.sandboxStatus.textContent = tr("cancelled");
          return;
        }
        const to = Math.min(left.length, from + seg);
        stats = await invokeCmd("file_push", {
          leftB64: packPcm16Base64(left.subarray(from, to)),
          rightB64: right ? packPcm16Base64(right.subarray(from, to)) : null,
          last: to === left.length,
        });
        aLChunks.push(unpackPcm16Base64(stats.aLB64));
        bLChunks.push(unpackPcm16Base64(stats.bLB64));
        if (stereo && stats.aRB64 && stats.bRB64) {
          aRChunks.push(unpackPcm16Base64(stats.aRB64));
          bRChunks.push(unpackPcm16Base64(stats.bRB64));
        }
        ui.sandboxStatus.textContent = tr("processedOf", clock(to / dec.sampleRate), clock(dec.duration));
      }
      const join = (list) => {
        const total = list.reduce((acc, x) => acc + x.length, 0);
        const out = new Float32Array(total);
        let off = 0;
        for (const c of list) {
          out.set(c, off);
          off += c.length;
        }
        return out;
      };
      const aBuf = buildAudioBuffer(join(aLChunks), stereo ? join(aRChunks) : null, info.sampleRate);
      const bBuf = buildAudioBuffer(join(bLChunks), stereo ? join(bRChunks) : null, info.sampleRate);
      sandboxResult = { kind: info.kind, modelId: info.modelId, sampleRate: info.sampleRate, durationSec: aBuf.duration, a: aBuf, b: bBuf, native: false };
      sandboxListenMode = info.kind === "sep" ? "karaoke" : "clean";
      const secs = (stats.stepMs / 1000).toFixed(2);
      ui.sandboxStatus.textContent = tr(
        "doneIn",
        clock(aBuf.duration),
        secs,
        (stats.stepMs / 1000 / aBuf.duration).toFixed(3),
        `${info.provider.toUpperCase()} ${info.precision.toUpperCase()}`
      );
      renderSandboxControls();
    }
  } catch (err) {
    ui.sandboxStatus.textContent = tr("errorLine", explain(err));
  } finally {
    sandboxBusy = false;
    renderCacheBadges();
  }
});

ui.sandboxAbBtns.addEventListener("click", (e) => {
  const btn = e.target.closest("button[data-sb-mode]");
  if (btn) setFileMix(btn.dataset.sbMode);
});
for (const slider of [ui.labVocals, ui.labMusic]) {
  slider.addEventListener("input", () => {
    slider.parentElement.querySelector("output").textContent = slider.value + "%";
    setFileMix("mix");
  });
}
ui.btnSandboxPlay.addEventListener("click", () => {
  if (sandboxPlaying) stopSandboxPlayback(false);
  else startSandboxPlayback().catch((err) => showAlert(explain(err)));
});
ui.sandboxProgFill.addEventListener("input", () => {
  updatePosition(Number(ui.sandboxProgFill.value));
  if (sandboxPlaying) startSandboxPlayback().catch((err) => showAlert(explain(err)));
});

ui.sandboxExportBtns.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-sb-exp]");
  if (!btn || !sandboxResult || sandboxResult.kind === "preview") return;
  const exp = btn.dataset.sbExp;
  const rawName = (sandboxNativeInfo?.name || sandboxBrowserInput?.name || "output").replace(/\.[^.]+$/, "");
  const suffix = { clean: "harmochrono_clean", vocals: "vocals", accomp: "accompaniment", mix: "harmochrono_mix" }[exp] || "out";
  const suggestedName = `${rawName}_${suffix}.wav`;
  if (IS_TAURI && sandboxResult.native) {
    try {
      const saved = await invokeCmd("export_native_wav", {
        which: exp,
        vocalGain: Number(ui.labVocals.value) / 100,
        musicGain: Number(ui.labMusic.value) / 100,
        suggestedName,
      });
      if (saved) ui.sandboxStatus.textContent = tr("savedTo", saved);
    } catch (err) {
      showAlert(explain(err));
    }
  }
});

// --- Hold-to-Compare & Replay ---
ui.btnCompare.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || ui.btnCompare.disabled) return;
  ui.btnCompare.setPointerCapture(e.pointerId);
  setCompare(true);
});
for (const ev of ["pointerup", "pointercancel", "lostpointercapture", "blur"]) {
  ui.btnCompare.addEventListener(ev, releaseCompare);
}
window.addEventListener("blur", releaseCompare);
window.addEventListener("keydown", (e) => {
  if (ui.drawer.open || currentMode === "sandbox" || ui.btnCompare.disabled) return;
  if (e.code === "Space" && (e.target === document.body || e.target === ui.btnCompare)) {
    e.preventDefault();
    if (!e.repeat) setCompare(true);
  }
});
window.addEventListener("keyup", (e) => {
  if (e.code === "Space") releaseCompare();
});

ui.btnReplayProc.addEventListener("click", () => invokeCmd("replay_last", { which: "proc" }).catch((err) => showAlert(explain(err))));
ui.btnReplayOrig.addEventListener("click", () => invokeCmd("replay_last", { which: "orig" }).catch((err) => showAlert(explain(err))));
ui.btnBackLive.addEventListener("click", () => invokeCmd("back_to_live").catch(() => {}));

ui.btnResetState.addEventListener("click", async () => {
  ui.btnResetState.classList.add("spin");
  setTimeout(() => ui.btnResetState.classList.remove("spin"), 450);
  if (IS_TAURI) await invokeCmd("reset_stream", { clearReplay: false }).catch(() => {});
});

// --- Settings Drawer ---
ui.btnDrawer.addEventListener("click", () => {
  releaseCompare();
  ui.drawer.showModal();
  ui.drawer.scrollTop = 0;
});
ui.btnCloseDrawer.addEventListener("click", () => ui.drawer.close());

ui.selLang.addEventListener("change", async () => {
  await setLanguagePref(ui.selLang.value);
  populateModelSelects();
  renderModelDrawer();
  if (currentState) renderState(currentState);
});

async function saveBackendPrefs() {
  if (!IS_TAURI) return;
  const st = await invokeCmd("set_backend_prefs", {
    backend: ui.selBackend.value,
    cpuThreads: Number(ui.selThreads.value),
  });
  renderState(st);
}
ui.selBackend.addEventListener("change", saveBackendPrefs);
ui.selThreads.addEventListener("change", saveBackendPrefs);

ui.modelList.addEventListener("click", async (e) => {
  const btn = e.target.closest("button[data-act]");
  if (!btn) return;
  const { act, id } = btn.dataset;
  if (act === "download" || act === "activate") {
    await activateModel(id);
  } else if (act === "import") {
    try {
      const rec = await invokeCmd("import_model_file", { modelId: id });
      if (rec) {
        await refreshCacheList();
        await activateModel(id);
      }
    } catch (err) {
      showAlert(tr("importFailed", explain(err)));
    }
  } else if (act === "delete") {
    await invokeCmd("delete_cached_model", { modelId: id });
    await refreshCacheList();
  }
});

ui.btnMicroBench.addEventListener("click", async () => {
  if (!currentState?.modelLoaded) {
    showAlert(tr("benchFirst"));
    return;
  }
  ui.benchOutput.classList.remove("hidden");
  ui.benchOutput.textContent = tr("benchRunning");
  try {
    const d = await invokeCmd("micro_bench", { nBlocks: 14 });
    ui.benchOutput.textContent =
      `Model:    ${d.modelId} (${d.provider.toUpperCase()} ${d.precision.toUpperCase()})\n` +
      `Delay:    ${d.algorithmicDelayMs} ms (Block-${d.blockFrames})\n` +
      `Infer:    ${d.hopP50Ms} ms/10ms (block p50 ${d.blockP50Ms} ms · p95 ${d.blockP95Ms} ms)\n` +
      `RTF:      ${d.rtf}x  [${d.tier}]`;
  } catch (err) {
    ui.benchOutput.textContent = tr("benchError", explain(err));
  }
});

ui.btnClearCache.addEventListener("click", async () => {
  if (!IS_TAURI) return;
  await invokeCmd("clear_cached_models");
  await refreshCacheList();
  showAlert(tr("cacheCleared"));
});

// --- Initialization ---
(async () => {
  const savedLang = await initI18n();
  ui.selLang.value = savedLang;

  if (IS_TAURI) {
    try {
      catalog = await invokeCmd("get_catalog");
    } catch {}
    await listenEvent("engine_state", (st) => renderState(st));
    await listenEvent("download_progress", (p) => {
      if (!p) return;
      const mb = (p.loaded / 1048576).toFixed(1);
      const tot = p.total > 0 ? ` / ${(p.total / 1048576).toFixed(1)} MB` : " MB";
      showAlert(tr("downloadingShare", p.modelId, p.pct, mb + tot));
    });
    await listenEvent("file_progress", (p) => {
      if (p && sandboxBusy) {
        ui.sandboxStatus.textContent = tr("processedOf", clock(p.doneSec), clock(p.totalSec));
      }
    });
  }

  populateModelSelects();
  setModeTab("voice_clean");
  await refreshCacheList();
  kickWaveformLoop();

  if (IS_TAURI) {
    try {
      const st = await invokeCmd("get_state");
      renderState(st);
    } catch (err) {
      showAlert(tr("startNote", explain(err)));
    }
  } else {
    renderTseState({ modeSign: 1.0, tsadProb: 0, tsadActive: false });
  }
})();
