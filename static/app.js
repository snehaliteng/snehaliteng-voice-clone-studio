const PROMPTS = [
  "Hello, I am recording a short sample of my natural speaking voice so this local AI studio can learn my tone, rhythm, and pronunciation clearly.",
  "When the morning sunlight hits the valley, clear acoustic melodies echo across the quiet river and crisp autumn air.",
  "Technology works best when it stays private, responsive, and runs directly on our own hardware without sending personal data anywhere else.",
  "Today I am testing zero-shot speech synthesis on my NVIDIA graphics card, speaking steadily at a comfortable everyday pace."
];

let scriptIndex = 0;
let selectedVoiceId = null;
let voicesCache = [];
let recordedWavBlob = null;
let uploadedFile = null;

// Recording state
let isRecording = false;
let audioCtx = null;
let mediaStream = null;
let sourceNode = null;
let processorNode = null;
let analyserNode = null;
let recordedChunks = [];
let recordingSampleRate = 44100;
let recTimerInterval = null;
let recStartMs = 0;
let animFrameId = null;

// Preview audio player for saved voices
let activePreviewAudio = null;

const el = (id) => document.getElementById(id);

function showToast(msg, type = "info") {
  const area = el("toastArea");
  const div = document.createElement("div");
  div.className = `toast ${type}`;
  div.textContent = msg;
  area.appendChild(div);
  setTimeout(() => div.remove(), 5500);
}

// --- Tabs ---
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => {
      t.classList.remove("active");
      t.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    btn.setAttribute("aria-selected", "true");
    el(`tab-${btn.dataset.tab}`).classList.add("active");
  });
});

// --- Script prompts ---
function syncScriptPrompt() {
  const prompt = PROMPTS[scriptIndex];
  el("scriptText").textContent = `"${prompt}"`;
  if (el("useScriptCheck").checked) {
    el("recTranscript").value = prompt;
  }
}

el("nextScriptBtn").addEventListener("click", () => {
  scriptIndex = (scriptIndex + 1) % PROMPTS.length;
  syncScriptPrompt();
});

el("useScriptCheck").addEventListener("change", (e) => {
  if (e.target.checked) {
    el("recTranscript").value = PROMPTS[scriptIndex];
  } else {
    el("recTranscript").value = "";
  }
});

// --- WAV Encoder (16-bit PCM mono) ---
function encodeWav(float32Samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + float32Samples.length * 2);
  const view = new DataView(buffer);

  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + float32Samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true); // PCM
  view.setUint16(20, 1, true); // Linear PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, float32Samples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < float32Samples.length; i++) {
    const s = Math.max(-1, Math.min(1, float32Samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function mergeFloat32Chunks(chunks) {
  const totalLen = chunks.reduce((acc, c) => acc + c.length, 0);
  const merged = new Float32Array(totalLen);
  let pos = 0;
  for (const chunk of chunks) {
    merged.set(chunk, pos);
    pos += chunk.length;
  }
  return merged;
}

function drawIdleCanvas() {
  const canvas = el("micCanvas");
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#080a0f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#263044";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, canvas.height / 2);
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();
}

function drawWaveformLoop() {
  if (!isRecording || !analyserNode) return;
  const canvas = el("micCanvas");
  const ctx = canvas.getContext("2d");
  const buf = new Uint8Array(analyserNode.fftSize);
  analyserNode.getByteTimeDomainData(buf);

  ctx.fillStyle = "#080a0f";
  ctx.fillRect(0, 0, canvas.width, canvas.height);

  ctx.lineWidth = 2;
  ctx.strokeStyle = "#6366f1";
  ctx.beginPath();

  const sliceWidth = canvas.width / buf.length;
  let x = 0;
  for (let i = 0; i < buf.length; i++) {
    const v = buf[i] / 128.0;
    const y = (v * canvas.height) / 2;
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
    x += sliceWidth;
  }
  ctx.lineTo(canvas.width, canvas.height / 2);
  ctx.stroke();

  animFrameId = requestAnimationFrame(drawWaveformLoop);
}

async function startRecording() {
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
  } catch (err) {
    showToast("Microphone access denied or unavailable: " + err.message, "error");
    return;
  }

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  recordingSampleRate = audioCtx.sampleRate;
  sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  analyserNode = audioCtx.createAnalyser();
  analyserNode.fftSize = 1024;
  processorNode = audioCtx.createScriptProcessor(4096, 1, 1);

  recordedChunks = [];
  recordedWavBlob = null;
  el("saveRecBtn").disabled = true;
  el("recPreviewBox").classList.add("hidden");

  processorNode.onaudioprocess = (event) => {
    if (!isRecording) return;
    const input = event.inputBuffer.getChannelData(0);
    recordedChunks.push(new Float32Array(input));
  };

  sourceNode.connect(analyserNode);
  analyserNode.connect(processorNode);
  processorNode.connect(audioCtx.destination);

  isRecording = true;
  el("recordBtn").classList.add("recording");
  el("recordBtnLabel").textContent = "Stop Recording";

  recStartMs = Date.now();
  recTimerInterval = setInterval(() => {
    const secs = Math.floor((Date.now() - recStartMs) / 1000);
    const mm = String(Math.floor(secs / 60)).padStart(2, "0");
    const ss = String(secs % 60).padStart(2, "0");
    el("recTimer").textContent = `${mm}:${ss}`;
  }, 200);

  drawWaveformLoop();
}

function stopRecording() {
  isRecording = false;
  clearInterval(recTimerInterval);
  cancelAnimationFrame(animFrameId);

  if (processorNode) processorNode.disconnect();
  if (analyserNode) analyserNode.disconnect();
  if (sourceNode) sourceNode.disconnect();
  if (mediaStream) mediaStream.getTracks().forEach((t) => t.stop());
  if (audioCtx) audioCtx.close();

  el("recordBtn").classList.remove("recording");
  el("recordBtnLabel").textContent = "Start Recording";
  drawIdleCanvas();

  const merged = mergeFloat32Chunks(recordedChunks);
  if (merged.length < recordingSampleRate * 1.0) {
    showToast("Recording too short. Please record at least 2-3 seconds.", "error");
    return;
  }

  recordedWavBlob = encodeWav(merged, recordingSampleRate);
  const url = URL.createObjectURL(recordedWavBlob);
  el("recPreviewAudio").src = url;
  el("recPreviewBox").classList.remove("hidden");
  el("saveRecBtn").disabled = false;
}

el("recordBtn").addEventListener("click", () => {
  if (isRecording) stopRecording();
  else startRecording();
});

// --- Upload handling ---
function handleUploadedFile(file) {
  if (!file) return;
  uploadedFile = file;
  const baseName = file.name.replace(/\.[^/.]+$/, "");
  if (!el("uploadVoiceName").value.trim()) {
    el("uploadVoiceName").value = baseName.slice(0, 40);
  }
  el("uploadFileMeta").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  el("uploadPreviewAudio").src = URL.createObjectURL(file);
  el("uploadPreviewBox").classList.remove("hidden");
  el("saveUploadBtn").disabled = false;
}

el("fileInput").addEventListener("change", (e) => {
  handleUploadedFile(e.target.files[0]);
});

const dropzone = el("dropzone");
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) {
    handleUploadedFile(e.dataTransfer.files[0]);
  }
});

// --- Save Voice Sample ---
async function uploadVoiceSample({ fileBlob, filename, name, refText, button }) {
  if (!name.trim()) {
    showToast("Please enter a voice profile name.", "error");
    return;
  }
  button.disabled = true;
  const orig = button.textContent;
  button.textContent = "Saving...";
  try {
    const fd = new FormData();
    fd.append("file", fileBlob, filename);
    fd.append("name", name.trim());
    fd.append("ref_text", refText.trim());

    const res = await fetch("/api/voices", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to save voice");

    showToast(`Saved voice "${data.name}" (${data.duration_sec.toFixed(1)}s)`, "success");
    await fetchVoices(data.id);
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    button.disabled = false;
    button.textContent = orig;
  }
}

el("saveRecBtn").addEventListener("click", () => {
  if (!recordedWavBlob) return;
  uploadVoiceSample({
    fileBlob: recordedWavBlob,
    filename: "mic_recording.wav",
    name: el("recVoiceName").value,
    refText: el("recTranscript").value,
    button: el("saveRecBtn"),
  });
});

el("saveUploadBtn").addEventListener("click", () => {
  if (!uploadedFile) return;
  uploadVoiceSample({
    fileBlob: uploadedFile,
    filename: uploadedFile.name,
    name: el("uploadVoiceName").value,
    refText: el("uploadTranscript").value,
    button: el("saveUploadBtn"),
  });
});

// --- Voices List ---
function updateActiveVoicePill() {
  const voice = voicesCache.find((v) => v.id === selectedVoiceId);
  el("activeVoicePill").textContent = voice ? `Active: ${voice.name}` : "No voice selected";
}

async function fetchVoices(selectId = null) {
  try {
    const res = await fetch("/api/voices");
    const voices = await res.json();
    voicesCache = voices;
    el("voiceCount").textContent = `${voices.length} voice${voices.length === 1 ? "" : "s"}`;

    if (selectId) {
      selectedVoiceId = selectId;
    } else if (!voices.some((v) => v.id === selectedVoiceId)) {
      selectedVoiceId = voices.length ? voices[0].id : null;
    }
    updateActiveVoicePill();
    renderVoices();
  } catch (err) {
    console.error(err);
  }
}

function renderVoices() {
  const list = el("voiceList");
  if (!voicesCache.length) {
    list.innerHTML = `<div class="empty-state">No voice samples yet. Record or upload one above.</div>`;
    return;
  }
  list.innerHTML = "";
  for (const v of voicesCache) {
    const card = document.createElement("div");
    card.className = `voice-card ${v.id === selectedVoiceId ? "selected" : ""}`;
    card.addEventListener("click", () => {
      selectedVoiceId = v.id;
      updateActiveVoicePill();
      renderVoices();
    });

    const modeTag = v.ref_text ? "ICL + Transcript" : "Speaker Embedding";
    card.innerHTML = `
      <div class="voice-card-info">
        <div class="voice-card-name">
          <span>${escapeHtml(v.name)}</span>
          <span class="badge">${v.duration_sec.toFixed(1)}s</span>
        </div>
        <div class="voice-card-meta">${modeTag}${v.ref_text ? " · " + escapeHtml(v.ref_text) : ""}</div>
      </div>
      <div class="voice-card-actions">
        <button class="icon-btn play-btn" type="button">Play</button>
        <button class="icon-btn danger del-btn" type="button">Delete</button>
      </div>
    `;

    card.querySelector(".play-btn").addEventListener("click", (e) => {
      e.stopPropagation();
      if (activePreviewAudio) {
        activePreviewAudio.pause();
      }
      activePreviewAudio = new Audio(`/api/voices/${v.id}/audio`);
      activePreviewAudio.play();
    });

    card.querySelector(".del-btn").addEventListener("click", async (e) => {
      e.stopPropagation();
      await fetch(`/api/voices/${v.id}`, { method: "DELETE" });
      if (selectedVoiceId === v.id) selectedVoiceId = null;
      await fetchVoices();
    });

    list.appendChild(card);
  }
}

// --- TTS Synthesis ---
document.querySelectorAll(".chip").forEach((chip) => {
  chip.addEventListener("click", () => {
    el("ttsText").value = chip.dataset.sample;
    updateCharCount();
  });
});

function updateCharCount() {
  el("charCount").textContent = `${el("ttsText").value.length} characters`;
}
el("ttsText").addEventListener("input", updateCharCount);
el("clearTextBtn").addEventListener("click", () => {
  el("ttsText").value = "";
  updateCharCount();
});

el("generateBtn").addEventListener("click", async () => {
  const text = el("ttsText").value.trim();
  if (!selectedVoiceId) {
    showToast("Please record or upload and select a voice sample first.", "error");
    return;
  }
  if (!text) {
    showToast("Please enter some text to synthesize.", "error");
    return;
  }

  const btn = el("generateBtn");
  const spinner = el("genSpinner");
  const btnText = el("generateBtnText");
  btn.disabled = true;
  spinner.classList.remove("hidden");
  btnText.textContent = "Generating on GPU (first run loads model)...";

  try {
    const res = await fetch("/api/synthesize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        voice_id: selectedVoiceId,
        text,
        language: el("languageSelect").value,
        mode: el("modeSelect").value,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Synthesis failed");

    el("latestOutputCard").classList.remove("hidden");
    el("latestMetrics").textContent =
      `Audio: ${data.duration_sec.toFixed(2)}s · Gen time: ${data.generation_time_sec.toFixed(2)}s · RTF: ${data.rtf.toFixed(2)}x · Device: ${data.device}`;
    el("latestAudio").src = data.audio_url;
    el("latestDownloadBtn").href = data.audio_url;
    el("latestDownloadBtn").download = `cloned_${data.id}.wav`;
    el("latestAudio").play().catch(() => {});

    await fetchOutputs();
    await fetchStatus();
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    btn.disabled = false;
    spinner.classList.add("hidden");
    btnText.textContent = "Generate Voice on GPU";
  }
});

// --- Outputs History ---
async function fetchOutputs() {
  try {
    const res = await fetch("/api/outputs");
    const items = await res.json();
    el("outputCount").textContent = `${items.length} clip${items.length === 1 ? "" : "s"}`;
    const list = el("outputList");
    if (!items.length) {
      list.innerHTML = `<div class="empty-state">Generated speech clips will appear here.</div>`;
      return;
    }
    list.innerHTML = "";
    for (const item of items) {
      const div = document.createElement("div");
      div.className = "output-item";
      div.innerHTML = `
        <div class="output-item-head">
          <div class="output-item-text" title="${escapeHtml(item.text)}">${escapeHtml(item.voice_name)}: "${escapeHtml(item.text)}"</div>
          <div class="voice-card-actions">
            <a class="icon-btn" href="${item.audio_url}" download="cloned_${item.id}.wav">WAV</a>
            <button class="icon-btn danger del-out-btn" type="button">Delete</button>
          </div>
        </div>
        <audio controls src="${item.audio_url}"></audio>
      `;
      div.querySelector(".del-out-btn").addEventListener("click", async () => {
        await fetch(`/api/outputs/${item.id}`, { method: "DELETE" });
        await fetchOutputs();
      });
      list.appendChild(div);
    }
  } catch (err) {
    console.error(err);
  }
}

// --- GPU & Model Status ---
async function fetchStatus() {
  try {
    const res = await fetch("/api/status");
    const s = await res.json();

    const dot = el("gpuDot");
    const badge = el("modelBadge");
    const loadBtn = el("loadModelBtn");

    if (s.cuda_available) {
      el("gpuName").textContent = s.gpu_name;
      const pct = s.vram_total_mb ? Math.min(100, (s.vram_allocated_mb / s.vram_total_mb) * 100) : 0;
      el("vramFill").style.width = `${pct.toFixed(1)}%`;
      el("vramText").textContent = `${(s.vram_allocated_mb / 1024).toFixed(2)} / ${(s.vram_total_mb / 1024).toFixed(1)} GB VRAM`;
    } else {
      el("gpuName").textContent = "CPU Mode (CUDA unavailable)";
      el("vramText").textContent = "No CUDA GPU";
    }

    dot.classList.remove("ready", "error");
    badge.classList.remove("ok");

    if (s.error) {
      dot.classList.add("error");
      badge.textContent = "Error";
      loadBtn.disabled = false;
      loadBtn.textContent = "Retry Load";
    } else if (s.loading) {
      badge.textContent = "Loading Model...";
      loadBtn.disabled = true;
      loadBtn.textContent = "Loading...";
    } else if (s.model_loaded) {
      dot.classList.add("ready");
      badge.classList.add("ok");
      badge.textContent = "Model Ready on GPU";
      loadBtn.disabled = true;
      loadBtn.textContent = "Loaded";
    } else {
      badge.textContent = "Standby";
      loadBtn.disabled = false;
      loadBtn.textContent = "Load Model";
    }
  } catch (err) {
    console.error(err);
  }
}

el("loadModelBtn").addEventListener("click", async () => {
  el("loadModelBtn").disabled = true;
  el("loadModelBtn").textContent = "Loading...";
  el("modelBadge").textContent = "Downloading / Loading...";
  try {
    const res = await fetch("/api/model/load", { method: "POST" });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Failed to load model");
    showToast("Qwen3-TTS model loaded onto NVIDIA GPU!", "success");
  } catch (err) {
    showToast(err.message, "error");
  } finally {
    await fetchStatus();
  }
});

function escapeHtml(str) {
  return String(str)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

// Init
syncScriptPrompt();
drawIdleCanvas();
fetchStatus();
fetchVoices();
fetchOutputs();
setInterval(fetchStatus, 4000);
