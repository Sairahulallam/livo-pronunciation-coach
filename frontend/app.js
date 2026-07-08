const MIN_DUR = 30;
const MAX_DUR = 45;
const TOLERANCE = 1.0; // small buffer to match backend tolerance

let selectedBlob = null;   // the audio Blob/File we will submit
let selectedName = "recording.wav";
let selectedDuration = null;

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const fileChipHolder = document.getElementById("file-chip-holder");
const durationNote = document.getElementById("duration-note");
const submitBtn = document.getElementById("submit-btn");
const consentCheck = document.getElementById("consent-check");
const errorBox = document.getElementById("error-box");
const loading = document.getElementById("loading");
const resultsCard = document.getElementById("results-card");

function showError(msg) {
  errorBox.style.display = "block";
  errorBox.textContent = msg;
}
function clearError() {
  errorBox.style.display = "none";
  errorBox.textContent = "";
}

function updateSubmitEnabled() {
  submitBtn.disabled = !(selectedBlob && consentCheck.checked && durationOk());
}
function durationOk() {
  if (selectedDuration == null) return false;
  return selectedDuration >= (MIN_DUR - TOLERANCE) && selectedDuration <= (MAX_DUR + TOLERANCE);
}

consentCheck.addEventListener("change", updateSubmitEnabled);

// ---------------------------------------------------------------------
// File upload + drag/drop
// ---------------------------------------------------------------------
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("drag");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) {
    handleFile(e.dataTransfer.files[0]);
  }
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) handleFile(fileInput.files[0]);
});

function handleFile(file) {
  clearError();
  const url = URL.createObjectURL(file);
  const probe = new Audio(url);
  probe.addEventListener("loadedmetadata", () => {
    selectedDuration = probe.duration;
    selectedBlob = file;
    selectedName = file.name;
    renderFileChip(file.name, selectedDuration);
    updateSubmitEnabled();
    URL.revokeObjectURL(url);
  });
  probe.addEventListener("error", () => {
    showError("Could not read that file's duration. Try a standard WAV or MP3.");
  });
}

function renderFileChip(name, duration) {
  fileChipHolder.innerHTML = `
    <div class="file-chip">
      <span>${name} &mdash; ${duration.toFixed(1)}s</span>
      <span class="remove" id="chip-remove">remove</span>
    </div>`;
  document.getElementById("chip-remove").addEventListener("click", () => {
    selectedBlob = null; selectedDuration = null;
    fileChipHolder.innerHTML = "";
    durationNote.innerHTML = "";
    updateSubmitEnabled();
  });
  if (durationOk()) {
    durationNote.innerHTML = `<div class="duration-note ok">&#10003; ${duration.toFixed(1)}s is within the 30&ndash;45s window.</div>`;
  } else {
    durationNote.innerHTML = `<div class="duration-note bad">&#10007; Must be 30&ndash;45 seconds (yours is ${duration.toFixed(1)}s). Trim it or record again.</div>`;
  }
}

// ---------------------------------------------------------------------
// Live recording
// ---------------------------------------------------------------------
const recBtn = document.getElementById("rec-btn");
const recTimer = document.getElementById("rec-timer");
const waveCanvas = document.getElementById("wave-canvas");
const waveCtx = waveCanvas.getContext("2d");

let mediaRecorder = null;
let recordedChunks = [];
let recStartTime = null;
let recTimerInterval = null;
let audioCtx, analyser, dataArray, animId, stream;

function resizeCanvas() {
  waveCanvas.width = waveCanvas.clientWidth * devicePixelRatio;
  waveCanvas.height = waveCanvas.clientHeight * devicePixelRatio;
}
window.addEventListener("resize", resizeCanvas);
resizeCanvas();

recBtn.addEventListener("click", async () => {
  if (!mediaRecorder || mediaRecorder.state === "inactive") {
    await startRecording();
  } else {
    stopRecording();
  }
});

async function startRecording() {
  clearError();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch (e) {
    showError("Microphone access was denied. You can still upload a file instead.");
    return;
  }
  recordedChunks = [];
  mediaRecorder = new MediaRecorder(stream);
  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) recordedChunks.push(e.data); };
  mediaRecorder.onstop = onRecordingStop;
  mediaRecorder.start();

  recStartTime = Date.now();
  recBtn.classList.add("active");
  recTimerInterval = setInterval(() => {
    const elapsed = (Date.now() - recStartTime) / 1000;
    recTimer.textContent = formatTime(elapsed);
    if (elapsed >= MAX_DUR) stopRecording();
  }, 200);

  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(stream);
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 256;
  dataArray = new Uint8Array(analyser.frequencyBinCount);
  source.connect(analyser);
  drawWave();
}

function stopRecording() {
  if (mediaRecorder && mediaRecorder.state !== "inactive") mediaRecorder.stop();
  clearInterval(recTimerInterval);
  recBtn.classList.remove("active");
  if (stream) stream.getTracks().forEach((t) => t.stop());
  cancelAnimationFrame(animId);
}

function onRecordingStop() {
  const elapsed = (Date.now() - recStartTime) / 1000;
  const blob = new Blob(recordedChunks, { type: "audio/webm" });
  clearError();
  if (elapsed < MIN_DUR - TOLERANCE) {
    showError(`Recording was only ${elapsed.toFixed(1)}s. Please record at least ${MIN_DUR} seconds.`);
    return;
  }
  selectedBlob = blob;
  selectedDuration = elapsed;
  selectedName = "recording.webm";
  renderFileChip("Live recording", elapsed);
  updateSubmitEnabled();
}

function drawWave() {
  animId = requestAnimationFrame(drawWave);
  analyser.getByteTimeDomainData(dataArray);
  const w = waveCanvas.width, h = waveCanvas.height;
  waveCtx.clearRect(0, 0, w, h);
  waveCtx.lineWidth = 2 * devicePixelRatio;
  waveCtx.strokeStyle = "#5eead4";
  waveCtx.beginPath();
  const sliceWidth = w / dataArray.length;
  let x = 0;
  for (let i = 0; i < dataArray.length; i++) {
    const v = dataArray[i] / 128.0;
    const y = (v * h) / 2;
    if (i === 0) waveCtx.moveTo(x, y); else waveCtx.lineTo(x, y);
    x += sliceWidth;
  }
  waveCtx.stroke();
}

function formatTime(sec) {
  const m = Math.floor(sec / 60);
  const s = Math.floor(sec % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

// ---------------------------------------------------------------------
// Submit
// ---------------------------------------------------------------------
submitBtn.addEventListener("click", async () => {
  clearError();
  if (!selectedBlob) return;
  if (!API_URL || API_URL.includes("YOUR-BACKEND-URL-HERE")) {
    showError("Developer setup needed: set API_URL at the bottom of index.html to your deployed backend URL.");
    return;
  }

  submitBtn.disabled = true;
  loading.classList.add("show");
  resultsCard.classList.remove("show");

  const form = new FormData();
  form.append("audio", selectedBlob, selectedName);
  const refText = document.getElementById("reference-text").value.trim();
  if (refText) form.append("reference_text", refText);

  try {
    const res = await fetch(`${API_URL}/analyze`, { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Analysis failed. Please try again.");
    } else {
      renderResults(data);
    }
  } catch (e) {
    showError("Could not reach the analysis service. Check the backend URL and that it's running.");
  } finally {
    loading.classList.remove("show");
    updateSubmitEnabled();
  }
});

// ---------------------------------------------------------------------
// Results rendering
// ---------------------------------------------------------------------
function renderResults(data) {
  resultsCard.classList.add("show");
  resultsCard.scrollIntoView({ behavior: "smooth", block: "start" });

  const score = Math.round(data.overall_score);
  document.getElementById("score-num").innerHTML = `${score}<span>/100</span>`;
  const circumference = 2 * Math.PI * 46;
  const arc = document.getElementById("score-arc");
  arc.setAttribute("stroke-dasharray", circumference);
  arc.setAttribute("stroke-dashoffset", circumference * (1 - score / 100));
  arc.setAttribute("stroke", score >= 78 ? "#5eead4" : score >= 55 ? "#f2c14e" : "#fb7a5d");

  const verdictEl = document.getElementById("score-verdict");
  if (score >= 78) verdictEl.textContent = "Clear, confident pronunciation overall.";
  else if (score >= 55) verdictEl.textContent = "Understandable, with a few rough spots to smooth out.";
  else verdictEl.textContent = "Several words are hard to follow — see highlights below.";

  const transcriptEl = document.getElementById("transcript");
  transcriptEl.innerHTML = "";
  data.words.forEach((w) => {
    const span = document.createElement("span");
    const cls = w.score >= 78 ? "good" : w.score >= 55 ? "mid" : "bad";
    span.className = `tok ${cls}`;
    span.textContent = w.word;

    if (w.issue) {
      const tip = document.createElement("div");
      tip.className = "tip";
      let html = `<div class="t-issue">${w.issue} (${Math.round(w.score)}/100)</div>`;
      if (w.detail) html += `<div>${w.detail}</div>`;
      if (w.expected_phonemes || w.heard_phonemes) {
        html += `<div class="t-phon">expected: ${w.expected_phonemes || "—"}</div>`;
        html += `<div class="t-phon">heard: ${w.heard_phonemes || "—"}</div>`;
      }
      tip.innerHTML = html;
      span.appendChild(tip);
    }
    transcriptEl.appendChild(span);
  });

  const notesBox = document.getElementById("notes-box");
  if (data.notes) {
    notesBox.style.display = "block";
    notesBox.textContent = data.notes;
  } else {
    notesBox.style.display = "none";
  }
}
