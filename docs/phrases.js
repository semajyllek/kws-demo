// phrases.js: the phrase page. Microphone -> capture.js (16 kHz, 80 ms pieces) -> worker.js (encoder + detector) -> tiles.
const LANGS = {
  en: [{ text: "hey lumen", hint: "" }, { text: "zorbixmus", hint: "an invented word" },
       { text: "melchizar", hint: "an invented word" }],
  es: [{ text: "oye lumen", hint: "" }, { text: "francisco", hint: "" }],
  zh: [{ text: "你好米雅", hint: "nǐ hǎo mǐ yǎ" }, { text: "你好小鹿", hint: "nǐ hǎo xiǎo lù" },
       { text: "人口变化", hint: "rénkǒu biànhuà" }],
};
const FLASH_MS = 1200;
// English also comes in two smaller sizes, each with its own encoder and its own detectors (models/en/<size>/).
const SIZES = {
  full: { dir: "", note: "full encoder: 21.4 MB" },
  S16: { dir: "S16/", note: "small encoder (S16): 2.4 MB, about 6× faster here than full" },
  W48: { dir: "W48/", note: "tiny encoder (W48): 1.3 MB, about 12× faster here than full" },
};

const $ = (id) => document.getElementById(id);
let lang = "en", size = "full", worker = null, ready = false, listening = false;
let audio = null; // {ctx, stream, node}
let tiles = [], counts = [], shown = [], msAvg = null;

const RUNTIME_MB = 10; // onnxruntime-web's WebAssembly, downloaded once for every model

// The folder holding the current language's (and, for English, size's) manifest, encoder and detectors.
const modelBase = () => `models/${lang}/` + (lang === "en" ? SIZES[size].dir : "");

// List the current model's files, with sizes, as download links.
async function listFiles() {
  const box = $("files"), base = modelBase(), mine = base;
  box.textContent = "";
  const manifest = await (await fetch(base + "manifest.json", { cache: "no-cache" })).json();
  const files = [{ file: manifest.encoder, what: "encoder" }, ...manifest.detectors.map((d) => ({ file: d.file, what: "detector" }))];
  let total = RUNTIME_MB;
  for (const f of files) {
    const res = await fetch(base + f.file, { method: "HEAD" });
    if (mine !== modelBase()) return; // the language or size changed meanwhile
    const mb = Number(res.headers.get("content-length")) / 1e6;
    total += mb;
    const li = document.createElement("li");
    li.innerHTML = `<a download></a><span class="what"></span><span class="size"></span>`;
    li.querySelector("a").href = base + f.file;
    li.querySelector("a").textContent = f.file;
    li.querySelector(".what").textContent = f.what;
    li.querySelector(".size").textContent = mb ? `${mb.toFixed(1)} MB` : "";
    box.appendChild(li);
  }
  if (!ready && !listening) setStatus(`The first start downloads about ${Math.round(total)} MB (this model and the runtime).`);
}

// Show the size switch (English only) and what the chosen size is.
function drawSizes() {
  $("sizes").hidden = lang !== "en";
  document.querySelectorAll("#sizes button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.size === size)));
  $("size-note").textContent = lang === "en" ? SIZES[size].note : "";
}

// Draw one tile per phrase of the current language.
function drawTiles() {
  const box = $("tiles");
  drawSizes();
  box.textContent = "";
  listFiles().catch(() => {});
  tiles = LANGS[lang].map((p) => {
    const el = document.createElement("div");
    el.className = "tile";
    el.innerHTML = `<div class="phrase"></div><div class="hint"></div><div class="meter"><i></i></div>
      <div class="tile-foot"><span class="prob">–</span><span class="count">0 detections</span></div>`;
    el.querySelector(".phrase").textContent = p.text;
    el.querySelector(".hint").textContent = p.hint;
    box.appendChild(el);
    return el;
  });
  counts = tiles.map(() => 0);
  shown = tiles.map(() => 0);
}

function setStatus(text, error = false) {
  $("status").textContent = text;
  $("status").classList.toggle("error", error);
}

// Start a worker for the current language; resolves when its models are loaded.
function loadLanguage() {
  if (worker) worker.terminate();
  ready = false;
  msAvg = null;
  worker = new Worker("worker.js");
  worker.onmessage = onWorker;
  return new Promise((resolve, reject) => {
    worker.onerror = (e) => reject(new Error(e.message || "the worker failed to start"));
    worker.addEventListener("message", (ev) => {
      if (ev.data.type === "ready") resolve();
      if (ev.data.type === "error") reject(new Error(ev.data.message));
    });
    worker.postMessage({ type: "load", base: modelBase() });
  });
}

function onWorker(ev) {
  const m = ev.data;
  if (m.type === "progress") {
    setStatus(`Downloading the ${langName()} model: ${(m.loaded / 1e6).toFixed(1)} of ${(m.total / 1e6).toFixed(1)} MB`);
  } else if (m.type === "ready") {
    ready = true;
  } else if (m.type === "step") {
    msAvg = msAvg === null ? m.ms : 0.95 * msAvg + 0.05 * m.ms;
    m.results.forEach((r, i) => update(i, r, m.t));
    if (listening && Math.round(m.t / 0.08) % 12 === 0) {
      setStatus(`Listening. Each 80 ms of audio takes ${msAvg.toFixed(1)} ms to check on this device.`);
    }
  } else if (m.type === "error") {
    setStatus(`Something went wrong: ${m.message}`, true);
  }
}

const langName = () => ({ en: "English", es: "Spanish", zh: "Mandarin" })[lang];

// Show phrase i's probability; flash the tile and log the detection when it fires.
function update(i, r, t) {
  const tile = tiles[i];
  if (!tile) return;
  shown[i] = Math.max(r.probability, shown[i] * 0.8); // decay so short peaks stay visible
  tile.querySelector(".meter i").style.width = `${(shown[i] * 100).toFixed(1)}%`;
  tile.querySelector(".prob").textContent = `p = ${r.probability.toFixed(2)}`;
  if (!r.fired) return;
  counts[i]++;
  tile.querySelector(".count").textContent = `${counts[i]} detection${counts[i] === 1 ? "" : "s"}`;
  tile.classList.add("fired");
  setTimeout(() => tile.classList.remove("fired"), FLASH_MS);
  const li = document.createElement("li");
  li.innerHTML = `<span class="t"></span><span class="w"></span><span class="p"></span>`;
  li.querySelector(".t").textContent = `${t.toFixed(1)} s`;
  li.querySelector(".w").textContent = r.phrase;
  li.querySelector(".p").textContent = `p = ${r.probability.toFixed(3)}`;
  $("log").prepend(li);
  while ($("log").children.length > 8) $("log").lastChild.remove();
}

// The microphone as 16 kHz pieces posted to the current worker.
async function openMic() {
  const stream = await navigator.mediaDevices.getUserMedia({
    audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
  });
  let ctx, source;
  try { // most browsers resample the microphone to the context's rate themselves
    ctx = new AudioContext({ sampleRate: 16000 });
    source = ctx.createMediaStreamSource(stream);
  } catch (e) { // others (Firefox) can't: run at the device rate, and capture.js resamples
    if (ctx) ctx.close();
    ctx = new AudioContext();
    source = ctx.createMediaStreamSource(stream);
  }
  await ctx.audioWorklet.addModule("capture.js");
  const node = new AudioWorkletNode(ctx, "capture");
  node.port.onmessage = (ev) => {
    $("level").style.width = `${Math.min(100, Math.sqrt(ev.data.peak) * 100).toFixed(0)}%`;
    if (ready && listening) worker.postMessage({ type: "audio", samples: ev.data.samples }, [ev.data.samples.buffer]);
  };
  const mute = ctx.createGain(); // keeps the graph pulling audio without playing it back
  mute.gain.value = 0;
  source.connect(node).connect(mute).connect(ctx.destination);
  await ctx.resume();
  return { ctx, stream, node };
}

function closeMic() {
  if (!audio) return;
  audio.stream.getTracks().forEach((t) => t.stop());
  audio.ctx.close();
  audio = null;
  $("level").style.width = "0";
}

async function start() {
  $("go").disabled = true;
  try {
    if (!ready) {
      setStatus(`Loading the ${langName()} model…`);
      await loadLanguage();
    }
    setStatus("Waiting for microphone permission…");
    audio = await openMic();
    worker.postMessage({ type: "reset" });
    listening = true;
    $("go").textContent = "Stop";
    setStatus("Listening. Say one of the phrases.");
  } catch (e) {
    closeMic();
    const denied = e && (e.name === "NotAllowedError" || e.name === "SecurityError");
    setStatus(denied ? "The microphone is blocked. Allow it for this page and press Start again." : `Couldn't start: ${e.message}`, true);
  }
  $("go").disabled = false;
}

function stop() {
  listening = false;
  closeMic();
  $("go").textContent = "Start listening";
  setStatus("Stopped.");
}

async function switchLanguage(next) {
  if (next === lang) return;
  lang = next;
  document.querySelectorAll(".langs button[data-lang]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  await reloadModel();
}

async function switchSize(next) {
  if (next === size) return;
  size = next;
  await reloadModel();
}

// After a language or size change: redraw, and if listening, load the new model and carry on.
async function reloadModel() {
  drawTiles();
  $("log").textContent = "";
  const wasListening = listening;
  listening = false;
  ready = false;
  if (worker) { worker.terminate(); worker = null; }
  if (!wasListening) { setStatus("Press Start to download this model and listen."); return; }
  $("go").disabled = true;
  try {
    setStatus(`Loading the ${langName()} model…`);
    await loadLanguage();
    worker.postMessage({ type: "reset" });
    listening = true;
    setStatus("Listening. Say one of the phrases.");
  } catch (e) {
    setStatus(`Couldn't load the model: ${e.message}`, true);
  }
  $("go").disabled = false;
}

document.querySelectorAll(".langs button[data-lang]").forEach((b) => b.addEventListener("click", () => switchLanguage(b.dataset.lang)));
document.querySelectorAll("#sizes button").forEach((b) => b.addEventListener("click", () => switchSize(b.dataset.size)));
$("go").addEventListener("click", () => (listening ? stop() : start()));
drawTiles();
