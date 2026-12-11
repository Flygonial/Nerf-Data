"use strict";
// View layer only: all logic lives in shotplot/gui/bridge.py (WebBridge),
// which returns JSON state that this file renders.

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";
const UPLOAD_PATH = "/tmp/_shotplot_upload";
const SLIDER_DEBOUNCE_MS = 150;

const $ = (id) => document.getElementById(id);

let pyodide = null;
let bridge = null;
let loadUpload = null;
let queuedFile = null;
let busy = false;
let previewSeq = 0;
const sliderInputs = new Map();  // slider key -> {input, value (readout), fmt}  // newest preview wins even if an older one decodes later

const view = {
  image: null,    // HTMLImageElement of the current preview
  corners: [],    // preview px
  fit: null,      // {scale, ox, oy} in canvas px: the view as last drawn
  zoom: null,     // {scale, ox, oy} while zoomed in; null = the default fitted view
  previewScale: 1,  // analysed-image px per preview px (from the bridge)
};

// --- zoom (mirrors shotplot/gui/zoom.py; keep the two in step) ---------------
const ZOOM_STEP = 1.25;               // per mouse-wheel notch
const MAX_CSS_PX_PER_IMAGE_PX = 8;    // zoom-in limit

function fitTransform(imgW, imgH, viewW, viewH) {
  const scale = Math.min(viewW / imgW, viewH / imgH);
  return { scale, ox: (viewW - imgW * scale) / 2, oy: (viewH - imgH * scale) / 2 };
}

// Where the image is larger than the view, keep it covering the view (no gap at an
// edge); an axis it doesn't fill is left alone so the point under the cursor stays put.
function clampPan(v, imgW, imgH, viewW, viewH) {
  const axis = (off, len, viewLen) => {
    const spare = viewLen - len * v.scale;
    return spare >= 0 ? off : Math.min(0, Math.max(spare, off));
  };
  return { scale: v.scale, ox: axis(v.ox, imgW, viewW), oy: axis(v.oy, imgH, viewH) };
}

// Zoom by `factor` keeping the image point under (cx, cy) in place; null = back to fit.
function zoomAt(v, factor, cx, cy, imgW, imgH, viewW, viewH, maxScale) {
  const fit = fitTransform(imgW, imgH, viewW, viewH);
  const s = Math.min(Math.max(v.scale * factor, fit.scale), Math.max(fit.scale, maxScale));
  if (s <= fit.scale) return null;
  // The image point under the cursor; off the image, the nearest point of its edge.
  const ix = Math.min(Math.max((cx - v.ox) / v.scale, 0), imgW);
  const iy = Math.min(Math.max((cy - v.oy) / v.scale, 0), imgH);
  const ax = v.ox + ix * v.scale, ay = v.oy + iy * v.scale;  // held where it is on screen
  return clampPan({ scale: s, ox: ax - ix * s, oy: ay - iy * s }, imgW, imgH, viewW, viewH);
}

// --- console -----------------------------------------------------------------
function logLine(text, level = "info") {
  const el = $("console");
  const line = document.createElement("div");
  line.className = "log-" + level;
  line.textContent = text;
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
}

// --- bridge calls --------------------------------------------------------------
function render(st) {
  for (const [text, level] of st.logs) logLine(text, level);
  $("instruction").textContent = st.instruction;
  const run = $("run");
  run.textContent = st.run_label;
  run.disabled = st.finished;
  view.corners = st.corners;
  syncColourControls(st);
  if (st.preview) {
    const seq = ++previewSeq;
    const img = new Image();
    img.onload = () => {
      if (seq !== previewSeq) return;
      view.image = img;
      view.previewScale = st.preview_scale;
      view.zoom = null;  // a new photo or step preview starts fitted
      draw();
    };
    img.src = st.preview;
  } else {
    draw();
  }
}

// A Python exception's message is its whole traceback: show only the last line.
function errorText(err) {
  const text = String(err && err.message ? err.message : err).trim();
  return text.includes("Traceback") ? text.split("\n").pop() : text;
}

function call(method, ...args) {
  if (!bridge) return null;
  let st;
  try {
    st = JSON.parse(bridge[method](...args));
  } catch (err) {
    logLine(errorText(err), "error");
    return null;
  }
  render(st);
  return st;
}

// --- canvas ------------------------------------------------------------------
function resizeCanvas() {
  const canvas = $("view");
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
    view.zoom = null;  // the fitted view changes with the canvas size
  }
}

function draw() {
  resizeCanvas();
  const canvas = $("view");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const img = view.image;
  if (!img) { view.fit = null; return; }
  view.fit = view.zoom || fitTransform(img.naturalWidth, img.naturalHeight, canvas.width, canvas.height);
  const { scale, ox, oy } = view.fit;
  // Enlarged pixels are drawn as sharp squares, for precise corner clicks.
  const dpr = window.devicePixelRatio || 1;
  ctx.imageSmoothingEnabled = scale / view.previewScale < 2 * dpr;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, ox, oy, img.naturalWidth * scale, img.naturalHeight * scale);

  const pts = view.corners.map(([x, y]) => [ox + x * scale, oy + y * scale]);
  if (!pts.length) return;
  const accent = "#2563eb";
  ctx.lineWidth = 2 * dpr;
  ctx.strokeStyle = accent;
  ctx.beginPath();
  pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  if (pts.length === 4) ctx.closePath();
  ctx.stroke();
  ctx.font = `bold ${12 * dpr}px "Segoe UI", system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  pts.forEach(([x, y], i) => {
    ctx.fillStyle = accent;
    ctx.beginPath();
    ctx.arc(x, y, 6 * dpr, 0, 2 * Math.PI);
    ctx.fill();
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = "rgba(0,0,0,0.6)";
    ctx.lineWidth = 3 * dpr;
    ctx.strokeText(String(i + 1), x + 12 * dpr, y - 12 * dpr);
    ctx.fillText(String(i + 1), x + 12 * dpr, y - 12 * dpr);
  });
}

function onCanvasWheel(e) {
  if (!view.image || !view.fit) return;
  e.preventDefault();  // zoom the image, not the page
  const canvas = $("view");
  const cx = e.offsetX * canvas.width / canvas.clientWidth;
  const cy = e.offsetY * canvas.height / canvas.clientHeight;
  // deltaY: pixels (mouse notch ~100, trackpads less), lines or pages.
  const px = e.deltaY * (e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 800 : 1);
  const notches = Math.max(-3, Math.min(3, -px / 100));
  const dpr = window.devicePixelRatio || 1;
  // Canvas px per preview px at the limit: 8 CSS px per analysed-image px.
  const maxScale = MAX_CSS_PX_PER_IMAGE_PX * dpr * view.previewScale;
  view.zoom = zoomAt(view.fit, Math.pow(ZOOM_STEP, notches), cx, cy,
                     view.image.naturalWidth, view.image.naturalHeight,
                     canvas.width, canvas.height, maxScale);
  draw();
}

function onCanvasClick(e) {
  if (!bridge || !view.fit || !view.image) return;
  const canvas = $("view");
  const cx = e.offsetX * canvas.width / canvas.clientWidth;
  const cy = e.offsetY * canvas.height / canvas.clientHeight;
  const x = (cx - view.fit.ox) / view.fit.scale;
  const y = (cy - view.fit.oy) / view.fit.scale;
  if (x < 0 || y < 0 || x >= view.image.naturalWidth || y >= view.image.naturalHeight) return;
  canvas.focus({ preventScroll: true });
  call("click", x, y);
}

// --- inputs ------------------------------------------------------------------
async function loadFile(file) {
  if (!file) return;
  $("file-name").textContent = file.name;
  if (!bridge) { queuedFile = file; logLine(`Will open ${file.name} once the engine is ready.`); return; }
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    pyodide.FS.writeFile(UPLOAD_PATH, bytes);
    render(JSON.parse(loadUpload(bridge, file.name, UPLOAD_PATH)));
  } catch (err) {
    logLine(`Couldn't open ${file.name}: ${errorText(err)}`, "error");
  } finally {
    try { pyodide.FS.unlink(UPLOAD_PATH); } catch (_) { /* never written */ }
  }
}

function commitTarget(quiet) {
  return call("set_target", $("width").value, $("height").value, $("unit").value,
              $("range").value, $("range-unit").value, quiet);
}

// Move the preset menu and sliders to the bridge's values (after a preset or a clamp).
function syncColourControls(st) {
  const select = $("color-preset");
  if (select && st.color_preset) select.value = st.color_preset;
  for (const [key, value] of Object.entries(st.sliders || {})) {
    const s = sliderInputs.get(key);
    if (!s || s.input === document.activeElement) continue;  // don't fight a drag
    s.input.value = value;
    s.value.textContent = s.fmt(value);
  }
}

function buildColourPresets(section) {
  const select = document.createElement("select");
  select.id = "color-preset";
  select.setAttribute("aria-label", "Dot colour preset");
  for (const p of JSON.parse(bridge.color_presets())) {
    const opt = document.createElement("option");
    opt.value = p.key;
    opt.textContent = p.label;
    select.appendChild(opt);
  }
  select.addEventListener("change", () => call("set_color_preset", select.value));
  section.appendChild(select);
}

function buildSliders() {
  const root = $("sliders");
  root.textContent = "";
  const groups = new Map();
  for (const s of JSON.parse(bridge.sliders())) {
    if (!groups.has(s.group)) {
      const section = document.createElement("section");
      section.className = "slider-group";
      const h = document.createElement("h2");
      h.textContent = s.group;
      section.appendChild(h);
      if (s.group === "Dot colour") buildColourPresets(section);
      root.appendChild(section);
      groups.set(s.group, section);
    }
    const fmt = (v) => (s.step >= 1 ? Number(v).toFixed(0) : Number(v).toFixed(2));
    const wrap = document.createElement("div");
    wrap.className = "slider";
    const head = document.createElement("div");
    head.className = "slider-head";
    const label = document.createElement("label");
    label.textContent = s.label;
    label.htmlFor = "slider-" + s.key;
    const value = document.createElement("span");
    value.className = "muted";
    value.textContent = fmt(s.value);
    head.append(label, value);
    const input = document.createElement("input");
    input.type = "range";
    input.id = "slider-" + s.key;
    input.min = s.min;
    input.max = s.max;
    input.step = s.step;
    input.value = s.value;
    let timer = null;
    input.addEventListener("input", () => {
      value.textContent = fmt(input.value);
      clearTimeout(timer);
      timer = setTimeout(() => call("set_slider", s.key, Number(input.value)), SLIDER_DEBOUNCE_MS);
    });
    sliderInputs.set(s.key, { input, value, fmt });
    wrap.append(head, input);
    groups.get(s.group).appendChild(wrap);
  }
}

function download(kind) {
  if (!bridge) return;
  let out;
  try {
    out = JSON.parse(bridge.export(kind));
  } catch (err) {
    logLine(`Couldn't create the download: ${errorText(err)}`, "error");
    return;
  }
  for (const [text, level] of out.logs || []) logLine(text, level);
  if (!out.ok) return;
  const raw = atob(out.base64);
  const bytes = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
  const url = URL.createObjectURL(new Blob([bytes], { type: out.mime }));
  const a = document.createElement("a");
  a.href = url;
  a.download = out.filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  logLine(`Downloaded ${out.filename}`);
}

// Space/Ctrl+Z keep their normal meaning in form controls (typing, toggling, pressing).
function isTyping(el) {
  return !!el && ["INPUT", "SELECT", "TEXTAREA", "BUTTON"].includes(el.tagName);
}

function wireEvents() {
  $("file").addEventListener("change", (e) => {
    loadFile(e.target.files[0]);
    e.target.value = "";  // choosing the same file again still fires change
  });
  $("view").tabIndex = 0;
  $("view").addEventListener("click", onCanvasClick);
  $("view").addEventListener("wheel", onCanvasWheel, { passive: false });
  for (const id of ["width", "height", "range"]) {
    const el = $(id);
    el.addEventListener("change", () => commitTarget(true));
    el.addEventListener("keydown", (e) => { if (e.key === "Enter") commitTarget(false); });
  }
  for (const id of ["unit", "range-unit"]) $(id).addEventListener("change", () => commitTarget(true));
  $("inches").addEventListener("change", (e) => call("set_inches", e.target.checked));
  $("undo").addEventListener("click", () => call("undo"));
  $("run").addEventListener("click", () => {
    if (busy) return;
    busy = true;
    $("run").disabled = true;
    // Let the button repaint before the (synchronous) Python step runs.
    setTimeout(() => {
      try {
        commitTarget(true);
        if (!call("run_next")) $("run").disabled = false;
      } finally {
        busy = false;
      }
    }, 0);
  });
  $("save").addEventListener("click", () => download("record"));
  $("csv").addEventListener("click", () => download("csv"));
  $("overlay").addEventListener("click", () => download("overlay"));
  document.addEventListener("keydown", (e) => {
    const isUndo = (e.key === " " && !e.ctrlKey && !e.metaKey) ||
                   (e.key.toLowerCase() === "z" && (e.ctrlKey || e.metaKey) && !e.shiftKey);
    if (!isUndo || isTyping(document.activeElement)) return;
    e.preventDefault();
    call("undo");
  });
  if (typeof ResizeObserver === "function") {
    new ResizeObserver(() => draw()).observe($("view"));
  } else {
    window.addEventListener("resize", draw);
  }
}

// --- boot --------------------------------------------------------------------
async function boot() {
  const loading = $("loading");
  try {
    wireEvents();  // inside try: a failure here shows the error panel too
    if (typeof loadPyodide !== "function") {
      throw new Error("the Pyodide script did not load");
    }
    pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
    await pyodide.loadPackage(["numpy", "opencv-python"]);
    const resp = await fetch("shotplot.zip");
    if (!resp.ok) throw new Error("shotplot.zip: HTTP " + resp.status);
    pyodide.unpackArchive(await resp.arrayBuffer(), "zip");
    const versions = pyodide.runPython(
      "import sys, numpy, cv2, shotplot\n" +
      "f'Python {sys.version_info.major}.{sys.version_info.minor}, NumPy {numpy.__version__}, OpenCV {cv2.__version__}'"
    );
    bridge = pyodide.runPython("from shotplot.gui.bridge import WebBridge\nWebBridge()");
    loadUpload = pyodide.runPython(
      "def _load_upload(bridge, name, path):\n" +
      "    with open(path, 'rb') as f:\n" +
      "        return bridge.load_image(name, f.read())\n" +
      "_load_upload"
    );
    buildSliders();
    render(JSON.parse(bridge.undo()));  // initial state: preset menu, instruction
    for (const el of document.querySelectorAll("[data-needs-engine]")) el.disabled = false;
    loading.hidden = true;
    logLine("Ready: " + versions);
    if (queuedFile) { const f = queuedFile; queuedFile = null; await loadFile(f); }
  } catch (err) {
    loading.classList.add("error");
    loading.textContent = "Couldn't start the analysis engine: " +
      errorText(err) + ". Check your connection and reload.";
  }
}

boot();
