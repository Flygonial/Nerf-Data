"use strict";

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

let pyodide = null;

function logLine(text, level = "info") {
  const el = document.getElementById("console");
  const line = document.createElement("div");
  line.className = "log-" + level;
  line.textContent = text;
  el.appendChild(line);
  el.scrollTop = el.scrollHeight;
}

async function boot() {
  const loading = document.getElementById("loading");
  try {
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
    loading.hidden = true;
    logLine("Ready: " + versions);
  } catch (err) {
    loading.classList.add("error");
    loading.textContent = "Couldn't start the analysis engine: " +
      (err && err.message ? err.message : err) + ". Check your connection and reload.";
  }
}

boot();
