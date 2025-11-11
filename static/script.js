/* ======================================================================
   DriftSense — Dashboard Script (Final Synced Build)
   Fully working version with:
   - Dashboard
   - Autoencoder Drift Detection
   - History (no duplicates)
   - Popup modal
   - Loader & Toasts
   - Sidebar Navigation
   ====================================================================== */

let chart = null;
let histChart = null;
let popupChart = null;
let lastResults = null;

// Load local history or initialize empty
let history = JSON.parse(localStorage.getItem("drift_history") || "[]");

// ------------------------------ DOM Elements ------------------------------
const fileInput = document.getElementById("file-input");
const analyzeBtn = document.getElementById("analyze-btn");
const resultsArea = document.getElementById("results-area");
const loadingOverlay = document.getElementById("loading-overlay");
const histSection = document.getElementById("hist-section");
const histBtn = document.getElementById("hist-btn");
const historyList = document.getElementById("history-list");
const toastEl = document.getElementById("toast");
const popupModal = document.getElementById("popup-chart-modal");
const popupCloseBtn = document.getElementById("popup-close-btn");
const popupMeta = document.getElementById("popup-meta");
const binsInput = document.getElementById("bins");

// --------------------------- Initialization Flow ---------------------------
loadLocalHistoryUI();
syncServerHistoryIntoUI();

// --------------------------- History Handling ---------------------------
function loadLocalHistoryUI() {
  if (!historyList) return;
  historyList.innerHTML = "";
  history.forEach((item, idx) => {
    const li = document.createElement("li");
    const tag = item.history_id ? "server" : "local";
    li.innerHTML = `
      <strong>${escapeHtml(item.fileName || "unnamed")}</strong>
      <span style="opacity:.7">(${(item.format || "").toUpperCase() || "?"}, ${tag})</span>
    `;
    li.title = item.savedAt ? `Saved: ${new Date(item.savedAt).toLocaleString()}` : "";
    li.onclick = () => handleHistoryItemClick(idx);
    historyList.appendChild(li);
  });
}

async function syncServerHistoryIntoUI() {
  try {
    const res = await fetch("/history");
    if (!res.ok) throw new Error("Failed to fetch history");
    const body = await res.json();
    const items = Array.isArray(body.items) ? body.items : [];

    // Avoid duplicates
    const seen = new Set(history.map(h => h.history_id).filter(Boolean));
    const merged = [...history];

    for (const it of items) {
      if (!it.id || seen.has(it.id)) continue;
      merged.unshift({
        fileName: it.filename || "uploaded.txt",
        format: it.detected_format || "?",
        history_id: it.id,
        savedAt: it.ts_iso || new Date().toISOString()
      });
      seen.add(it.id);
    }

    history = merged.slice(0, 20);
    localStorage.setItem("drift_history", JSON.stringify(history));
    loadLocalHistoryUI();
  } catch (err) {
    console.warn("Server history fetch failed:", err);
  }
}

async function handleHistoryItemClick(index) {
  const entry = history[index];
  if (!entry) return;

  if (entry.results) {
    lastResults = entry.results;
    renderResults(entry.results);
    showToast(`Loaded (local): ${entry.fileName}`);
    return;
  }

  if (entry.history_id) {
    try {
      showLoader(true);
      const res = await fetch(`/history/${encodeURIComponent(entry.history_id)}`);
      showLoader(false);
      if (!res.ok) throw new Error("Server history not found");

      const data = await res.json();
      entry.results = data;
      localStorage.setItem("drift_history", JSON.stringify(history));
      lastResults = data;
      renderResults(data);
      showToast(`Loaded (server): ${entry.fileName}`);
    } catch (err) {
      showLoader(false);
      showToast("Unable to load from server history.", true);
      console.error(err);
    }
    return;
  }

  showToast("No data available for this history entry.", true);
}

// ----------------------------- Analyze Flow ----------------------------------
analyzeBtn.onclick = async () => {
  if (!fileInput.files.length) return showToast("Please upload a file first!");
  const file = fileInput.files[0];

  try {
    const fileContent = await file.text();
    showLoader(true);

    const res = await fetch("/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ content: fileContent, filename: file.name })
    });

    showLoader(false);
    const data = await res.json();

    if (!res.ok || data.error) {
      const msg = data && data.error ? data.error : "Analysis failed.";
      showToast(msg, true);
      return;
    }

    lastResults = data;
    renderResults(data);

    // Avoid duplicate dataset entries
    if (!history.some(h => h.fileName === file.name)) {
      history.unshift({
        fileName: file.name,
        format: data.detected_format || "?",
        history_id: data.history_id || null,
        savedAt: new Date().toISOString(),
        results: data
      });
    }

    history = history.slice(0, 20);
    localStorage.setItem("drift_history", JSON.stringify(history));
    loadLocalHistoryUI();

    showToast("Analysis complete ✅");
  } catch (err) {
    showLoader(false);
    console.error(err);
    showToast("Error analyzing file.", true);
  }
};

// --------------------------- Results Rendering -------------------------------
function renderResults(data) {
  if (!data) return;
  text("#results-format", (data.detected_format || "").toUpperCase());
  text("#results-traces", data.total_traces);
  text("#results-dp", data.drift_points ? data.drift_points.length : 0);
  text("#ds-threshold", toFixedSafe(data.threshold, 5));
  text("#ds-mode", data.threshold_mode || "—");
  text("#ds-engine", data.engine || "—");
  text("#ds-max", toFixedSafe(data.max_error, 6));
  text("#ds-mean", toFixedSafe(data.mean_error, 6));
  text("#ds-std", toFixedSafe(data.std_error, 6));

  renderIndices(Array.isArray(data.drift_points) ? data.drift_points : []);
  drawReconstructionChart(Array.isArray(data.errors) ? data.errors : [], data.threshold);
  resultsArea.classList.remove("hidden");
  if (!histSection.classList.contains("hidden")) drawHistogram(data);
}

// ----------------------------- Indices Rendering -----------------------------
function renderIndices(indices) {
  const moreBtn = document.getElementById("indices-more-btn");
  const container = document.getElementById("indices-text");
  if (!container || !moreBtn) return;

  if (!indices || indices.length === 0) {
    container.textContent = "—";
    moreBtn.classList.add("hidden");
    container.dataset.expanded = "false";
    return;
  }

  function makeIndexTag(i) {
    const span = document.createElement("span");
    span.className = "idx-tag";
    span.textContent = String(i);
    span.title = `Click to view local errors around index ${i}`;
    span.onclick = ev => {
      ev.stopPropagation();
      openPopupForIndex(i);
    };
    return span;
  }

  container.innerHTML = "";
  const showCount = container.dataset.expanded === "true" ? indices.length : Math.min(40, indices.length);
  for (let i = 0; i < showCount; i++) {
    if (i > 0) container.append(", ");
    container.appendChild(makeIndexTag(indices[i]));
  }

  if (indices.length > 40) {
    moreBtn.classList.remove("hidden");
    moreBtn.textContent = container.dataset.expanded === "true" ? "Show Less" : "Show More";
    moreBtn.onclick = () => {
      container.dataset.expanded = container.dataset.expanded === "true" ? "false" : "true";
      renderIndices(indices);
    };
  } else {
    moreBtn.classList.add("hidden");
  }
}

// ----------------------------- Charts ---------------------------------------
function drawReconstructionChart(errors, threshold) {
  const ctx = document.getElementById("recon-chart");
  if (!ctx) return;
  if (chart) chart.destroy();

  chart = new Chart(ctx, {
    type: "line",
    data: {
      labels: errors.map((_, i) => i),
      datasets: [
        {
          label: "Reconstruction Error",
          data: errors,
          borderColor: "#2d77ff",
          borderWidth: 2,
          pointRadius: 1,
          tension: 0.25,
        },
        {
          label: "Threshold",
          data: errors.map(() => threshold),
          borderColor: "#ff5252",
          borderDash: [6, 4],
          borderWidth: 2,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      animation: { duration: 400 },
      plugins: {
        legend: { labels: { color: "#e7ecf5" } },
      },
      scales: {
        x: { ticks: { color: "#9aa6b8" } },
        y: { ticks: { color: "#9aa6b8" } },
      },
    },
  });
}

histBtn.onclick = () => {
  histSection.classList.toggle("hidden");
  if (!histSection.classList.contains("hidden") && lastResults) drawHistogram(lastResults);
};

function drawHistogram(data) {
  const ctx = document.getElementById("hist-chart");
  if (!ctx) return;
  if (histChart) histChart.destroy();

  const errors = Array.isArray(data.errors) ? data.errors : [];
  const B = clampInt(parseInt(binsInput.value, 10) || 10, 5, 50);
  const { edges, freq } = computeHistogram(errors, B);
  const labels = binsToMidpointLabels(edges);

  histChart = new Chart(ctx, {
    type: "bar",
    data: { labels, datasets: [{ label: "Frequency", data: freq, backgroundColor: "rgba(45,119,255,0.6)" }] },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: "#e7ecf5" } } },
      scales: {
        x: { ticks: { color: "#9aa6b8" } },
        y: { ticks: { color: "#9aa6b8" } },
      },
    },
  });
}

// ------------------------- Popup mini-graph behavior -------------------------
function openPopupForIndex(idx) {
  if (!lastResults || !Array.isArray(lastResults.errors)) return;
  const errors = lastResults.errors;
  const threshold = lastResults.threshold;
  const windowRadius = 10;
  const start = Math.max(0, idx - windowRadius);
  const end = Math.min(errors.length - 1, idx + windowRadius);

  popupModal.classList.remove("hidden");
  popupModal.setAttribute("aria-hidden", "false");

  popupMeta.textContent = `Index ${idx} (window ${start}–${end}) • Threshold: ${toFixedSafe(threshold, 6)}`;

  const ctx = document.getElementById("popup-chart");
  if (!ctx) return;
  if (popupChart) popupChart.destroy();

  const labels = [];
  const slice = [];
  for (let i = start; i <= end; i++) {
    labels.push(i);
    slice.push(errors[i]);
  }

  popupChart = new Chart(ctx, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Local Error", data: slice, borderColor: "#2d77ff", borderWidth: 2, pointRadius: 3 },
        { label: "Threshold", data: labels.map(() => threshold), borderColor: "#ff5252", borderDash: [6, 4], borderWidth: 2, pointRadius: 0 },
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { labels: { color: "#e7ecf5" } } },
    },
  });
}

popupCloseBtn.onclick = () => {
  popupModal.classList.add("hidden");
  popupModal.setAttribute("aria-hidden", "true");
  if (popupChart) { popupChart.destroy(); popupChart = null; }
};

popupModal.onclick = ev => { if (ev.target === popupModal) popupCloseBtn.click(); };

// ------------------------------ Utilities -------------------------------
function computeHistogram(values, bins) {
  const v = (values || []).filter(Number.isFinite);
  if (v.length === 0) return { edges: [], freq: [] };
  const min = Math.min(...v), max = Math.max(...v);
  if (min === max) return { edges: [min, max + 1e-9], freq: [v.length] };
  const step = (max - min) / bins;
  const edges = new Array(bins + 1).fill(0).map((_, i) => min + i * step);
  const freq = new Array(bins).fill(0);
  for (const x of v) {
    let idx = Math.floor((x - min) / step);
    if (idx >= bins) idx = bins - 1;
    freq[idx]++;
  }
  return { edges, freq };
}

function binsToMidpointLabels(edges) {
  if (!edges || edges.length < 2) return [];
  const labels = [];
  for (let i = 0; i < edges.length - 1; i++)
    labels.push(`${toFixedSafe(edges[i], 3)}–${toFixedSafe(edges[i + 1], 3)}`);
  return labels;
}

function showLoader(state) { loadingOverlay.classList.toggle("hidden", !state); }
function showToast(msg, error = false) {
  toastEl.textContent = msg;
  toastEl.style.borderColor = error ? "var(--danger)" : "var(--accent)";
  toastEl.classList.add("show");
  setTimeout(() => toastEl.classList.remove("show"), 2500);
}
function text(sel, val) { const el = document.querySelector(sel); if (el) el.textContent = (val == null ? "—" : val); }
function toFixedSafe(x, n) { return (isFinite(x) ? Number(x).toFixed(n) : "—"); }
function clampInt(v, lo, hi) { v = Math.round(v); return Math.min(Math.max(v, lo), hi); }
function escapeHtml(s) { return String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#039;"); }

// ---------------- Sidebar Navigation ----------------
const navItems = [
  { id: "nav-dashboard", section: "dashboard-section" },
  { id: "nav-howto", section: "howto-section" },
  { id: "nav-sample", section: "sample-section" },
  { id: "nav-team", section: "team-section" },
  { id: "nav-version", section: "version-section" }
];

navItems.forEach(item => {
  const el = document.getElementById(item.id);
  if (!el) return;
  el.onclick = () => {
    navItems.forEach(n => {
      document.getElementById(n.id)?.classList.remove("active");
      document.getElementById(n.section)?.classList.add("hidden");
    });
    el.classList.add("active");
    document.getElementById(item.section)?.classList.remove("hidden");
    window.scrollTo({ top: 0, behavior: "smooth" });
  };
});
