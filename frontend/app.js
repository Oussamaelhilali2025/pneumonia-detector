/**
 * app.js — Logique frontend pour Pneumonia Detector
 * Gère : drag & drop, appels API, affichage résultats, Grad-CAM, rapport NLP
 */

// ── Configuration ──────────────────────────────────────────────────────────
const API_BASE = "http://127.0.0.1:8000";

// ── État global ────────────────────────────────────────────────────────────
let state = {
  selectedFile : null,
  predictionId : null,
  lastResult   : null,
  lastReport   : null,
  history      : JSON.parse(localStorage.getItem("predictions_history") || "[]"),
};

// ══════════════════════════════════════════════════════════════════════════
// 1. INITIALISATION
// ══════════════════════════════════════════════════════════════════════════

document.addEventListener("DOMContentLoaded", () => {
  checkApiStatus();
  renderHistory();
  setInterval(checkApiStatus, 30_000);
});

async function checkApiStatus() {
  const el = document.getElementById("api-status");
  try {
    const res = await fetch(`${API_BASE}/health`, {
      signal: AbortSignal.timeout(5000),
    });
    if (res.ok) {
      el.innerHTML = `<span class="w-2 h-2 rounded-full bg-green-400"></span> API connectée`;
      el.className = el.className.replace("bg-slate-700", "bg-green-900/40");
    } else throw new Error();
  } catch {
    el.innerHTML = `<span class="w-2 h-2 rounded-full bg-red-400"></span> API hors ligne`;
    el.className = el.className.replace("bg-green-900/40", "bg-slate-700");
  }
}

// ══════════════════════════════════════════════════════════════════════════
// 2. DRAG & DROP / FILE INPUT
// ══════════════════════════════════════════════════════════════════════════

function handleDragOver(e) {
  e.preventDefault();
  e.stopPropagation();
  document.getElementById("dropzone").classList.add("border-blue-500", "bg-blue-500/10");
}

function handleDragLeave(e) {
  e.preventDefault();
  document.getElementById("dropzone").classList.remove("border-blue-500", "bg-blue-500/10");
}

function handleDrop(e) {
  e.preventDefault();
  handleDragLeave(e);
  const file = e.dataTransfer.files[0];
  if (file) processFile(file);
}

function handleFileSelect(e) {
  const file = e.target.files[0];
  if (file) processFile(file);
}

function processFile(file) {
  if (!["image/jpeg", "image/jpg", "image/png"].includes(file.type)) {
    showToast("❌ Format invalide. Utilisez JPEG ou PNG.", "error");
    return;
  }
  if (file.size > 10 * 1024 * 1024) {
    showToast("❌ Fichier trop volumineux (max 10 MB).", "error");
    return;
  }

  state.selectedFile = file;

  const reader = new FileReader();
  reader.onload = (e) => {
    document.getElementById("dropzone-content").classList.add("hidden");
    document.getElementById("image-preview").classList.remove("hidden");
    document.getElementById("preview-img").src = e.target.result;
    document.getElementById("preview-name").textContent =
      `${file.name} (${(file.size / 1024).toFixed(0)} KB)`;

    const btn = document.getElementById("btn-analyze");
    btn.disabled = false;
    btn.classList.remove("disabled:bg-slate-700");
    btn.classList.add("animate-pulse-once");

    resetResults();
  };
  reader.readAsDataURL(file);

  showToast(`✅ Image chargée : ${file.name}`, "success");
}

// ══════════════════════════════════════════════════════════════════════════
// 3. ANALYSE — POST /predict
// ══════════════════════════════════════════════════════════════════════════

async function analyzeImage() {
  if (!state.selectedFile) return;

  const selectedModel = document.querySelector('input[name="model"]:checked').value;

  setLoading(true, "Analyse de la radiographie…");
  hideSection("gradcam-section");
  hideSection("report-section");

  try {
    const formData = new FormData();
    formData.append("file", state.selectedFile);

    const res = await fetch(
      `${API_BASE}/predict/?model=${encodeURIComponent(selectedModel)}`,
      {
        method: "POST",
        body: formData,
      }
    );

    if (!res.ok) {
      const err = await res.json();
      throw new Error(err.detail || `Erreur HTTP ${res.status}`);
    }

    const data = await res.json();
    state.predictionId = data.prediction_id;
    state.lastResult   = data;

    displayResults(data);
    addToHistory(data);
    showToast(`✅ Analyse terminée — ${data.label}`, "success");

  } catch (err) {
    showToast(`❌ ${err.message}`, "error");
    console.error("Predict error:", err);
  } finally {
    setLoading(false);
  }
}

function displayResults(data) {
  document.getElementById("results-empty").classList.add("hidden");
  document.getElementById("results-content").classList.remove("hidden");

  const badge = document.getElementById("result-badge");
  if (data.label === "PNEUMONIA") {
    badge.textContent = "🔴 PNEUMONIE";
    badge.style.cssText = "background:#7f1d1d;color:#fca5a5;border:1px solid #b91c1c;";
  } else {
    badge.textContent = "🟢 NORMAL";
    badge.style.cssText = "background:#14532d;color:#86efac;border:1px solid #16a34a;";
  }

  const conf = data.confidence;
  document.getElementById("result-confidence").textContent = `${conf.toFixed(1)}%`;
  const bar = document.getElementById("confidence-bar");
  bar.style.width = "0%";
  bar.style.background = conf >= 80
    ? "linear-gradient(90deg,#16a34a,#4ade80)"
    : conf >= 60
      ? "linear-gradient(90deg,#ca8a04,#fbbf24)"
      : "linear-gradient(90deg,#dc2626,#f87171)";
  setTimeout(() => { bar.style.width = `${conf}%`; }, 100);

  const riskColors = { LOW: "text-green-400", MODERATE: "text-yellow-400", HIGH: "text-red-400" };
  const riskEl = document.getElementById("result-risk");
  riskEl.textContent = { LOW: "🟢 Faible", MODERATE: "🟡 Modéré", HIGH: "🔴 Élevé" }[data.risk_level];
  riskEl.className = `font-semibold text-sm ${riskColors[data.risk_level] || "text-slate-400"}`;

  document.getElementById("result-model").textContent    = data.model_used;
  document.getElementById("result-filename").textContent = data.filename;
}

// ══════════════════════════════════════════════════════════════════════════
// 4. GRAD-CAM — GET /explain/{id}
// ══════════════════════════════════════════════════════════════════════════

async function loadGradCAM() {
  if (!state.predictionId) return;

  showSection("gradcam-section");
  document.getElementById("gradcam-loading").classList.remove("hidden");
  document.getElementById("gradcam-content").classList.add("hidden");

  try {
    const res = await fetch(`${API_BASE}/explain/${state.predictionId}`);
    if (!res.ok) throw new Error(`Erreur HTTP ${res.status}`);
    const data = await res.json();

    const b64Src     = `data:image/png;base64,${data.heatmap_b64}`;
    const previewSrc = document.getElementById("preview-img").src;

    document.getElementById("original-display").src   = previewSrc;
    document.getElementById("heatmap-display").src    = b64Src;
    document.getElementById("overlay-display").src    = b64Src;
    document.getElementById("conv-layer").textContent = data.last_conv_layer || "auto";

    document.getElementById("gradcam-loading").classList.add("hidden");
    document.getElementById("gradcam-content").classList.remove("hidden");
    showToast("🔥 Grad-CAM généré", "success");

  } catch (err) {
    document.getElementById("gradcam-loading").classList.add("hidden");
    showToast(`❌ Grad-CAM : ${err.message}`, "error");
  }
}

// ══════════════════════════════════════════════════════════════════════════
// 5. RAPPORT NLP — GET /report/{id}
// ══════════════════════════════════════════════════════════════════════════

async function loadReport() {
  if (!state.predictionId) return;

  showSection("report-section");
  document.getElementById("report-loading").classList.remove("hidden");
  document.getElementById("report-content").classList.add("hidden");

  const name = document.getElementById("patient-name").value.trim();
  const age  = document.getElementById("patient-age").value.trim();
  const sex  = document.getElementById("patient-sex").value;

  const params = new URLSearchParams();
  if (name) params.append("patient_name", name);
  if (age)  params.append("patient_age",  age);
  if (sex)  params.append("patient_sex",  sex);

  try {
    const res = await fetch(
      `${API_BASE}/report/${state.predictionId}?${params.toString()}`
    );
    if (!res.ok) throw new Error(`Erreur HTTP ${res.status}`);
    const data = await res.json();

    document.getElementById("report-title").textContent = data.report.title;
    document.getElementById("report-date").textContent  =
      `Généré le ${new Date(data.generated_at).toLocaleString("fr-FR")}`;
    document.getElementById("report-finding").textContent        = data.report.finding;
    document.getElementById("report-impression").textContent     = data.report.impression;
    document.getElementById("report-recommendation").textContent = data.report.recommendation;

    const urgBadge = document.getElementById("report-urgency-badge");
    urgBadge.textContent = data.report.urgency;
    urgBadge.style.cssText = data.report.urgency_color === "red"
      ? "background:#7f1d1d;color:#fca5a5;border:1px solid #b91c1c"
      : "background:#14532d;color:#86efac;border:1px solid #16a34a";

    state.lastReport = data;

    document.getElementById("report-loading").classList.add("hidden");
    document.getElementById("report-content").classList.remove("hidden");
    showToast("📝 Rapport généré", "success");

  } catch (err) {
    document.getElementById("report-loading").classList.add("hidden");
    showToast(`❌ Rapport : ${err.message}`, "error");
  }
}

function exportReport() {
  if (!state.lastReport) return;
  const r = state.lastReport;
  const text = [
    "═".repeat(60),
    "   RAPPORT DE RADIOLOGIE — IA ASSISTÉE",
    "═".repeat(60),
    "",
    `Patient   : ${r.patient.name} | ${r.patient.age} | ${r.patient.sex}`,
    `Date      : ${new Date(r.generated_at).toLocaleString("fr-FR")}`,
    `Modèle    : ${r.ai_analysis.model_used}`,
    `Diagnostic: ${r.ai_analysis.label} (${r.ai_analysis.confidence_pct}%)`,
    `Statut    : ${r.report.urgency}`,
    "",
    "FINDINGS",
    r.report.finding,
    "",
    "IMPRESSION",
    r.report.impression,
    "",
    "RECOMMANDATIONS",
    r.report.recommendation,
    "",
    "─".repeat(60),
    r.disclaimer,
  ].join("\n");

  const blob = new Blob([text], { type: "text/plain;charset=utf-8" });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement("a");
  a.href = url;
  a.download = `rapport_pneumonie_${Date.now()}.txt`;
  a.click();
  URL.revokeObjectURL(url);
  showToast("⬇️ Rapport exporté", "success");
}

// ══════════════════════════════════════════════════════════════════════════
// 6. HISTORIQUE
// ══════════════════════════════════════════════════════════════════════════

function addToHistory(data) {
  state.history.unshift({
    id        : data.prediction_id.slice(0, 8),
    label     : data.label,
    confidence: data.confidence,
    filename  : data.filename,
    timestamp : new Date().toLocaleTimeString("fr-FR"),
  });
  state.history = state.history.slice(0, 10);
  localStorage.setItem("predictions_history", JSON.stringify(state.history));
  renderHistory();
  showSection("history-section");
}

function renderHistory() {
  const list = document.getElementById("history-list");
  if (!state.history.length) return;

  list.innerHTML = state.history.map(h => `
    <div class="flex items-center justify-between bg-slate-800/50 border border-slate-700
                rounded-xl px-4 py-2.5 text-sm">
      <div class="flex items-center gap-3">
        <span class="${h.label === "PNEUMONIA" ? "text-red-400" : "text-green-400"} font-bold">
          ${h.label === "PNEUMONIA" ? "🔴" : "🟢"}
        </span>
        <span class="text-slate-300 truncate max-w-[160px]">${h.filename}</span>
      </div>
      <div class="flex items-center gap-4 text-xs text-slate-500">
        <span>${h.confidence.toFixed(1)}%</span>
        <span>${h.timestamp}</span>
      </div>
    </div>
  `).join("");
}

function clearHistory() {
  state.history = [];
  localStorage.removeItem("predictions_history");
  document.getElementById("history-list").innerHTML = "";
  hideSection("history-section");
}

// ══════════════════════════════════════════════════════════════════════════
// 7. UTILITAIRES UI
// ══════════════════════════════════════════════════════════════════════════

function setLoading(active, msg = "Chargement…") {
  const overlay = document.getElementById("upload-loading");
  const btn     = document.getElementById("btn-analyze");
  document.getElementById("loading-msg").textContent = msg;
  overlay.classList.toggle("hidden", !active);
  btn.disabled = active;
}

function resetResults() {
  document.getElementById("results-empty").classList.remove("hidden");
  document.getElementById("results-content").classList.add("hidden");
  state.predictionId = null;
  state.lastResult   = null;
}

function showSection(id) {
  document.getElementById(id).classList.remove("hidden");
  document.getElementById(id).scrollIntoView({ behavior: "smooth", block: "start" });
}

function hideSection(id) {
  document.getElementById(id).classList.add("hidden");
}

function showToast(message, type = "info") {
  const colors = {
    success: "bg-green-800 border-green-600 text-green-200",
    error  : "bg-red-900 border-red-600 text-red-200",
    info   : "bg-slate-700 border-slate-500 text-slate-200",
  };

  const toast = document.createElement("div");
  toast.className = `fixed bottom-6 right-6 z-50 px-5 py-3 rounded-xl border
                     text-sm font-medium shadow-xl transition-all duration-300
                     opacity-0 translate-y-4 ${colors[type] || colors.info}`;
  toast.textContent = message;
  document.body.appendChild(toast);

  requestAnimationFrame(() => {
    toast.classList.remove("opacity-0", "translate-y-4");
  });

  setTimeout(() => {
    toast.classList.add("opacity-0", "translate-y-4");
    setTimeout(() => toast.remove(), 300);
  }, 3000);
}