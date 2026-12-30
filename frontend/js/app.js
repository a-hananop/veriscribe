/* VERISCRIBE Generate page logic — strict real API only, zero fake data. */

(function () {
  "use strict";

  const themeToggle = document.getElementById("themeToggle");
  const apiUrlInput = document.getElementById("apiUrlInput");
  const checkApiBtn = document.getElementById("checkApiBtn");
  const apiStatus = document.getElementById("apiStatus");
  const errorBanner = document.getElementById("errorBanner");

  const dropzone = document.getElementById("dropzone");
  const dropPrompt = document.getElementById("dropPrompt");
  const fileInput = document.getElementById("fileInput");
  const previewImg = document.getElementById("previewImg");

  const gateToggle = document.getElementById("gateToggle");
  const gateDesc = document.getElementById("gateDesc");
  const priorField = document.getElementById("priorField");
  const priorReportInput = document.getElementById("priorReportInput");
  const conditionSelect = document.getElementById("conditionSelect");

  const generateBtn = document.getElementById("generateBtn");
  const compareBtn = document.getElementById("compareBtn");
  const copyBtn = document.getElementById("copyBtn");

  const outputCondBadge = document.getElementById("outputCondBadge");
  const ucrBadge = document.getElementById("ucrBadge");
  const latencyBadge = document.getElementById("latencyBadge");
  const fallbackNote = document.getElementById("fallbackNote");
  const captionOutput = document.getElementById("captionOutput");
  const reportOutput = document.getElementById("reportOutput");
  const trimNote = document.getElementById("trimNote");
  const rawOutputDetails = document.getElementById("rawOutputDetails");
  const rawOutputText = document.getElementById("rawOutputText");
  const cmpWordsContainer = document.getElementById("cmpWordsContainer");
  const entityChips = document.getElementById("entityChips");
  const retrievedList = document.getElementById("retrievedList");

  const compareSection = document.getElementById("compareSection");
  const c0UcrBadge = document.getElementById("c0UcrBadge");
  const c5UcrBadge = document.getElementById("c5UcrBadge");
  const c0ReportBox = document.getElementById("c0ReportBox");
  const c5ReportBox = document.getElementById("c5ReportBox");

  let selectedFile = null;
  let lastPlainReport = "";

  // Theme toggle
  if (localStorage.getItem("veriscribe_theme") === "dark") {
    document.documentElement.setAttribute("data-theme", "dark");
  }
  function syncThemeLabel() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    themeToggle.textContent = isDark ? "Light mode" : "Dark mode";
  }
  syncThemeLabel();
  themeToggle.addEventListener("click", () => {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    if (isDark) document.documentElement.removeAttribute("data-theme");
    else document.documentElement.setAttribute("data-theme", "dark");
    localStorage.setItem("veriscribe_theme", isDark ? "light" : "dark");
    syncThemeLabel();
  });

  // Restore saved API URL
  const savedApiUrl = localStorage.getItem("veriscribe_api_url");
  if (savedApiUrl) apiUrlInput.value = savedApiUrl;

  function getApiBase() {
    return apiUrlInput.value.trim().replace(/\/+$/, "");
  }

  function showError(msg) {
    errorBanner.textContent = msg;
    errorBanner.classList.remove("hidden");
  }

  function clearError() {
    errorBanner.textContent = "";
    errorBanner.classList.add("hidden");
  }

  function escapeHtml(text) {
    return String(text || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function highlightReport(text, spans, gate) {
    const raw = String(text || "");
    if (!spans || spans.length === 0) {
      return escapeHtml(raw);
    }
    const sorted = [...spans].sort((a, b) => a.start - b.start);
    let html = "";
    let cursor = 0;
    const cls = gate === 0 ? "cmp-unsupported" : "cmp-allowed";
    const title = gate === 0 ? "Unsupported comparison claim (g=0)" : "Allowed comparison claim (g=1)";
    for (const sp of sorted) {
      if (sp.start < cursor) continue;
      html += escapeHtml(raw.slice(cursor, sp.start));
      html += `<mark class="${cls}" title="${title}">${escapeHtml(raw.slice(sp.start, sp.end))}</mark>`;
      cursor = sp.end;
    }
    html += escapeHtml(raw.slice(cursor));
    return html;
  }

  async function checkApiHealth() {
    const base = getApiBase();
    localStorage.setItem("veriscribe_api_url", base);
    apiStatus.className = "alert alert-info";
    apiStatus.textContent = `Checking ${base}/health …`;
    try {
      const resp = await fetch(`${base}/health`, { method: "GET" });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const loaded = Array.isArray(data.loaded_checkpoints) ? data.loaded_checkpoints : [];
      if (loaded.length > 0) {
        apiStatus.className = "alert alert-ok";
        apiStatus.textContent =
          `API connected (${data.dataset} / ${data.compute_mode} / ${data.decoder_mode}). ` +
          `Loaded real checkpoints: ${loaded.join(", ")}.`;
      } else {
        apiStatus.className = "alert alert-warn";
        apiStatus.textContent =
          `API reachable (${data.dataset} / ${data.compute_mode}), but NO trained checkpoints are loaded yet. ` +
          `Run VERISCRIBE_Backend.ipynb on Colab T4 to train & serve real weights (or view exported Results).`;
      }
    } catch (err) {
      apiStatus.className = "alert alert-warn";
      apiStatus.textContent =
        `Backend API not reachable at ${base} (${err.message}). ` +
        `Start FastAPI locally or paste your Colab tunnel URL above to run live inference.`;
    }
  }

  checkApiBtn.addEventListener("click", checkApiHealth);
  checkApiHealth();

  // Gate toggle
  gateToggle.addEventListener("change", () => {
    const priorGiven = gateToggle.checked;
    if (priorGiven) {
      gateDesc.textContent = "g = 1 — Prior study provided; comparison wording permitted";
      priorField.classList.remove("hidden");
    } else {
      gateDesc.textContent = "g = 0 — Comparison words blocked & flagged unsupported";
      priorField.classList.add("hidden");
    }
  });

  // File drag/drop & selection
  function handleFile(file) {
    clearError();
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      showError("Please upload a valid PNG, JPG, or WEBP chest X-ray image.");
      return;
    }
    selectedFile = file;
    const reader = new FileReader();
    reader.onload = (e) => {
      previewImg.src = e.target.result;
      previewImg.classList.remove("hidden");
      dropPrompt.innerHTML = `<strong>${escapeHtml(file.name)}</strong> <span class="muted">(${Math.round(file.size / 1024)} KB) — click to replace</span>`;
    };
    reader.readAsDataURL(file);
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", () => handleFile(fileInput.files[0]));
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    handleFile(e.dataTransfer.files[0]);
  });

  function setLoading(isLoading) {
    generateBtn.disabled = isLoading;
    compareBtn.disabled = isLoading;
    if (isLoading) {
      generateBtn.innerHTML = `<span class="spinner" aria-hidden="true"></span><span>Generating…</span>`;
    } else {
      generateBtn.innerHTML = `<span>Generate Report</span>`;
    }
  }

  function updateUcrBadge(el, ucrVal, gate) {
    if (gate === 1) {
      el.className = "badge badge-ok";
      el.textContent = "Prior given (g=1)";
      return;
    }
    if (ucrVal === 0) {
      el.className = "badge badge-ok";
      el.textContent = "UCR: 0 (Clean)";
    } else if (ucrVal === 1) {
      el.className = "badge badge-danger";
      el.textContent = "UCR: 1 (Unsupported claim)";
    } else {
      el.className = "badge badge-neutral";
      el.textContent = "UCR: —";
    }
  }

  function escapeRegex(str) {
    return String(str).replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  }

  function highlightByWords(text, words, gate) {
    const raw = String(text || "");
    if (!words || words.length === 0) {
      return escapeHtml(raw);
    }
    const ordered = [...new Set(words.map((w) => String(w).trim()).filter(Boolean))]
      .sort((a, b) => b.length - a.length)
      .map((w) => w.split(/\s+/).map(escapeRegex).join("\\s+"));
    if (ordered.length === 0) return escapeHtml(raw);

    const rx = new RegExp(`(?<!\\w)(?:${ordered.join("|")})(?!\\w)`, "gi");
    const cls = gate === 0 ? "cmp-unsupported" : "cmp-allowed";
    const title = gate === 0 ? "Unsupported comparison claim (g=0)" : "Allowed comparison claim (g=1)";
    let html = "";
    let cursor = 0;
    let m;
    while ((m = rx.exec(raw)) !== null) {
      html += escapeHtml(raw.slice(cursor, m.index));
      html += `<mark class="${cls}" title="${title}">${escapeHtml(m[0])}</mark>`;
      cursor = m.index + m[0].length;
    }
    html += escapeHtml(raw.slice(cursor));
    return html;
  }

  function toSentenceCase(text) {
    const trimmed = String(text || "").trim().replace(/\s+/g, " ");
    if (!trimmed) return "";
    // Capitalize first letter after sentence boundaries
    return trimmed
      .split(/(?<=[.!?])\s+/)
      .map((s) => {
        const clean = s.trim();
        if (!clean) return "";
        return clean.charAt(0).toUpperCase() + clean.slice(1);
      })
      .filter(Boolean)
      .join(" ");
  }

  function splitIntoCleanSentences(text) {
    const cleaned = String(text || "")
      .replace(/(?:\.\s*){2,}/g, ". ")
      .replace(/\s+/g, " ")
      .trim();
    if (!cleaned) return [];
    const parts = cleaned.split(/(?<=[.!?])\s+/);
    const out = [];
    for (const part of parts) {
      const s = part.trim().replace(/^[\s.,;:-]+/, "");
      if (!s || /^[.\s]+$/.test(s)) continue;
      // Capitalize first character cleanly
      out.push(s.charAt(0).toUpperCase() + s.slice(1));
    }
    return out;
  }

  function parseAndFormatReport(rawText) {
    const original = String(rawText || "").trim();
    if (!original) {
      return {
        caption: "No image caption generated.",
        findingsSentences: [],
        impressionSentences: [],
        findingsPlain: "",
        impressionPlain: "",
        wasTrimmed: false,
      };
    }

    // Detect repeated continuation loops (e.g. ". . . . impression: ... impression: ...")
    let working = original.replace(/(?:\.\s*){2,}/g, " ||SPLIT|| ");
    let wasTrimmed = false;

    const firstImpIdx = working.search(/\bimpression\s*:/i);
    const firstFindIdx = working.search(/\bfindings\s*:/i);

    let findingsRaw = "";
    let impressionRaw = "";

    if (firstFindIdx !== -1 && (firstImpIdx === -1 || firstFindIdx < firstImpIdx)) {
      const afterFind = working.slice(firstFindIdx).replace(/^findings\s*:\s*/i, "");
      const nextImp = afterFind.search(/\bimpression\s*:/i);
      const nextFind = afterFind.search(/\bfindings\s*:/i);
      if (nextImp !== -1) {
        findingsRaw = afterFind.slice(0, nextImp);
        const afterImp = afterFind.slice(nextImp).replace(/^impression\s*:\s*/i, "");
        // Cut off before any repeated second impression/findings block or ||SPLIT|| loop
        const repeatMatch = afterImp.search(/\|\|SPLIT\|\||\bimpression\s*:|\bfindings\s*:/i);
        if (repeatMatch !== -1) {
          impressionRaw = afterImp.slice(0, repeatMatch);
          wasTrimmed = true;
        } else {
          impressionRaw = afterImp;
        }
      } else if (nextFind !== -1) {
        findingsRaw = afterFind.slice(0, nextFind);
        wasTrimmed = true;
      } else {
        findingsRaw = afterFind;
      }
    } else if (firstImpIdx !== -1) {
      const afterImp = working.slice(firstImpIdx).replace(/^impression\s*:\s*/i, "");
      const repeatMatch = afterImp.search(/\|\|SPLIT\|\||\bimpression\s*:|\bfindings\s*:/i);
      if (repeatMatch !== -1) {
        impressionRaw = afterImp.slice(0, repeatMatch);
        wasTrimmed = true;
      } else {
        impressionRaw = afterImp;
      }
    } else {
      // Plain unstructured text fallback
      const cut = working.indexOf("||SPLIT||");
      if (cut !== -1) {
        findingsRaw = working.slice(0, cut);
        wasTrimmed = true;
      } else {
        findingsRaw = working;
      }
    }

    // Remove residual delimiter markers
    findingsRaw = findingsRaw.replace(/\|\|SPLIT\|\|/g, " ").trim();
    impressionRaw = impressionRaw.replace(/\|\|SPLIT\|\|/g, " ").trim();

    const dropTruncatedTail = (sentences) => {
      if (sentences.length <= 1) return sentences;
      const last = sentences[sentences.length - 1];
      if (!/[.!?]$/.test(last) && last.split(/\s+/).length <= 8) {
        wasTrimmed = true;
        return sentences.slice(0, -1);
      }
      return sentences;
    };

    const ensurePeriod = (s) => (/[.!?]$/.test(s) ? s : `${s}.`);

    let findingsSentences = dropTruncatedTail(splitIntoCleanSentences(findingsRaw));
    let impressionSentences = dropTruncatedTail(splitIntoCleanSentences(impressionRaw));

    findingsSentences = findingsSentences.map(ensurePeriod);
    impressionSentences = impressionSentences.map(ensurePeriod);

    const findingsPlain = findingsSentences.join(" ");
    const impressionPlain = impressionSentences.join(" ");

    // Build concise Image Caption strictly from the model's real output (zero invented findings or assumed view!)
    let captionCore = impressionSentences[0] || findingsSentences[0] || toSentenceCase(original);
    captionCore = ensurePeriod(captionCore.replace(/\.$/, ""));
    const caption = `Chest X-ray summary: ${captionCore}`;

    return {
      caption,
      findingsSentences,
      impressionSentences,
      findingsPlain,
      impressionPlain,
      wasTrimmed,
    };
  }

  function renderStructuredReportHtml(parsed, foundWords, gate) {
    const fHtml =
      parsed.findingsSentences.length > 1
        ? `<ul>${parsed.findingsSentences
            .map((s) => `<li>${highlightByWords(s, foundWords, gate)}</li>`)
            .join("")}</ul>`
        : parsed.findingsSentences.length === 1
        ? highlightByWords(parsed.findingsSentences[0], foundWords, gate)
        : `<span class="muted">No separate findings section produced.</span>`;

    const iHtml =
      parsed.impressionSentences.length > 0
        ? highlightByWords(parsed.impressionPlain, foundWords, gate)
        : `<span class="muted">No separate impression section produced.</span>`;

    return `
      <div class="structured-report">
        <div class="report-section">
          <div class="report-section-title"><span>Findings</span></div>
          <div class="report-section-body">${fHtml}</div>
        </div>
        <div class="report-section report-section-impression">
          <div class="report-section-title"><span>Impression</span></div>
          <div class="report-section-body">${iHtml}</div>
        </div>
      </div>`;
  }

  function buildCopyText(parsed) {
    const parts = [`IMAGE CAPTION:\n${parsed.caption}`];
    if (parsed.findingsPlain) parts.push(`FINDINGS:\n${parsed.findingsPlain}`);
    if (parsed.impressionPlain) parts.push(`IMPRESSION:\n${parsed.impressionPlain}`);
    return parts.join("\n\n");
  }

  let lastRenderedCondition = null;

  conditionSelect.addEventListener("change", () => {
    if (lastRenderedCondition && lastRenderedCondition !== conditionSelect.value && outputCondBadge) {
      outputCondBadge.className = "badge badge-warn";
      outputCondBadge.textContent = `Showing: ${lastRenderedCondition} (click Generate for ${conditionSelect.value})`;
    }
  });

  function renderSingleResult(data) {
    lastRenderedCondition = data.condition || null;
    if (outputCondBadge) {
      outputCondBadge.className = "badge badge-accent";
    }
    const found = data.comparison_words_found || [];
    const parsed = parseAndFormatReport(data.report);

    lastPlainReport = buildCopyText(parsed);
    copyBtn.disabled = !lastPlainReport;

    // Image caption (derived strictly from real decoder text + real per-image G_pred cues when present)
    const topCues = (data.predicted_entities || [])
      .slice(0, 3)
      .map((e) => `${escapeHtml(e.entity)} (${Number(e.score).toFixed(2)})`);
    const cuesLine =
      topCues.length > 0
        ? `<div class="muted" style="font-size:0.8rem; font-weight:500; margin-top:0.28rem;">Image-specific KG cues (<code>G_pred</code>): ${topCues.join(", ")}</div>`
        : "";
    const isTemplateImpression =
      /^no acute cardiopulmonary abnormality\.?$/i.test(
        (parsed.impressionSentences[0] || "").trim()
      );
    const tinyNote = isTemplateImpression
      ? `<div class="muted" style="font-size:0.74rem; font-weight:400; margin-top:0.22rem; font-style:italic;">Tiny-mode decoder (400 samples, 2 epochs) frequently predicts this common IU X-Ray normal template; full-scale training improves narrative diversity.</div>`
      : "";

    captionOutput.classList.remove("muted");
    captionOutput.innerHTML =
      `<div class="caption-label">Concise Visual Summary (Derived from Output)</div>` +
      `<div>${highlightByWords(parsed.caption, found, data.gate)}</div>` +
      cuesLine +
      tinyNote;

    // Structured Findings + Impression
    reportOutput.className = "";
    reportOutput.innerHTML = renderStructuredReportHtml(parsed, found, data.gate);

    // Honest continuation-loop trim note + verbatim raw toggle
    if (parsed.wasTrimmed) {
      trimNote.classList.remove("hidden");
      trimNote.textContent =
        "Note: Repeated continuation text from tiny-mode decoding was trimmed for readability. Expand below to view the verbatim raw output.";
    } else {
      trimNote.classList.add("hidden");
    }
    rawOutputDetails.classList.remove("hidden");
    rawOutputText.innerHTML = highlightReport(data.report, data.comparison_spans, data.gate);

    if (outputCondBadge) {
      outputCondBadge.textContent = `Model: ${data.condition || "?"} (g=${data.gate})`;
    }
    updateUcrBadge(ucrBadge, data.ucr_for_report, data.gate);
    latencyBadge.textContent = `${data.latency_ms} ms`;

    if (data.decoder_fallback_active) {
      fallbackNote.classList.remove("hidden");
      fallbackNote.textContent =
        `Decoder fallback active: using ${data.decoder_model_id} because gated MedGemma-4B access is not configured.`;
    } else {
      fallbackNote.classList.add("hidden");
    }

    // Comparison words
    cmpWordsContainer.innerHTML = "";
    if (found.length === 0) {
      cmpWordsContainer.innerHTML = `<span class="badge badge-ok">None detected</span>`;
    } else {
      for (const w of found) {
        const badge = document.createElement("span");
        badge.className = data.gate === 0 ? "badge badge-danger" : "badge badge-ok";
        badge.textContent = w;
        cmpWordsContainer.appendChild(badge);
      }
    }

    // Predicted entities
    entityChips.innerHTML = "";
    const ents = data.predicted_entities || [];
    if (ents.length === 0) {
      entityChips.innerHTML = `<span class="muted">No predicted KG entities for condition ${escapeHtml(data.condition)}.</span>`;
    } else {
      for (const ent of ents) {
        const chip = document.createElement("span");
        chip.className = "chip";
        chip.textContent = `${ent.entity} (${Number(ent.score).toFixed(2)})`;
        entityChips.appendChild(chip);
      }
    }

    // Retrieved cases
    retrievedList.innerHTML = "";
    const cases = data.retrieved_cases || [];
    if (cases.length === 0) {
      retrievedList.innerHTML = `<span class="muted">No retrieval memory for condition ${escapeHtml(data.condition)}.</span>`;
    } else {
      for (const rc of cases) {
        const item = document.createElement("div");
        item.className = "case-item";
        item.innerHTML =
          `<div class="meta"><span>Case ${escapeHtml(rc.id)}</span><span>cos = ${Number(rc.similarity).toFixed(4)}</span></div>` +
          `<div>${escapeHtml(rc.snippet)}</div>`;
        retrievedList.appendChild(item);
      }
    }
  }

  function buildFormData(includeCondition) {
    const fd = new FormData();
    fd.append("image", selectedFile);
    fd.append("g", gateToggle.checked ? "1" : "0");
    if (gateToggle.checked && priorReportInput.value.trim()) {
      fd.append("prior_report", priorReportInput.value.trim());
    }
    if (includeCondition) {
      fd.append("condition", conditionSelect.value);
    }
    return fd;
  }

  generateBtn.addEventListener("click", async () => {
    clearError();
    if (!selectedFile) {
      showError("Please upload a frontal chest X-ray image first.");
      return;
    }
    setLoading(true);
    try {
      const resp = await fetch(`${getApiBase()}/generate`, {
        method: "POST",
        body: buildFormData(true),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      renderSingleResult(data);
    } catch (err) {
      showError(`Generation failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  });

  compareBtn.addEventListener("click", async () => {
    clearError();
    if (!selectedFile) {
      showError("Please upload a frontal chest X-ray image first.");
      return;
    }
    setLoading(true);
    try {
      const resp = await fetch(`${getApiBase()}/compare`, {
        method: "POST",
        body: buildFormData(false),
      });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || data.error || `HTTP ${resp.status}`);
      }
      renderSingleResult(data.veriscribe_C5);
      compareSection.classList.remove("hidden");

      const renderCompareColumn = (boxEl, res) => {
        const parsed = parseAndFormatReport(res.report);
        const words = res.comparison_words_found || [];
        boxEl.innerHTML =
          `<div class="caption-box" style="margin-bottom:0.6rem; font-size:0.88rem;">` +
          `<div class="caption-label">Image Caption</div>` +
          `<div>${highlightByWords(parsed.caption, words, data.gate)}</div>` +
          `</div>` +
          renderStructuredReportHtml(parsed, words, data.gate) +
          `<details class="raw-details"><summary>View raw output</summary>` +
          `<div class="raw-pre">${highlightReport(res.report, res.comparison_spans, data.gate)}</div>` +
          `</details>`;
      };

      renderCompareColumn(c0ReportBox, data.baseline_C0);
      renderCompareColumn(c5ReportBox, data.veriscribe_C5);
      updateUcrBadge(c0UcrBadge, data.baseline_C0.ucr_for_report, data.gate);
      updateUcrBadge(c5UcrBadge, data.veriscribe_C5.ucr_for_report, data.gate);
    } catch (err) {
      showError(`Side-by-side comparison failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  });

  copyBtn.addEventListener("click", async () => {
    if (!lastPlainReport) return;
    try {
      await navigator.clipboard.writeText(lastPlainReport);
      const old = copyBtn.textContent;
      copyBtn.textContent = "Copied!";
      setTimeout(() => { copyBtn.textContent = old; }, 1400);
    } catch {
      showError("Could not copy automatically — select the text and press Ctrl+C.");
    }
  });
})();
