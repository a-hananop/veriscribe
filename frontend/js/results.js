/* VERISCRIBE Results Dashboard — reads strictly real results/*.json (zero fake data). */

(function () {
  "use strict";

  const themeToggle = document.getElementById("themeToggle");
  const resultsApiUrl = document.getElementById("resultsApiUrl");
  const reloadResultsBtn = document.getElementById("reloadResultsBtn");
  const sourceBadge = document.getElementById("sourceBadge");
  const emptyMeasuredBanner = document.getElementById("emptyMeasuredBanner");

  const verdictCard = document.getElementById("verdictCard");
  const validityBadge = document.getElementById("validityBadge");
  const verdictText = document.getElementById("verdictText");
  const metaSummary = document.getElementById("metaSummary");

  const chartsSection = document.getElementById("chartsSection");
  const hypothesesSection = document.getElementById("hypothesesSection");
  const hypothesesGrid = document.getElementById("hypothesesGrid");
  const ablationSection = document.getElementById("ablationSection");
  const ablationBody = document.getElementById("ablationBody");

  const compValidityBadge = document.getElementById("compValidityBadge");
  const publishedSourceText = document.getElementById("publishedSourceText");
  const condistillBody = document.getElementById("condistillBody");

  const downloadAblationCsv = document.getElementById("downloadAblationCsv");
  const downloadAuditCsv = document.getElementById("downloadAuditCsv");

  const chartInstances = {};

  // Theme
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
    loadAndRender();
  });

  const savedApi = localStorage.getItem("veriscribe_api_url");
  if (savedApi) resultsApiUrl.value = savedApi;

  function escapeHtml(t) {
    return String(t ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(v, digits = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(digits);
  }

  function fmtCI(statObj, digits = 4) {
    if (!statObj || statObj.mean === null || statObj.mean === undefined) return "—";
    if (statObj.n === 1) return `${fmt(statObj.mean, digits)} (n=1)`;
    return `${fmt(statObj.mean, digits)} [${fmt(statObj.ci_low, digits)}, ${fmt(statObj.ci_high, digits)}]`;
  }

  // Lightweight Chart.js error-bar plugin for 95% CI whiskers
  const errorBarPlugin = {
    id: "errorBars",
    afterDatasetsDraw(chart) {
      const { ctx, scales } = chart;
      const yScale = scales.y;
      const dataset = chart.data.datasets[0];
      const meta = chart.getDatasetMeta(0);
      if (!dataset || !dataset.ciBounds || !meta.data) return;

      const isDark = document.documentElement.getAttribute("data-theme") === "dark";
      ctx.save();
      ctx.strokeStyle = isDark ? "#EFF1F8" : "#1E1B4B";
      ctx.lineWidth = 1.6;
      meta.data.forEach((bar, i) => {
        const b = dataset.ciBounds[i];
        if (!b || b[0] === null || b[1] === null) return;
        const yLow = yScale.getPixelForValue(b[0]);
        const yHigh = yScale.getPixelForValue(b[1]);
        const x = bar.x;
        ctx.beginPath();
        ctx.moveTo(x, yLow);
        ctx.lineTo(x, yHigh);
        ctx.moveTo(x - 5, yLow);
        ctx.lineTo(x + 5, yLow);
        ctx.moveTo(x - 5, yHigh);
        ctx.lineTo(x + 5, yHigh);
        ctx.stroke();
      });
      ctx.restore();
    },
  };

  function drawBarChart(canvasId, labels, values, ciBounds, color, yLabel) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || typeof Chart === "undefined") return;
    if (chartInstances[canvasId]) chartInstances[canvasId].destroy();

    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    const tickColor = isDark ? "#CBD5E1" : "#475569";
    const gridColor = isDark ? "rgba(255,255,255,0.08)" : "rgba(15,23,42,0.08)";

    chartInstances[canvasId] = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: yLabel,
            data: values,
            ciBounds,
            backgroundColor: color,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: { legend: { display: false } },
        scales: {
          x: { ticks: { color: tickColor }, grid: { display: false } },
          y: {
            beginAtZero: true,
            ticks: { color: tickColor },
            grid: { color: gridColor },
            title: { display: true, text: yLabel, color: tickColor },
          },
        },
      },
      plugins: [errorBarPlugin],
    });
  }

  function renderPublishedOnly(pub) {
    if (!pub) {
      condistillBody.innerHTML = `<tr><td colspan="6" class="muted">Could not load published_condistill.json.</td></tr>`;
      return;
    }
    publishedSourceText.textContent = pub.source || publishedSourceText.textContent;
    compValidityBadge.className = "badge badge-warn";
    compValidityBadge.textContent = "Reference Only (No Measured Run)";

    const rows = [
      ["CheXbert F1", pub.mimic_cxr_chexbert_f1?.ConDistill, false],
      ["BLEU-4", pub.main_table_bleu4, false],
      ["prior rate (%)", pub.comparison_word_rates_percent?.prior?.ConDistill, true],
      ["unchanged rate (%)", pub.comparison_word_rates_percent?.unchanged?.ConDistill, true],
      ["UCR (g=0)", null, true],
    ];
    condistillBody.innerHTML = rows
      .map(
        ([name, pubVal]) =>
          `<tr>
            <td><strong>${escapeHtml(name)}</strong></td>
            <td class="muted">Not measured yet</td>
            <td class="muted">—</td>
            <td class="muted">—</td>
            <td>${pubVal === null || pubVal === undefined ? "—" : fmt(pubVal, name.includes("%") ? 1 : 3)}</td>
            <td><span class="badge badge-neutral">not comparable</span></td>
          </tr>`
      )
      .join("");
  }

  function verdictBadgeHtml(verdict) {
    if (verdict === "better") return `<span class="badge badge-ok">better</span>`;
    if (verdict === "worse") return `<span class="badge badge-danger">worse</span>`;
    if (verdict === "similar (within CI)") return `<span class="badge badge-accent">similar (within CI)</span>`;
    return `<span class="badge badge-neutral">${escapeHtml(verdict || "not comparable")}</span>`;
  }

  function renderMeasured(data, apiBase) {
    const summary = data.summary;
    const comp = data.comparison_condistill;
    const hyp = data.hypotheses;
    const pub = data.published_condistill;

    if (!summary || !summary.conditions) {
      emptyMeasuredBanner.classList.remove("hidden");
      verdictCard.classList.add("hidden");
      chartsSection.classList.add("hidden");
      hypothesesSection.classList.add("hidden");
      ablationSection.classList.add("hidden");
      renderPublishedOnly(pub);
      return;
    }

    emptyMeasuredBanner.classList.add("hidden");
    verdictCard.classList.remove("hidden");
    chartsSection.classList.remove("hidden");
    ablationSection.classList.remove("hidden");

    // Download CSV links if served via API
    if (apiBase && data.has_ablation_csv) {
      downloadAblationCsv.href = `${apiBase}/results/csv/ablation_summary.csv`;
      downloadAblationCsv.classList.remove("hidden");
    } else {
      downloadAblationCsv.classList.add("hidden");
    }
    if (apiBase && data.has_audit_csv) {
      downloadAuditCsv.href = `${apiBase}/results/csv/radiologist_audit_sample.csv`;
      downloadAuditCsv.classList.remove("hidden");
    } else {
      downloadAuditCsv.classList.add("hidden");
    }

    // Honest verdict
    const valid = Boolean(summary.validity?.same_dataset_same_split_same_metric);
    validityBadge.className = valid ? "badge badge-ok" : "badge badge-warn";
    validityBadge.textContent = valid ? "Direct Comparison Valid" : "Reference Only (Not Comparable)";
    verdictText.textContent = summary.honest_verdict || "";
    metaSummary.textContent =
      `Dataset: ${summary.dataset} | Split: ${summary.split} | Compute mode: ${summary.compute_mode} | ` +
      `Primary F1: CheXbert ${summary.primary_chexbert_f1_type} | Generated: ${summary.generated_at_utc}`;

    // Charts
    const cids = Object.keys(summary.conditions).sort();
    const f1Vals = cids.map((c) => summary.conditions[c].primary_chexbert_f1?.mean ?? null);
    const f1CI = cids.map((c) => [
      summary.conditions[c].primary_chexbert_f1?.ci_low ?? null,
      summary.conditions[c].primary_chexbert_f1?.ci_high ?? null,
    ]);
    const ucrVals = cids.map((c) => summary.conditions[c].ucr?.mean ?? null);
    const ucrCI = cids.map((c) => [
      summary.conditions[c].ucr?.ci_low ?? null,
      summary.conditions[c].ucr?.ci_high ?? null,
    ]);
    const idgVals = cids.map((c) => summary.conditions[c].idg_shuffled?.mean ?? null);
    const idgCI = cids.map((c) => [
      summary.conditions[c].idg_shuffled?.ci_low ?? null,
      summary.conditions[c].idg_shuffled?.ci_high ?? null,
    ]);

    drawBarChart("f1Chart", cids, f1Vals, f1CI, "#5B54A6", `CheXbert F1 (${summary.primary_chexbert_f1_type})`);
    drawBarChart("ucrChart", cids, ucrVals, ucrCI, "#C93B3B", "UCR (g=0)");
    drawBarChart("idgChart", cids, idgVals, idgCI, "#0F766E", "IDG (shuffled control)");

    // Hypotheses H1-H4
    if (hyp) {
      hypothesesSection.classList.remove("hidden");
      hypothesesGrid.innerHTML = ["H1", "H2", "H3", "H4"]
        .map((key) => {
          const item = hyp[key];
          if (!item) return "";
          const cls =
            item.status === "supported"
              ? "badge-ok"
              : item.status === "not_supported"
              ? "badge-danger"
              : "badge-neutral";
          return `<div class="card" style="padding:0.9rem; box-shadow:none;">
            <div class="flex-between">
              <strong>${key}</strong>
              <span class="badge ${cls}">${escapeHtml(item.status)}</span>
            </div>
            <p class="muted" style="margin:0.45rem 0 0;">${escapeHtml(item.statement)}</p>
          </div>`;
        })
        .join("");
    } else {
      hypothesesSection.classList.add("hidden");
    }

    // Ablation table
    ablationBody.innerHTML = cids
      .map((cid) => {
        const r = summary.conditions[cid];
        const decTag = r.decoder_fallback_active ? `${r.decoder_model_id} (fallback)` : r.decoder_model_id;
        return `<tr>
          <td><strong>${escapeHtml(cid)}</strong></td>
          <td>${escapeHtml(r.n_seeds)}</td>
          <td class="muted">${escapeHtml(decTag)}</td>
          <td>${fmtCI(r.primary_chexbert_f1, 4)}</td>
          <td>${fmt(r.chexbert_f1_micro?.mean, 3)} / ${fmt(r.chexbert_f1_macro?.mean, 3)}</td>
          <td>${fmt(r.bleu4?.mean, 4)}</td>
          <td>${fmt(r.rouge_l?.mean, 4)}</td>
          <td>${fmt(r.meteor?.mean, 4)}</td>
          <td>${fmtCI(r.ucr, 4)}</td>
          <td>${fmt(r.prior_rate_percent?.mean, 1)}%</td>
          <td>${fmt(r.unchanged_rate_percent?.mean, 1)}%</td>
          <td>${fmt(r.ms_per_report?.mean, 1)}</td>
        </tr>`;
      })
      .join("");

    // Comparison vs ConDistill
    if (comp && Array.isArray(comp.rows)) {
      publishedSourceText.textContent = comp.published_source || publishedSourceText.textContent;
      compValidityBadge.className = valid ? "badge badge-ok" : "badge badge-warn";
      compValidityBadge.textContent = valid ? "Direct Comparison Valid" : "Reference Only (Not Comparable)";
      condistillBody.innerHTML = comp.rows
        .map(
          (row) => `<tr>
            <td><strong>${escapeHtml(row.metric)}</strong></td>
            <td>${row.veriscribe_c5 === null ? "—" : fmt(row.veriscribe_c5, 4)}</td>
            <td>${row.measured_c0_baseline === null ? "—" : fmt(row.measured_c0_baseline, 4)}</td>
            <td>${row.measured_p0_baseline === null ? "—" : fmt(row.measured_p0_baseline, 4)}</td>
            <td>${row.condistill_published === null ? "—" : fmt(row.condistill_published, row.metric.includes("%") ? 1 : 3)}</td>
            <td>${verdictBadgeHtml(row.verdict_vs_condistill)}</td>
          </tr>`
        )
        .join("");
    } else {
      renderPublishedOnly(pub);
    }
  }

  async function tryFetchJson(url) {
    const resp = await fetch(url);
    if (!resp.ok) return null;
    return resp.json();
  }

  async function loadAndRender() {
    const apiBase = resultsApiUrl.value.trim().replace(/\/+$/, "");
    localStorage.setItem("veriscribe_api_url", apiBase);

    // 1. Try FastAPI /results endpoint
    try {
      const data = await tryFetchJson(`${apiBase}/results`);
      if (data && data.available_files) {
        sourceBadge.className = "badge badge-ok";
        sourceBadge.textContent = `Loaded via API (${data.available_files.length} JSON files)`;
        renderMeasured(data, apiBase);
        return;
      }
    } catch {
      // Fallback to direct static relative files in ../results/
    }

    // 2. Fallback: static relative fetch from ../results/ (when served from repo root)
    const [summary, comparison, hypotheses, published] = await Promise.all([
      tryFetchJson("../results/summary.json").catch(() => null),
      tryFetchJson("../results/comparison_condistill.json").catch(() => null),
      tryFetchJson("../results/hypotheses.json").catch(() => null),
      tryFetchJson("../results/published_condistill.json").catch(() => null),
    ]);

    if (summary || published) {
      sourceBadge.className = "badge badge-accent";
      sourceBadge.textContent = summary ? "Loaded static ../results/*.json" : "Static published constants only";
      renderMeasured(
        {
          summary,
          comparison_condistill: comparison,
          hypotheses,
          published_condistill: published,
          has_ablation_csv: false,
          has_audit_csv: false,
        },
        null
      );
      return;
    }

    sourceBadge.className = "badge badge-warn";
    sourceBadge.textContent = "API & static ../results/ unavailable";
    emptyMeasuredBanner.classList.remove("hidden");
    renderPublishedOnly(null);
  }

  reloadResultsBtn.addEventListener("click", loadAndRender);
  loadAndRender();
})();
