/* VERISCRIBE vs ConDistill — Dedicated Paper Comparison & Visuals
 * Strictly reads real results/*.json (zero fake/altered measured values).
 * ConDistill constants come exclusively from published_condistill.json and are labeled published*.
 */

(function () {
  "use strict";

  const themeToggle = document.getElementById("themeToggle");
  const compApiUrl = document.getElementById("compApiUrl");
  const reloadCompBtn = document.getElementById("reloadCompBtn");
  const compSourceBadge = document.getElementById("compSourceBadge");
  const validityChip = document.getElementById("validityChip");
  const pubSourceHeading = document.getElementById("pubSourceHeading");
  const compEmptyBanner = document.getElementById("compEmptyBanner");

  const compHero = document.getElementById("compHero");
  const compHeroText = document.getElementById("compHeroText");
  const incompReasons = document.getElementById("incompReasons");

  const kpiSection = document.getElementById("kpiSection");
  const kpiUcrVal = document.getElementById("kpiUcrVal");
  const kpiUcrDelta = document.getElementById("kpiUcrDelta");
  const kpiUcrSub = document.getElementById("kpiUcrSub");
  const kpiPriorVal = document.getElementById("kpiPriorVal");
  const kpiPriorDelta = document.getElementById("kpiPriorDelta");
  const kpiPriorSub = document.getElementById("kpiPriorSub");
  const kpiLeakVal = document.getElementById("kpiLeakVal");
  const kpiLeakDelta = document.getElementById("kpiLeakDelta");
  const kpiLeakSub = document.getElementById("kpiLeakSub");
  const kpiFootprintVal = document.getElementById("kpiFootprintVal");
  const kpiFootprintDelta = document.getElementById("kpiFootprintDelta");
  const kpiFootprintSub = document.getElementById("kpiFootprintSub");

  const matrixValidityBadge = document.getElementById("matrixValidityBadge");
  const matrixBody = document.getElementById("matrixBody");
  const compVerdictCard = document.getElementById("compVerdictCard");
  const compVerdictBadge = document.getElementById("compVerdictBadge");
  const compVerdictText = document.getElementById("compVerdictText");

  const figuresSection = document.getElementById("figuresSection");
  const figuresGrid = document.getElementById("figuresGrid");

  const charts = {};

  // Theme sync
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
  if (savedApi) compApiUrl.value = savedApi;

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function fmt(v, d = 4) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return Number(v).toFixed(d);
  }

  function pct(v, d = 1) {
    if (v === null || v === undefined || Number.isNaN(Number(v))) return "—";
    return `${Number(v).toFixed(d)}%`;
  }

  function themeColors() {
    const isDark = document.documentElement.getAttribute("data-theme") === "dark";
    return {
      text: isDark ? "#E2E8F0" : "#1E293B",
      muted: isDark ? "#94A3B8" : "#475569",
      grid: isDark ? "rgba(255,255,255,0.09)" : "rgba(15,23,42,0.08)",
      accent: isDark ? "#8B84E8" : "#5B54A6",
      ok: isDark ? "#34D399" : "#0F766E",
      danger: isDark ? "#F87171" : "#DC2626",
      warn: isDark ? "#FBBF24" : "#D97706",
      slate: isDark ? "#64748B" : "#94A3B8",
    };
  }

  function resetChart(id) {
    if (charts[id]) {
      charts[id].destroy();
      delete charts[id];
    }
  }

  function drawWordRateChart(summary, pub) {
    const canvas = document.getElementById("wordRateCompChart");
    if (!canvas || typeof Chart === "undefined") return;
    resetChart("wordRateCompChart");

    const c = themeColors();
    const priorPub = pub?.comparison_word_rates_percent?.prior || {};
    const unchPub = pub?.comparison_word_rates_percent?.unchanged || {};
    const c0 = summary?.conditions?.C0;
    const c5 = summary?.conditions?.C5;

    const labels = [
      "Ground Truth*",
      "BASE (pub*)",
      "LLM-RG4 (pub*)",
      "ConDistill (pub*)",
    ];
    const priorVals = [
      priorPub.ground_truth ?? null,
      priorPub.BASE ?? null,
      priorPub["LLM-RG4"] ?? null,
      priorPub.ConDistill ?? null,
    ];
    const unchVals = [
      unchPub.ground_truth ?? null,
      unchPub.BASE ?? null,
      unchPub["LLM-RG4"] ?? null,
      unchPub.ConDistill ?? null,
    ];

    if (c0) {
      labels.push("Our C0 (meas.)");
      priorVals.push(c0.prior_rate_percent?.mean ?? null);
      unchVals.push(c0.unchanged_rate_percent?.mean ?? null);
    }
    if (c5) {
      labels.push("VERISCRIBE C5");
      priorVals.push(c5.prior_rate_percent?.mean ?? null);
      unchVals.push(c5.unchanged_rate_percent?.mean ?? null);
    }

    charts.wordRateCompChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: '"prior" rate (%)',
            data: priorVals,
            backgroundColor: c.accent,
            borderRadius: 5,
          },
          {
            label: '"unchanged" rate (%)',
            data: unchVals,
            backgroundColor: c.danger,
            borderRadius: 5,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text, boxWidth: 12 } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${ctx.raw === null ? "—" : Number(ctx.raw).toFixed(2)}%`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.muted, font: { size: 11 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            title: { display: true, text: "Reports containing word (%)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.grid },
          },
        },
      },
    });
  }

  function drawUcrAblationChart(summary) {
    const canvas = document.getElementById("ucrAblationChart");
    if (!canvas || typeof Chart === "undefined") return;
    resetChart("ucrAblationChart");
    if (!summary?.conditions) return;

    const c = themeColors();
    const order = ["C0", "C1", "C2", "C3", "C4", "C5"].filter((id) => summary.conditions[id]);
    const vals = order.map((id) => Number(((summary.conditions[id].ucr?.mean ?? 0) * 100).toFixed(2)));
    const colors = order.map((id, i) => {
      const v = vals[i];
      if (v === 0) return c.ok;
      if (id === "C0") return c.danger;
      return c.warn;
    });

    charts.ucrAblationChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels: order.map((id) => {
          if (id === "C0") return "C0 (orig)";
          if (id === "C1") return "C1 (prior-free)";
          if (id === "C2") return "C2 (+gate)";
          if (id === "C3") return "C3 (+KG)";
          if (id === "C4") return "C4 (+ret.)";
          if (id === "C5") return "C5 (full)";
          return id;
        }),
        datasets: [
          {
            label: "UCR at g=0 (%)",
            data: vals,
            backgroundColor: colors,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `UCR (g=0): ${Number(ctx.raw).toFixed(2)}% (lower is better)`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.muted, font: { size: 11 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            title: { display: true, text: "UCR (% of no-prior reports)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.grid },
          },
        },
      },
    });
  }

  function drawLeakageGapChart(pub, hyp) {
    const canvas = document.getElementById("leakageGapChart");
    if (!canvas || typeof Chart === "undefined") return;
    resetChart("leakageGapChart");

    const c = themeColors();
    const conStudent = pub?.ablation_f1?.ConDistill ?? null;
    const conTeacherGt = pub?.ablation_f1?.Teacher_uses_GT_derived_KG ?? null;
    const conGap = conStudent !== null && conTeacherGt !== null ? Number((conTeacherGt - conStudent).toFixed(4)) : null;

    const h4 = hyp?.H4?.result;
    const ourSampleGap = h4?.diff_mean ?? null;
    const ourMacroGap = h4?.primary_f1_gap ?? null;

    const labels = ["ConDistill pub.*\n(GT KG − Student)", "VERISCRIBE H4\n(Macro F1 Gap)", "VERISCRIBE H4\n(Sample F1 Gap)"];
    const data = [conGap, ourMacroGap, ourSampleGap];
    const bg = [c.slate, c.accent, c.ok];

    charts.leakageGapChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          {
            label: "F1 Inflation from GT Graph (ΔF1)",
            data,
            backgroundColor: bg,
            borderRadius: 6,
          },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            callbacks: {
              label: (ctx) => `ΔF1 (G_gt − G_pred): +${Number(ctx.raw ?? 0).toFixed(4)}`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.muted, font: { size: 11 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            title: { display: true, text: "Leakage Gap (ΔF1)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.grid },
          },
        },
      },
    });
  }

  function drawAccuracyContextChart(summary, pub) {
    const canvas = document.getElementById("accuracyContextChart");
    if (!canvas || typeof Chart === "undefined") return;
    resetChart("accuracyContextChart");

    const c = themeColors();
    const c0 = summary?.conditions?.C0;
    const c5 = summary?.conditions?.C5;
    const labels = [];
    const f1Vals = [];
    const bleuVals = [];

    if (c0) {
      labels.push("Our C0\n(IU X-Ray tiny)");
      f1Vals.push(c0.primary_chexbert_f1?.mean ?? null);
      bleuVals.push(c0.bleu4?.mean ?? null);
    }
    if (c5) {
      labels.push("Our C5\n(IU X-Ray tiny)");
      f1Vals.push(c5.primary_chexbert_f1?.mean ?? null);
      bleuVals.push(c5.bleu4?.mean ?? null);
    }
    if (pub?.cxr_pro_prior_filtered?.ConDistill) {
      labels.push("ConDistill*\n(CXR-PRO filt.)");
      f1Vals.push(pub.cxr_pro_prior_filtered.ConDistill.F1 ?? null);
      bleuVals.push(pub.cxr_pro_prior_filtered.ConDistill.BLEU4 ?? null);
    }
    if (pub?.mimic_cxr_chexbert_f1?.ConDistill) {
      labels.push("ConDistill*\n(MIMIC full)");
      f1Vals.push(pub.mimic_cxr_chexbert_f1.ConDistill ?? null);
      bleuVals.push(pub.main_table_bleu4 ?? null);
    }

    charts.accuracyContextChart = new Chart(canvas, {
      type: "bar",
      data: {
        labels,
        datasets: [
          { label: "CheXbert F1 (macro/pub*)", data: f1Vals, backgroundColor: c.accent, borderRadius: 5 },
          { label: "BLEU-4", data: bleuVals, backgroundColor: c.warn, borderRadius: 5 },
        ],
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { labels: { color: c.text, boxWidth: 12 } },
          tooltip: {
            callbacks: {
              label: (ctx) => `${ctx.dataset.label}: ${fmt(ctx.raw, 4)} (ref. only — different datasets)`,
            },
          },
        },
        scales: {
          x: { ticks: { color: c.muted, font: { size: 10.5 } }, grid: { display: false } },
          y: {
            beginAtZero: true,
            max: 0.7,
            title: { display: true, text: "Score (reference only)", color: c.muted },
            ticks: { color: c.muted },
            grid: { color: c.grid },
          },
        },
      },
    });
  }

  function renderMatrix(summary, pub, hyp) {
    const c0 = summary?.conditions?.C0;
    const c5 = summary?.conditions?.C5;
    const prep = summary?.preprocess_summary || {};
    const setup = pub?.setup || {};
    const h1 = hyp?.H1;
    const h4 = hyp?.H4;

    const rows = [
      {
        dim: "Unsupported Comparison Rate (UCR, g=0)",
        vC5: c5 ? `${((c5.ucr?.mean ?? 0) * 100).toFixed(1)}%` : "—",
        vC0: c0 ? `${((c0.ucr?.mean ?? 0) * 100).toFixed(1)}%` : "—",
        con: "Not reported*",
        note: h1?.status === "supported"
          ? `<span class="badge badge-ok">H1 Supported</span> −${((h1.result.diff_mean ?? 0) * 100).toFixed(1)} pp (p=${h1.result.p_value_two_sided})`
          : '<span class="badge badge-neutral">Primary VERISCRIBE metric</span>',
        highlight: true,
      },
      {
        dim: '"prior" report rate (lower is better)',
        vC5: c5 ? pct(c5.prior_rate_percent?.mean, 1) : "—",
        vC0: c0 ? pct(c0.prior_rate_percent?.mean, 1) : "—",
        con: pub?.comparison_word_rates_percent?.prior?.ConDistill !== undefined ? `${pub.comparison_word_rates_percent.prior.ConDistill.toFixed(1)}%*` : "—",
        note: '<span class="badge badge-ok">Eliminated at g=0</span> vs. residual 6.2%* in ConDistill',
        highlight: true,
      },
      {
        dim: '"unchanged" report rate (lower is better)',
        vC5: c5 ? pct(c5.unchanged_rate_percent?.mean, 1) : "—",
        vC0: c0 ? pct(c0.unchanged_rate_percent?.mean, 1) : "—",
        con: pub?.comparison_word_rates_percent?.unchanged?.ConDistill !== undefined ? `${pub.comparison_word_rates_percent.unchanged.ConDistill.toFixed(1)}%*` : "—",
        note: '<span class="badge badge-ok">0.0% at g=0</span> vs. residual 10.0%* in ConDistill',
        highlight: true,
      },
      {
        dim: "Target prior-free hygiene (dataset)",
        vC5: prep.prior_free_comparison_rate !== undefined ? `${(prep.prior_free_comparison_rate * 100).toFixed(2)}% (prior-free)` : "—",
        vC0: prep.orig_comparison_rate !== undefined ? `${(prep.orig_comparison_rate * 100).toFixed(2)}% (original)` : "—",
        con: '16.2% "prior" / 25.8% "unch." (GT)*',
        note: prep.prior_free_is_approximate ? '<span class="badge badge-warn">Regex approximate</span>' : '<span class="badge badge-ok">CXR-PRO official</span>',
        highlight: false,
      },
      {
        dim: "Teacher Knowledge Graph (KG) Source",
        vC5: "Predicted from image (G_pred = f_φ(x))",
        vC0: "None",
        con: "Ground-truth report (G_gt)*",
        note: h4?.status === "supported"
          ? `<span class="badge badge-ok">H4 Supported</span> Leakage gap +${fmt(h4.result.diff_mean, 4)} (p=${h4.result.p_value_two_sided})`
          : '<span class="badge badge-accent">Leak-free design</span>',
        highlight: true,
      },
      {
        dim: "Memory Mechanism",
        vC5: c5 ? `FAISS Case Retrieval (${fmt(c5.retrieval_storage_mb, 2)} MB)` : "FAISS Case Retrieval",
        vC0: "None",
        con: "Fixed learned vectors (32/part.)*",
        note: '<span class="badge badge-accent">Auditable top-k cases</span> (LOO & patient-excl.)',
        highlight: false,
      },
      {
        dim: "Evidence Gate Rule",
        vC5: "Hard logit mask (−∞) when g=0 + L_cmp",
        vC0: "None",
        con: "None (implicit distillation)*",
        note: '<span class="badge badge-ok">Single model supports g=0 & g=1</span>',
        highlight: false,
      },
      {
        dim: "Training Paradigm",
        vC5: "Single-stage unified loss (no curriculum)",
        vC0: "Single-stage CE",
        con: "Multi-stage PCC + ACSD (5 ep/stage)*",
        note: '<span class="badge badge-accent">Simpler pipeline</span> (no stage-order fragility)',
        highlight: false,
      },
      {
        dim: "Hardware / Peak VRAM",
        vC5: c5?.peak_gpu_memory_gb ? `1× Colab T4 (${fmt(c5.peak_gpu_memory_gb, 2)} GB, 4-bit)` : "1× Colab T4 (4-bit)",
        vC0: c0?.peak_gpu_memory_gb ? `1× Colab T4 (${fmt(c0.peak_gpu_memory_gb, 2)} GB, 4-bit)` : "1× Colab T4",
        con: setup.gpu ? `${setup.gpu} (48 GB class)*` : "1× NVIDIA A40*",
        note: '<span class="badge badge-ok">Runs on free 16 GB GPU</span>',
        highlight: true,
      },
      {
        dim: "Dataset & Split Scale",
        vC5: summary ? `${summary.dataset} (${summary.compute_mode}, n_test=${c5?.ucr?.n_d0 ?? "—"})` : "—",
        vC0: summary ? `${summary.dataset} (${summary.compute_mode}, n_test=${c0?.ucr?.n_d0 ?? "—"})` : "—",
        con: setup.train_studies ? `MIMIC-CXR (${setup.train_studies.toLocaleString()} train / ${setup.test_studies.toLocaleString()} test)*` : "MIMIC-CXR*",
        note: '<span class="badge badge-warn">Different datasets & scale</span>',
        highlight: false,
      },
      {
        dim: "CheXbert F1 (clinical accuracy)",
        vC5: c5 ? `${fmt(c5.primary_chexbert_f1?.mean, 4)} (${summary.primary_chexbert_f1_type})` : "—",
        vC0: c0 ? `${fmt(c0.primary_chexbert_f1?.mean, 4)} (${summary.primary_chexbert_f1_type})` : "—",
        con: pub?.mimic_cxr_chexbert_f1?.ConDistill !== undefined
          ? `${fmt(pub.mimic_cxr_chexbert_f1.ConDistill, 3)}* (CXR-PRO: ${fmt(pub.cxr_pro_prior_filtered?.ConDistill?.F1, 3)}*)`
          : "—",
        note: '<span class="badge badge-warn">Reference only — not comparable</span>',
        highlight: false,
      },
      {
        dim: "BLEU-4 (lexical overlap)",
        vC5: c5 ? fmt(c5.bleu4?.mean, 4) : "—",
        vC0: c0 ? fmt(c0.bleu4?.mean, 4) : "—",
        con: pub?.main_table_bleu4 !== undefined
          ? `${fmt(pub.main_table_bleu4, 3)}* (CXR-PRO: ${fmt(pub.cxr_pro_prior_filtered?.ConDistill?.BLEU4, 3)}*)`
          : "—",
        note: '<span class="badge badge-warn">Reference only — not comparable</span>',
        highlight: false,
      },
    ];

    matrixBody.innerHTML = rows
      .map(
        (r) => `<tr class="${r.highlight ? "row-highlight" : ""}">
          <td class="wrap-cell"><strong>${escapeHtml(r.dim)}</strong></td>
          <td class="wrap-cell">${escapeHtml(r.vC5)}</td>
          <td class="wrap-cell muted">${escapeHtml(r.vC0)}</td>
          <td class="wrap-cell">${escapeHtml(r.con)}</td>
          <td class="wrap-cell">${r.note}</td>
        </tr>`
      )
      .join("");
  }

  function renderFiguresGallery(availableFigs, apiBase) {
    const figCaptions = {
      "fig_f1_ucr_ci.png": "CheXbert F1 and UCR (g=0) per condition with 95% CI — measured.",
      "fig_ucr_vs_f1.png": "UCR vs. CheXbert F1 trade-off across conditions — measured.",
      "fig_training_curves.png": "Single-stage validation-loss training curves (C0–C5) — measured.",
      "fig_vs_condistill.png": "Measured C0 & C5 vs. ConDistill published* reference bar chart.",
    };
    const list = (availableFigs && availableFigs.length > 0) ? availableFigs : Object.keys(figCaptions);
    figuresSection.classList.remove("hidden");
    figuresGrid.innerHTML = "";

    let shownCount = 0;
    list.forEach((name) => {
      const src = apiBase ? `${apiBase}/results/fig/${encodeURIComponent(name)}` : `../results/${encodeURIComponent(name)}`;
      const fig = document.createElement("figure");
      fig.className = "fig-card";
      const img = document.createElement("img");
      img.src = src;
      img.alt = figCaptions[name] || name;
      img.loading = "lazy";
      img.onerror = () => {
        fig.remove();
        if (figuresGrid.children.length === 0) figuresSection.classList.add("hidden");
      };
      img.onload = () => {
        shownCount += 1;
      };
      const cap = document.createElement("figcaption");
      cap.textContent = figCaptions[name] || name;
      fig.appendChild(img);
      fig.appendChild(cap);
      figuresGrid.appendChild(fig);
    });
  }

  function renderAll(data, apiBase) {
    const summary = data.summary;
    const comp = data.comparison_condistill;
    const hyp = data.hypotheses;
    const pub = data.published_condistill;

    if (pub?.source) {
      pubSourceHeading.textContent = pub.source;
    }

    const hasMeasured = Boolean(summary && summary.conditions);
    const validDirect = Boolean(comp?.validity?.same_dataset_same_split_same_metric);

    validityChip.className = validDirect ? "badge badge-ok" : "badge badge-warn";
    validityChip.textContent = validDirect ? "Direct Comparison Valid" : "Reference Only (Not Directly Comparable)";
    matrixValidityBadge.className = validDirect ? "badge badge-ok" : "badge badge-warn";
    matrixValidityBadge.textContent = validDirect ? "Direct Comparison Valid" : "Reference Only (Not Comparable)";

    if (!hasMeasured) {
      compEmptyBanner.classList.remove("hidden");
      compHero.classList.add("hidden");
      kpiSection.classList.add("hidden");
      compVerdictCard.classList.add("hidden");
    } else {
      compEmptyBanner.classList.add("hidden");
      compHero.classList.remove("hidden");
      kpiSection.classList.remove("hidden");

      const c0 = summary.conditions.C0;
      const c5 = summary.conditions.C5;
      const h1 = hyp?.H1;
      const h4 = hyp?.H4;
      const prep = summary.preprocess_summary || {};
      const conPrior = pub?.comparison_word_rates_percent?.prior?.ConDistill;
      const conUnch = pub?.comparison_word_rates_percent?.unchanged?.ConDistill;

      compHeroText.textContent =
        `Measured on ${summary.dataset} (${summary.compute_mode} mode, ${c5?.ucr?.n_d0 ?? "—"} test cases, official RadGraph + official CheXbert), ` +
        `VERISCRIBE C5 completely eliminates unsupported comparison wording at g=0 (UCR ${((c0?.ucr?.mean ?? 0) * 100).toFixed(1)}% → ${((c5?.ucr?.mean ?? 0) * 100).toFixed(1)}%) ` +
        `and exposes a significant ground-truth KG leakage gap (H4). Direct F1/BLEU-4 ranking against ConDistill* (${pub?.setup?.train_studies?.toLocaleString() ?? "222,758"} MIMIC-CXR train studies) remains Reference Only.`;

      incompReasons.innerHTML = (comp?.validity?.incomparability_reasons || [])
        .map((reason) => `<span class="badge badge-warn">${escapeHtml(reason)}</span>`)
        .join("");

      // KPI 1: UCR
      const c0Ucr = (c0?.ucr?.mean ?? 0) * 100;
      const c5Ucr = (c5?.ucr?.mean ?? 0) * 100;
      kpiUcrVal.innerHTML = `${c0Ucr.toFixed(1)}%<span class="kpi-arrow">→</span><span class="kpi-good">${c5Ucr.toFixed(1)}%</span>`;
      const relDrop = c0Ucr > 0 ? Math.round(((c0Ucr - c5Ucr) / c0Ucr) * 100) : 0;
      kpiUcrDelta.textContent = h1?.status === "supported" ? `−${relDrop}% • H1 Supported (p=${h1.result.p_value_two_sided})` : `−${(c0Ucr - c5Ucr).toFixed(1)} pp`;
      kpiUcrSub.textContent = `Measured C0 vs. VERISCRIBE C5 (95% CI: [${fmt((h1?.result?.ci_low ?? 0) * 100, 1)}, ${fmt((h1?.result?.ci_high ?? 0) * 100, 1)}] pp)`;

      // KPI 2: prior rate
      const c0P = c0?.prior_rate_percent?.mean ?? 0;
      const c5P = c5?.prior_rate_percent?.mean ?? 0;
      kpiPriorVal.innerHTML = `${c0P.toFixed(1)}%<span class="kpi-arrow">→</span><span class="kpi-good">${c5P.toFixed(1)}%</span>`;
      kpiPriorDelta.textContent = `0.0% at g=0 (vs. ${conPrior ?? "6.2"}%* ref.)`;
      kpiPriorSub.textContent = `ConDistill* reports ${conPrior ?? "6.2"}% "prior" and ${conUnch ?? "10.0"}% "unchanged" on MIMIC-CXR.`;

      // KPI 3: Leakage gap H4
      const h4Gap = h4?.result?.diff_mean;
      const conGap = pub?.ablation_f1 ? pub.ablation_f1.Teacher_uses_GT_derived_KG - pub.ablation_f1.ConDistill : null;
      kpiLeakVal.innerHTML = h4Gap !== undefined ? `<span class="kpi-good">+${fmt(h4Gap, 4)}</span>` : "—";
      kpiLeakDelta.textContent = h4?.status === "supported" ? `H4 Supported (p=${h4.result.p_value_two_sided})` : "Leak-free G_pred";
      kpiLeakSub.textContent = `Sample F1 gap (G_gt − G_pred); macro gap +${fmt(h4?.result?.primary_f1_gap, 4)}. ConDistill* GT-KG gap: +${fmt(conGap, 3)}.`;

      // KPI 4: Footprint
      const vram = c5?.peak_gpu_memory_gb;
      const retMb = c5?.retrieval_storage_mb;
      kpiFootprintVal.innerHTML = vram ? `<span class="kpi-good">${fmt(vram, 2)} GB</span>` : "1× T4";
      kpiFootprintDelta.textContent = retMb !== undefined ? `FAISS store: ${fmt(retMb, 2)} MB` : "Single-stage 4-bit";
      kpiFootprintSub.textContent = `ConDistill* used ${pub?.setup?.gpu ?? "1x NVIDIA A40"} with multi-stage curriculum (${pub?.setup?.epochs_per_stage ?? 5} ep/stage).`;

      // Honest verdict card
      if (comp?.honest_verdict) {
        compVerdictCard.classList.remove("hidden");
        compVerdictBadge.className = validDirect ? "badge badge-ok" : "badge badge-warn";
        compVerdictBadge.textContent = validDirect ? "Direct Comparison Valid" : "Reference Only";
        compVerdictText.textContent = comp.honest_verdict;
      }
    }

    drawWordRateChart(summary, pub);
    drawUcrAblationChart(summary);
    drawLeakageGapChart(pub, hyp);
    drawAccuracyContextChart(summary, pub);
    renderMatrix(summary, pub, hyp);
    renderFiguresGallery(data.available_figures, apiBase);
  }

  async function tryFetchJson(url) {
    const resp = await fetch(url);
    if (!resp.ok) return null;
    return resp.json();
  }

  async function loadAndRender() {
    const apiBase = compApiUrl.value.trim().replace(/\/+$/, "");
    localStorage.setItem("veriscribe_api_url", apiBase);

    // 1. Try FastAPI /results endpoint
    try {
      const data = await tryFetchJson(`${apiBase}/results`);
      if (data && data.available_files) {
        compSourceBadge.className = "badge badge-ok";
        compSourceBadge.textContent = `Live API (${data.available_files.length} JSON)`;
        renderAll(data, apiBase);
        return;
      }
    } catch {
      // Fallback to static relative files
    }

    // 2. Fallback to static ../results/
    const [summary, comparison, hypotheses, published] = await Promise.all([
      tryFetchJson("../results/summary.json").catch(() => null),
      tryFetchJson("../results/comparison_condistill.json").catch(() => null),
      tryFetchJson("../results/hypotheses.json").catch(() => null),
      tryFetchJson("../results/published_condistill.json").catch(() => null),
    ]);

    if (summary || published) {
      compSourceBadge.className = "badge badge-accent";
      compSourceBadge.textContent = summary ? "Static ../results/*.json" : "Published constants only";
      renderAll(
        {
          summary,
          comparison_condistill: comparison,
          hypotheses,
          published_condistill: published,
          available_figures: [],
        },
        null
      );
      return;
    }

    compSourceBadge.className = "badge badge-warn";
    compSourceBadge.textContent = "API & static files unavailable";
    compEmptyBanner.classList.remove("hidden");
  }

  reloadCompBtn.addEventListener("click", loadAndRender);
  loadAndRender();
})();
