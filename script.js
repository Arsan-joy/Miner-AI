(function () {
  "use strict";

  /* =========================================================================
     1. STATE & KONSTANTA REKAYASA GEOTEKNIK
     ========================================================================= */
  const FK_THRESHOLD = 1.30;
  const FEATURE_KEYS = ["GSI", "UCS", "mi", "y", "D", "ru", "H", "alpha"];

  const DEFAULT_PARAMS = {
    GSI: 45,
    UCS: 35,
    mi: 12,
    y: 24.5,
    D: 0.5,
    ru: 0.20,
    H: 30,
    alpha: 50
  };

  const PRESETS = {
    moderate: { GSI: 45, UCS: 35, mi: 12, y: 24.5, D: 0.5, ru: 0.20, H: 30, alpha: 50 },
    critical: { GSI: 32, UCS: 22, mi: 9,  y: 25.5, D: 0.8, ru: 0.35, H: 55, alpha: 62 },
    massive:  { GSI: 68, UCS: 85, mi: 19, y: 26.0, D: 0.2, ru: 0.05, H: 40, alpha: 45 }
  };

  let bundle = window.SLOPE_SURROGATE_BUNDLE;
  let batchResults = [];
  let chartHitRegions = {}; // Menyimpan area interaktif hover per canvas

  /* =========================================================================
     2. ENGINE INFERENSI CLIENT-SIDE (MLP, XGBOOST, QRF)
     ========================================================================= */
  function predictMLP(params) {
    const mlp = bundle.models.mlp;
    const xRaw = FEATURE_KEYS.map((k) => Number(params[k]));
    const xNorm = xRaw.map((v, i) => (v - mlp.scaler.mean[i]) / (mlp.scaler.std[i] || 1));

    // Hidden layer (tanh)
    const h = mlp.W1.map((row, rIdx) => {
      let sum = mlp.b1[rIdx];
      for (let c = 0; c < xNorm.length; c++) {
        sum += row[c] * xNorm[c];
      }
      return Math.tanh(sum);
    });

    // Output layer [P10, P50, P90]
    const out = mlp.W2.map((row, rIdx) => {
      let sum = mlp.b2[rIdx];
      for (let c = 0; c < h.length; c++) {
        sum += row[c] * h[c];
      }
      return Math.max(0.1, sum);
    });

    // Pastikan urutan monoton P10 <= P50 <= P90
    out.sort((a, b) => a - b);
    return { p10: out[0], p50: out[1], p90: out[2] };
  }

  function traverseRegressionTree(node, params) {
    let curr = node;
    while (curr && curr.v === undefined) {
      const val = Number(params[curr.f]);
      curr = val <= curr.t ? curr.l : curr.r;
    }
    return curr && typeof curr.v === "number" ? curr.v : 0;
  }

  function predictXGBoost(params) {
    const xgb = bundle.models.xgboost;
    const calcQuantile = (qKey) => {
      let sum = xgb.base_score[qKey];
      const trees = xgb.trees[qKey] || [];
      for (let i = 0; i < trees.length; i++) {
        sum += traverseRegressionTree(trees[i], params);
      }
      return Math.max(0.1, sum);
    };

    const vals = [calcQuantile("p10"), calcQuantile("p50"), calcQuantile("p90")].sort((a, b) => a - b);
    return { p10: vals[0], p50: vals[1], p90: vals[2] };
  }

  function computeEmpiricalQuantile(sortedArr, q) {
    if (!sortedArr.length) return 1.0;
    const pos = (sortedArr.length - 1) * q;
    const base = Math.floor(pos);
    const rest = pos - base;
    if (sortedArr[base + 1] !== undefined) {
      return sortedArr[base] + rest * (sortedArr[base + 1] - sortedArr[base]);
    }
    return sortedArr[base];
  }

  function predictQRF(params) {
    const qrf = bundle.models.qrf;
    const pooledSamples = [];

    for (let i = 0; i < qrf.trees.length; i++) {
      let curr = qrf.trees[i];
      while (curr && !curr.samples) {
        const val = Number(params[curr.f]);
        curr = val <= curr.t ? curr.l : curr.r;
      }
      if (curr && Array.isArray(curr.samples)) {
        for (let s = 0; s < curr.samples.length; s++) {
          pooledSamples.push(curr.samples[s]);
        }
      }
    }

    pooledSamples.sort((a, b) => a - b);
    return {
      p10: Math.max(0.1, computeEmpiricalQuantile(pooledSamples, 0.10)),
      p50: Math.max(0.1, computeEmpiricalQuantile(pooledSamples, 0.50)),
      p90: Math.max(0.1, computeEmpiricalQuantile(pooledSamples, 0.90))
    };
  }

  function predictAllModels(params) {
    const qrf = predictQRF(params);
    const xgboost = predictXGBoost(params);
    const mlp = predictMLP(params);
    const consensusP50 = (qrf.p50 + xgboost.p50 + mlp.p50) / 3;
    const avgP10 = (qrf.p10 + xgboost.p10 + mlp.p10) / 3;
    const avgP90 = (qrf.p90 + xgboost.p90 + mlp.p90) / 3;

    return { qrf, xgboost, mlp, consensusP50, avgP10, avgP90 };
  }

  function predictSingleModel(modelKey, params) {
    if (modelKey === "xgboost") return predictXGBoost(params);
    if (modelKey === "mlp") return predictMLP(params);
    return predictQRF(params);
  }

  /* =========================================================================
     3. FORMATTER ANGKA & STATUS GEOTEKNIK
     ========================================================================= */
  function fmt(num, dec = 2) {
    return Number(num).toLocaleString("id-ID", {
      minimumFractionDigits: dec,
      maximumFractionDigits: dec
    });
  }

  function evaluateDesignStatus(p50, p10) {
    if (p50 < FK_THRESHOLD) {
      return {
        code: "danger",
        badgeClass: "badge-danger",
        label: "TIDAK MEMENUHI (< 1,30)",
        bannerTitle: "TIDAK MEMENUHI KRITERIA DESAIN (FK < 1,30)"
      };
    }
    if (p10 < FK_THRESHOLD) {
      return {
        code: "warn",
        badgeClass: "badge-warn",
        label: "MEMENUHI (P10 < 1,30)",
        bannerTitle: "MEMENUHI MEDIAN, RISIKO KUANTIL BAWAH (P10 < 1,30)"
      };
    }
    return {
      code: "safe",
      badgeClass: "badge-safe",
      label: "MEMENUHI (FK ≥ 1,30)",
      bannerTitle: "MEMENUHI KRITERIA DESAIN (FK ≥ 1,30)"
    };
  }

  /* =========================================================================
     4. NAVIGASI TAB & KONTROL INPUT TUNGGAL
     ========================================================================= */
  function initTabs() {
    const tabBtns = document.querySelectorAll(".tab-btn");
    const panels = document.querySelectorAll(".tab-panel");

    tabBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        tabBtns.forEach((b) => b.classList.remove("active"));
        panels.forEach((p) => p.classList.remove("active"));
        btn.classList.add("active");
        const targetId = btn.getAttribute("data-tab");
        document.getElementById(targetId).classList.add("active");

        // Render ulang grafik saat tab menjadi terlihat agar dimensi canvas akurat
        if (targetId === "tab-single") renderSingleCharts();
        if (targetId === "tab-eval") renderEvalTab();
        if (targetId === "tab-shap") renderShapTab();
        if (targetId === "tab-design") renderDesignTab();
      });
    });
  }

  function getCurrentParams() {
    const params = {};
    FEATURE_KEYS.forEach((key) => {
      const el = document.getElementById(`inp_${key}`);
      params[key] = parseFloat(el.value) || DEFAULT_PARAMS[key];
    });
    return params;
  }

  function setParams(obj) {
    FEATURE_KEYS.forEach((key) => {
      if (obj[key] !== undefined) {
        const inp = document.getElementById(`inp_${key}`);
        const rng = document.getElementById(`rng_${key}`);
        inp.value = obj[key];
        if (rng) rng.value = obj[key];
      }
    });
    updateSinglePrediction();
  }

  function initSingleInputs() {
    FEATURE_KEYS.forEach((key) => {
      const rng = document.getElementById(`rng_${key}`);
      const inp = document.getElementById(`inp_${key}`);

      rng.addEventListener("input", () => {
        inp.value = rng.value;
        updateSinglePrediction();
      });

      inp.addEventListener("input", () => {
        if (inp.value !== "") {
          rng.value = inp.value;
          updateSinglePrediction();
        }
      });
    });

    document.getElementById("btnResetParams").addEventListener("click", () => {
      setParams(DEFAULT_PARAMS);
    });

    document.querySelectorAll(".preset-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        const key = chip.getAttribute("data-preset");
        if (PRESETS[key]) setParams(PRESETS[key]);
      });
    });
  }

  let latestSingleOutput = null;

  function updateSinglePrediction() {
    const t0 = performance.now();
    const params = getCurrentParams();
    const res = predictAllModels(params);
    const t1 = performance.now();
    latestSingleOutput = { params, res };

    document.getElementById("inferenceLatency").textContent =
      `Waktu inferensi: ${fmt(Math.max(0.1, t1 - t0), 2)} ms`;

    // Update Banner Utama
    const banner = document.getElementById("designStatusBanner");
    const overallStatus = evaluateDesignStatus(res.consensusP50, res.avgP10);
    banner.className = `status-banner status-${overallStatus.code}`;
    document.getElementById("statusBadge").textContent = overallStatus.bannerTitle;
    document.getElementById("statusHeadline").textContent =
      `Median Konsensus FK (P50) = ${fmt(res.consensusP50, 2)}`;

    if (overallStatus.code === "danger") {
      document.getElementById("statusSubtext").textContent =
        "PERINGATAN REKAYASA: FK berada di bawah ambang desain 1,30. Pertimbangkan melandaikan sudut lereng (α), menurunkan tinggi (H), atau memperbaiki drainase (ru).";
    } else if (overallStatus.code === "warn") {
      document.getElementById("statusSubtext").textContent =
        "Median FK memenuhi ≥ 1,30, namun batas bawah kuantil P10 jatuh di bawah 1,30 (probabilitas kegagalan kriteria > 10% akibat variasi parameter batuan).";
    } else {
      document.getElementById("statusSubtext").textContent =
        "Seluruh kuantil P10–P90 berada di atas ambang kriteria desain FK ≥ 1,30.";
    }

    document.getElementById("kpiRange").textContent = `${fmt(res.avgP10, 2)} – ${fmt(res.avgP90, 2)}`;

    // Update 3 Kartu Model & Tabel
    const modelsList = [
      { key: "qrf", name: "Quantile Random Forest (QRF)", data: res.qrf },
      { key: "xgboost", name: "XGBoost Quantile", data: res.xgboost },
      { key: "mlp", name: "MLP Quantile", data: res.mlp }
    ];

    const cardsContainer = document.getElementById("modelPredictionCards");
    const tbody = document.getElementById("singleResultBody");
    cardsContainer.innerHTML = "";
    tbody.innerHTML = "";

    modelsList.forEach((m) => {
      const st = evaluateDesignStatus(m.data.p50, m.data.p10);
      const isUnsafe = m.data.p50 < FK_THRESHOLD;

      // Card
      const card = document.createElement("div");
      card.className = `m-card ${isUnsafe ? "is-unsafe" : "is-safe"}`;
      card.innerHTML = `
        <div class="m-card-head">
          <span class="m-card-title">${m.name}</span>
          <span class="badge ${st.badgeClass}">${st.label}</span>
        </div>
        <div class="m-card-p50" style="color:${isUnsafe ? "var(--danger)" : "var(--text-primary)"}">
          FK ${fmt(m.data.p50, 2)} <small style="font-size:12px;font-weight:500;color:var(--text-muted)">(P50)</small>
        </div>
        <div class="m-card-quantiles">
          <span class="${m.data.p10 < FK_THRESHOLD ? "cell-danger" : ""}">P10: ${fmt(m.data.p10, 2)}</span>
          <span>P50: ${fmt(m.data.p50, 2)}</span>
          <span class="${m.data.p90 < FK_THRESHOLD ? "cell-danger" : ""}">P90: ${fmt(m.data.p90, 2)}</span>
        </div>
      `;
      cardsContainer.appendChild(card);

      // Table Row
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong>${m.name}</strong></td>
        <td class="num ${m.data.p10 < FK_THRESHOLD ? "cell-danger" : ""}">${fmt(m.data.p10, 3)}</td>
        <td class="num ${m.data.p50 < FK_THRESHOLD ? "cell-danger" : "cell-safe"}">${fmt(m.data.p50, 3)}</td>
        <td class="num ${m.data.p90 < FK_THRESHOLD ? "cell-danger" : ""}">${fmt(m.data.p90, 3)}</td>
        <td class="num">${fmt(m.data.p90 - m.data.p10, 3)}</td>
        <td><span class="badge ${st.badgeClass}">${st.label}</span></td>
      `;
      tbody.appendChild(tr);
    });

    renderSingleCharts();
    if (document.getElementById("tab-design").classList.contains("active")) {
      renderDesignTab();
    }
  }

  /* =========================================================================
     5. UTILITY CANVAS RENDERING & TOOLTIP INTERAKTIF
     ========================================================================= */
  function setupHiDPICanvas(canvasId) {
    const canvas = document.getElementById(canvasId);
    if (!canvas || !canvas.parentElement) return null;
    const rect = canvas.parentElement.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;

    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, rect.width, rect.height);
    chartHitRegions[canvasId] = [];
    return { canvas, ctx, width: rect.width, height: rect.height };
  }

  function registerTooltipEvents() {
    const tooltip = document.getElementById("chartTooltip");
    document.querySelectorAll("canvas").forEach((canvas) => {
      canvas.addEventListener("mousemove", (e) => {
        const regions = chartHitRegions[canvas.id] || [];
        const rect = canvas.getBoundingClientRect();
        const mx = e.clientX - rect.left;
        const my = e.clientY - rect.top;

        let found = null;
        for (let i = regions.length - 1; i >= 0; i--) {
          const r = regions[i];
          if (r.type === "circle") {
            const dist = Math.hypot(mx - r.x, my - r.y);
            if (dist <= (r.r || 7)) {
              found = r;
              break;
            }
          } else if (mx >= r.x && mx <= r.x + r.w && my >= r.y && my <= r.y + r.h) {
            found = r;
            break;
          }
        }

        if (found) {
          tooltip.innerHTML = found.html;
          tooltip.classList.remove("hidden");
          tooltip.style.left = `${Math.min(window.innerWidth - 290, e.clientX + 14)}px`;
          tooltip.style.top = `${Math.max(10, e.clientY - 28)}px`;
        } else {
          tooltip.classList.add("hidden");
        }
      });

      canvas.addEventListener("mouseleave", () => {
        tooltip.classList.add("hidden");
      });
    });

    // Tombol Ekspor PNG per Grafik
    document.querySelectorAll(".export-png-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.getAttribute("data-canvas");
        const canvas = document.getElementById(cid);
        if (!canvas) return;
        const link = document.createElement("a");
        link.download = `${cid}_${new Date().toISOString().slice(0, 10)}.png`;
        link.href = canvas.toDataURL("image/png");
        link.click();
      });
    });
  }

  /* =========================================================================
     6. GRAFIK TAB 1: INTERVAL KUANTIL & SENSITIVITAS LOKAL
     ========================================================================= */
  function renderSingleCharts() {
    if (!latestSingleOutput) return;
    renderQuantileCompareChart(latestSingleOutput.res);
    renderLocalSensitivityChart(latestSingleOutput.params, latestSingleOutput.res.consensusP50);
  }

  function renderQuantileCompareChart(res) {
    const setup = setupHiDPICanvas("canvasQuantileCompare");
    if (!setup) return;
    const { ctx, width, height } = setup;

    const pad = { top: 24, right: 24, bottom: 42, left: 52 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const items = [
      { label: "QRF", color: "#1d4ed8", ...res.qrf },
      { label: "XGBoost", color: "#0f766e", ...res.xgboost },
      { label: "MLP", color: "#6d28d9", ...res.mlp }
    ];

    const allVals = items.flatMap((d) => [d.p10, d.p90]).concat([FK_THRESHOLD, 0.8]);
    const yMin = Math.max(0, Math.floor((Math.min(...allVals) - 0.1) * 10) / 10);
    const yMax = Math.ceil((Math.max(...allVals) + 0.15) * 10) / 10;
    const toY = (v) => pad.top + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // Grid Y
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";

    const steps = 5;
    for (let i = 0; i <= steps; i++) {
      const val = yMin + ((yMax - yMin) * i) / steps;
      const y = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(fmt(val, 2), pad.left - 8, y + 4);
    }

    // Garis Ambang FK = 1,30
    const yThresh = toY(FK_THRESHOLD);
    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yThresh);
    ctx.lineTo(pad.left + plotW, yThresh);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#dc2626";
    ctx.textAlign = "left";
    ctx.font = "bold 11px ui-monospace, monospace";
    ctx.fillText("Ambang FK = 1,30", pad.left + 6, yThresh - 6);

    // Gambar Interval P10 - P90 & Titik P50
    const colW = plotW / items.length;
    items.forEach((item, idx) => {
      const cx = pad.left + colW * (idx + 0.5);
      const y10 = toY(item.p10);
      const y50 = toY(item.p50);
      const y90 = toY(item.p90);

      // Pita Interval P10-P90
      ctx.fillStyle = item.p50 < FK_THRESHOLD ? "rgba(220,38,38,0.16)" : "rgba(29,78,216,0.14)";
      ctx.fillRect(cx - 22, y90, 44, Math.max(2, y10 - y90));

      // Garis Vertikal Whisker
      ctx.strokeStyle = item.p50 < FK_THRESHOLD ? "#dc2626" : item.color;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(cx, y90);
      ctx.lineTo(cx, y10);
      ctx.stroke();

      // Cap P90 & P10
      [y90, y10].forEach((yc) => {
        ctx.beginPath();
        ctx.moveTo(cx - 12, yc);
        ctx.lineTo(cx + 12, yc);
        ctx.stroke();
      });

      // Titik Median P50
      ctx.fillStyle = item.p50 < FK_THRESHOLD ? "#dc2626" : item.color;
      ctx.beginPath();
      ctx.arc(cx, y50, 6.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Label X & Nilai
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(item.label, cx, height - 14);
      ctx.font = "bold 11px ui-monospace, monospace";
      ctx.fillText(`P50: ${fmt(item.p50, 2)}`, cx, y90 - 8);

      chartHitRegions["canvasQuantileCompare"].push({
        type: "rect",
        x: cx - 26,
        y: y90 - 10,
        w: 52,
        h: y10 - y90 + 20,
        html: `<strong>${item.label}</strong><br>P90: ${fmt(item.p90, 3)}<br>P50: ${fmt(item.p50, 3)}<br>P10: ${fmt(item.p10, 3)}`
      });
    });
  }

  function renderLocalSensitivityChart(baseParams, baseFK) {
    const setup = setupHiDPICanvas("canvasLocalSensitivity");
    if (!setup) return;
    const { ctx, width, height } = setup;

    const pad = { top: 20, right: 24, bottom: 32, left: 68 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    // Hitung perubahan FK saat tiap parameter diubah -20% dan +20%
    const deltas = FEATURE_KEYS.map((key) => {
      const pLow = { ...baseParams, [key]: Math.max(0.01, baseParams[key] * 0.8) };
      const pHigh = { ...baseParams, [key]: baseParams[key] * 1.2 };
      const fkLow = predictAllModels(pLow).consensusP50 - baseFK;
      const fkHigh = predictAllModels(pHigh).consensusP50 - baseFK;
      return { key, fkLow, fkHigh, swing: Math.abs(fkHigh - fkLow) };
    }).sort((a, b) => b.swing - a.swing);

    const maxAbs = Math.max(
      0.08,
      ...deltas.flatMap((d) => [Math.abs(d.fkLow), Math.abs(d.fkHigh)])
    );
    const toX = (delta) => pad.left + plotW / 2 + (delta / maxAbs) * (plotW / 2);
    const zeroX = toX(0);

    // Garis nol vertikal
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(zeroX, pad.top);
    ctx.lineTo(zeroX, pad.top + plotH);
    ctx.stroke();

    const rowH = plotH / deltas.length;
    deltas.forEach((d, idx) => {
      const cy = pad.top + rowH * (idx + 0.5);
      const barH = Math.min(16, rowH * 0.62);

      // Bar +20% (Biru/Hijau jika naik, Merah jika turun)
      const xHigh = toX(d.fkHigh);
      ctx.fillStyle = d.fkHigh >= 0 ? "#059669" : "#dc2626";
      ctx.fillRect(Math.min(zeroX, xHigh), cy - barH / 2, Math.abs(xHigh - zeroX), barH);

      // Bar -20% (Transparan / Abu-biru)
      const xLow = toX(d.fkLow);
      ctx.fillStyle = "rgba(59, 130, 246, 0.35)";
      ctx.fillRect(Math.min(zeroX, xLow), cy - barH / 2, Math.abs(xLow - zeroX), barH);

      // Label Parameter
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 11.5px ui-monospace, monospace";
      ctx.textAlign = "right";
      ctx.fillText(d.key === "alpha" ? "α" : d.key, pad.left - 10, cy + 4);

      chartHitRegions["canvasLocalSensitivity"].push({
        type: "rect",
        x: pad.left,
        y: cy - rowH / 2,
        w: plotW,
        h: rowH,
        html: `<strong>Parameter ${d.key}</strong><br>+20% nilai &rarr; &Delta;FK: ${d.fkHigh >= 0 ? "+" : ""}${fmt(d.fkHigh, 3)}<br>-20% nilai &rarr; &Delta;FK: ${d.fkLow >= 0 ? "+" : ""}${fmt(d.fkLow, 3)}`
      });
    });

    ctx.fillStyle = "#64748b";
    ctx.font = "11px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("← Menurunkan FK          ΔFK (Variasi ±20%)          Menaikkan FK →", pad.left + plotW / 2, height - 8);
  }

  /* =========================================================================
     7. TAB 2: PREDIKSI BATCH CSV & EKSPOR HASIL
     ========================================================================= */
  function parseCsvText(text) {
    const clean = text.replace(/^\uFEFF/, "").trim();
    const lines = clean.split(/\r?\n/).filter((l) => l.trim().length > 0);
    if (lines.length < 2) return { rows: [], warnings: ["File CSV kosong atau tidak memiliki baris data."] };

    // Deteksi otomatis delimiter koma atau titik koma
    const sep = (lines[0].match(/;/g) || []).length > (lines[0].match(/,/g) || []).length ? ";" : ",";
    const headers = lines[0].split(sep).map((h) => h.trim().toLowerCase());

    const aliasMap = {
      gsi: "GSI",
      ucs: "UCS",
      sigmaci: "UCS",
      mi: "mi",
      y: "y",
      gamma: "y",
      d: "D",
      ru: "ru",
      h: "H",
      alpha: "alpha",
      "α": "alpha",
      sudut: "alpha"
    };

    const colIndex = {};
    headers.forEach((h, idx) => {
      if (aliasMap[h]) colIndex[aliasMap[h]] = idx;
    });

    const missing = FEATURE_KEYS.filter((k) => colIndex[k] === undefined);
    if (missing.length > 0) {
      return {
        rows: [],
        warnings: [`Kolom wajib tidak ditemukan: ${missing.join(", ")}. Pastikan header berisi: GSI, UCS, mi, y, D, ru, H, alpha.`]
      };
    }

    const rows = [];
    const warnings = [];

    for (let i = 1; i < lines.length; i++) {
      const cells = lines[i].split(sep).map((c) => c.trim().replace(",", "."));
      const item = { _rowNum: i };
      let valid = true;

      for (const key of FEATURE_KEYS) {
        const val = parseFloat(cells[colIndex[key]]);
        if (Number.isNaN(val)) {
          valid = false;
          warnings.push(`Baris ${i}: nilai '${key}' tidak valid dan dilewati.`);
          break;
        }
        item[key] = val;
      }

      if (valid) {
        item.pred = predictAllModels(item);
        rows.push(item);
      }
    }

    return { rows, warnings };
  }

  function processBatchCsv(text) {
    const { rows, warnings } = parseCsvText(text);
    batchResults = rows;

    const warnBox = document.getElementById("batchWarningBox");
    if (warnings.length > 0) {
      warnBox.textContent = warnings.slice(0, 4).join(" | ");
      warnBox.classList.remove("hidden");
    } else {
      warnBox.classList.add("hidden");
    }

    const summaryBar = document.getElementById("batchSummaryBar");
    if (rows.length === 0) {
      summaryBar.classList.add("hidden");
      renderBatchTable();
      return;
    }

    const safeCount = rows.filter((r) => r.pred.consensusP50 >= FK_THRESHOLD).length;
    const unsafeCount = rows.length - safeCount;

    document.getElementById("batchTotalCount").textContent = rows.length;
    document.getElementById("batchSafeCount").textContent = safeCount;
    document.getElementById("batchUnsafeCount").textContent = unsafeCount;
    summaryBar.classList.remove("hidden");

    renderBatchTable();
  }

  function renderBatchTable() {
    const tbody = document.getElementById("batchResultBody");
    const filter = document.getElementById("batchFilterSelect").value;

    const filtered = batchResults.filter((r) => {
      if (filter === "unsafe") return r.pred.consensusP50 < FK_THRESHOLD;
      if (filter === "safe") return r.pred.consensusP50 >= FK_THRESHOLD;
      return true;
    });

    if (filtered.length === 0) {
      tbody.innerHTML = `<tr><td colspan="13" class="empty-cell">Tidak ada baris data yang sesuai filter saat ini.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((r) => {
        const st = evaluateDesignStatus(r.pred.consensusP50, r.pred.avgP10);
        const fmtTriplet = (q) =>
          `<span class="${q.p50 < FK_THRESHOLD ? "cell-danger" : ""}">${fmt(q.p10, 2)} / <strong>${fmt(q.p50, 2)}</strong> / ${fmt(q.p90, 2)}</span>`;

        return `
          <tr>
            <td>${r._rowNum}</td>
            <td class="num">${fmt(r.GSI, 1)}</td>
            <td class="num">${fmt(r.UCS, 1)}</td>
            <td class="num">${fmt(r.mi, 1)}</td>
            <td class="num">${fmt(r.y, 1)}</td>
            <td class="num">${fmt(r.D, 2)}</td>
            <td class="num">${fmt(r.ru, 2)}</td>
            <td class="num">${fmt(r.H, 1)}</td>
            <td class="num">${fmt(r.alpha, 1)}</td>
            <td class="num">${fmtTriplet(r.pred.qrf)}</td>
            <td class="num">${fmtTriplet(r.pred.xgboost)}</td>
            <td class="num">${fmtTriplet(r.pred.mlp)}</td>
            <td><span class="badge ${st.badgeClass}">${st.label}</span></td>
          </tr>
        `;
      })
      .join("");
  }

  function initBatchEvents() {
    const fileInput = document.getElementById("batchCsvInput");
    const dropzone = document.getElementById("batchDropzone");

    fileInput.addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => processBatchCsv(ev.target.result);
      reader.readAsText(file);
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    });

    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      const file = e.dataTransfer.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => processBatchCsv(ev.target.result);
      reader.readAsText(file);
    });

    document.getElementById("batchFilterSelect").addEventListener("change", renderBatchTable);

    // Contoh Batch Bawaan (12 Geometri)
    document.getElementById("btnLoadSampleBatch").addEventListener("click", () => {
      const sampleCsv = [
        "GSI,UCS,mi,y,D,ru,H,alpha",
        "45,35,12,24.5,0.50,0.20,30,50",
        "62,70,17,25.8,0.20,0.10,35,45",
        "30,18,8,24.0,0.80,0.35,50,60",
        "52,48,14,25.0,0.35,0.15,40,48",
        "25,15,7,23.5,0.90,0.40,65,65",
        "70,95,20,26.5,0.10,0.05,45,52",
        "40,28,11,24.8,0.60,0.25,38,55",
        "58,60,16,25.2,0.30,0.12,60,42",
        "35,24,10,25.0,0.70,0.30,28,58",
        "48,42,13,24.6,0.45,0.18,52,46",
        "28,20,9,26.0,0.75,0.28,42,62",
        "65,80,18,26.2,0.15,0.08,75,40"
      ].join("\n");
      processBatchCsv(sampleCsv);
    });

    // Unduh Hasil Batch CSV
    document.getElementById("btnExportBatchCsv").addEventListener("click", () => {
      if (!batchResults.length) return;
      const sep = document.getElementById("csvDelimiterSelect").value;
      const headers = [
        "No", "GSI", "UCS_MPa", "mi", "y_kNm3", "D", "ru", "H_m", "alpha_deg",
        "QRF_P10", "QRF_P50", "QRF_P90",
        "XGB_P10", "XGB_P50", "XGB_P90",
        "MLP_P10", "MLP_P50", "MLP_P90",
        "Konsensus_P50", "Status_Kriteria_FK_1_30"
      ];

      const lines = [headers.join(sep)];
      batchResults.forEach((r) => {
        const status = r.pred.consensusP50 >= FK_THRESHOLD ? "MEMENUHI (>=1.30)" : "TIDAK MEMENUHI (<1.30)";
        const vals = [
          r._rowNum, r.GSI, r.UCS, r.mi, r.y, r.D, r.ru, r.H, r.alpha,
          r.pred.qrf.p10.toFixed(4), r.pred.qrf.p50.toFixed(4), r.pred.qrf.p90.toFixed(4),
          r.pred.xgboost.p10.toFixed(4), r.pred.xgboost.p50.toFixed(4), r.pred.xgboost.p90.toFixed(4),
          r.pred.mlp.p10.toFixed(4), r.pred.mlp.p50.toFixed(4), r.pred.mlp.p90.toFixed(4),
          r.pred.consensusP50.toFixed(4), status
        ];
        lines.push(vals.join(sep));
      });

      const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `hasil_prediksi_fk_lereng_${new Date().toISOString().slice(0, 10)}.csv`;
      a.click();
      URL.revokeObjectURL(url);
    });
  }

  /* =========================================================================
     8. TAB 3: EVALUASI 5-FOLD CROSS-VALIDATION
     ========================================================================= */
  function computeEvalSummary() {
    const folds = bundle.evaluation.folds;
    const modelKeys = ["qrf", "xgboost", "mlp"];
    const names = { qrf: "Quantile Random Forest (QRF)", xgboost: "XGBoost Quantile", mlp: "MLP Quantile" };

    return modelKeys.map((mk) => {
      const sub = folds.filter((f) => f.model === mk);
      const stats = (prop) => {
        const arr = sub.map((s) => s[prop]);
        const mean = arr.reduce((a, b) => a + b, 0) / arr.length;
        const sd = Math.sqrt(arr.reduce((a, b) => a + Math.pow(b - mean, 2), 0) / arr.length);
        return { mean, sd };
      };
      return {
        model: mk,
        name: names[mk],
        r2: stats("r2"),
        rmse: stats("rmse"),
        mae: stats("mae"),
        picp: stats("picp")
      };
    });
  }

  function renderEvalTab() {
    const filter = document.getElementById("evalFoldFilter").value;
    const tbody = document.getElementById("evalMetricsBody");
    const names = { qrf: "Quantile Random Forest (QRF)", xgboost: "XGBoost Quantile", mlp: "MLP Quantile" };
    const summary = computeEvalSummary();

    if (filter === "summary") {
      tbody.innerHTML = summary
        .map((s) => {
          const picpPct = s.picp.mean * 100;
          const calibNote =
            Math.abs(picpPct - 80) <= 2.5
              ? `<span class="badge badge-safe">Terkalibrasi Baik (~80%)</span>`
              : `<span class="badge badge-warn">Sedikit Konservatif (${fmt(picpPct, 1)}%)</span>`;
          return `
            <tr>
              <td><strong>${s.name}</strong></td>
              <td>Mean &plusmn; SD (5-Fold)</td>
              <td class="num">${fmt(s.r2.mean, 3)} &plusmn; ${fmt(s.r2.sd, 3)}</td>
              <td class="num">${fmt(s.rmse.mean, 3)} &plusmn; ${fmt(s.rmse.sd, 3)}</td>
              <td class="num">${fmt(s.mae.mean, 3)} &plusmn; ${fmt(s.mae.sd, 3)}</td>
              <td class="num"><strong>${fmt(picpPct, 1)}%</strong> &plusmn; ${fmt(s.picp.sd * 100, 1)}%</td>
              <td>${calibNote}</td>
            </tr>
          `;
        })
        .join("");
    } else {
      const rows = bundle.evaluation.folds.filter((f) => filter === "all_folds" || String(f.fold) === filter);
      tbody.innerHTML = rows
        .map((r) => {
          const picpPct = r.picp * 100;
          return `
            <tr>
              <td><strong>${names[r.model] || r.model}</strong></td>
              <td>Fold ${r.fold}</td>
              <td class="num">${fmt(r.r2, 3)}</td>
              <td class="num">${fmt(r.rmse, 3)}</td>
              <td class="num">${fmt(r.mae, 3)}</td>
              <td class="num">${fmt(picpPct, 1)}%</td>
              <td><span class="badge ${Math.abs(picpPct - 80) <= 3 ? "badge-safe" : "badge-warn"}">Target 80,0%</span></td>
            </tr>
          `;
        })
        .join("");
    }

    renderEvalCharts(summary);
  }

  function renderEvalCharts(summary) {
    // Chart 1: R2 & PICP
    const s1 = setupHiDPICanvas("canvasEvalAccuracy");
    if (s1) {
      const { ctx, width, height } = s1;
      const pad = { top: 26, right: 20, bottom: 42, left: 48 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const toY = (v) => pad.top + plotH - ((v - 0.6) / 0.4) * plotH;
      ctx.strokeStyle = "#e2e8f0";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";

      [0.6, 0.7, 0.8, 0.9, 1.0].forEach((v) => {
        const y = toY(v);
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(pad.left + plotW, y);
        ctx.stroke();
        ctx.fillText(fmt(v, 2), pad.left - 6, y + 4);
      });

      // Target PICP = 0.80
      const y80 = toY(0.8);
      ctx.save();
      ctx.strokeStyle = "#d97706";
      ctx.setLineDash([5, 4]);
      ctx.beginPath();
      ctx.moveTo(pad.left, y80);
      ctx.lineTo(pad.left + plotW, y80);
      ctx.stroke();
      ctx.restore();

      const grpW = plotW / summary.length;
      summary.forEach((m, i) => {
        const cx = pad.left + grpW * (i + 0.5);
        const yR2 = toY(m.r2.mean);
        const yPicp = toY(m.picp.mean);

        ctx.fillStyle = "#1d4ed8";
        ctx.fillRect(cx - 26, yR2, 22, pad.top + plotH - yR2);

        ctx.fillStyle = "#059669";
        ctx.fillRect(cx + 4, yPicp, 22, pad.top + plotH - yPicp);

        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 11.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText(m.model.toUpperCase(), cx, height - 14);

        chartHitRegions["canvasEvalAccuracy"].push({
          type: "rect",
          x: cx - 30,
          y: pad.top,
          w: 60,
          h: plotH,
          html: `<strong>${m.name}</strong><br>R&sup2;: ${fmt(m.r2.mean, 3)}<br>PICP: ${fmt(m.picp.mean * 100, 1)}%`
        });
      });

      ctx.font = "11px sans-serif";
      ctx.textAlign = "left";
      ctx.fillStyle = "#1d4ed8";
      ctx.fillText("■ R²", pad.left + 8, 16);
      ctx.fillStyle = "#059669";
      ctx.fillText("■ PICP (P10–P90)", pad.left + 55, 16);
    }

    // Chart 2: RMSE per Fold (Line Chart)
    const s2 = setupHiDPICanvas("canvasEvalFolds");
    if (s2) {
      const { ctx, width, height } = s2;
      const pad = { top: 26, right: 20, bottom: 42, left: 52 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const folds = bundle.evaluation.folds;
      const maxErr = Math.max(0.08, ...folds.map((f) => f.rmse)) * 1.1;
      const toY = (v) => pad.top + plotH - (v / maxErr) * plotH;
      const toX = (foldNum) => pad.left + ((foldNum - 1) / 4) * plotW;

      ctx.strokeStyle = "#e2e8f0";
      ctx.font = "11px ui-monospace, monospace";
      ctx.fillStyle = "#64748b";
      ctx.textAlign = "right";

      for (let i = 0; i <= 4; i++) {
        const v = (maxErr * i) / 4;
        const y = toY(v);
        ctx.beginPath();
        ctx.moveTo(pad.left, y);
        ctx.lineTo(pad.left + plotW, y);
        ctx.stroke();
        ctx.fillText(fmt(v, 3), pad.left - 6, y + 4);
      }

      for (let f = 1; f <= 5; f++) {
        ctx.textAlign = "center";
        ctx.fillText(`Fold ${f}`, toX(f), height - 14);
      }

      const series = [
        { key: "qrf", label: "QRF", color: "#1d4ed8" },
        { key: "xgboost", label: "XGB", color: "#059669" },
        { key: "mlp", label: "MLP", color: "#6d28d9" }
      ];

      series.forEach((ser, sIdx) => {
        const pts = folds.filter((f) => f.model === ser.key).sort((a, b) => a.fold - b.fold);
        ctx.strokeStyle = ser.color;
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        pts.forEach((p, idx) => {
          const x = toX(p.fold);
          const y = toY(p.rmse);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        pts.forEach((p) => {
          const x = toX(p.fold);
          const y = toY(p.rmse);
          ctx.fillStyle = ser.color;
          ctx.beginPath();
          ctx.arc(x, y, 4.5, 0, Math.PI * 2);
          ctx.fill();

          chartHitRegions["canvasEvalFolds"].push({
            type: "circle",
            x,
            y,
            r: 8,
            html: `<strong>${ser.label} — Fold ${p.fold}</strong><br>RMSE: ${fmt(p.rmse, 3)}<br>MAE: ${fmt(p.mae, 3)}`
          });
        });

        ctx.fillStyle = ser.color;
        ctx.textAlign = "left";
        ctx.font = "bold 11px sans-serif";
        ctx.fillText(`● ${ser.label} (RMSE)`, pad.left + sIdx * 95, 16);
      });
    }
  }

  /* =========================================================================
     9. TAB 4: INTERPRETASI SHAP (BAR & BEESWARM)
     ========================================================================= */
  function renderShapTab() {
    const modelKey = document.getElementById("shapModelSelect").value;
    const shapObj = bundle.shap[modelKey] || bundle.shap.qrf;

    const ordered = Object.keys(shapObj)
      .map((k) => ({ key: k, ...shapObj[k] }))
      .sort((a, b) => b.mean_abs - a.mean_abs);

    // 1. SHAP Bar Plot
    const sBar = setupHiDPICanvas("canvasShapBar");
    if (sBar) {
      const { ctx, width, height } = sBar;
      const pad = { top: 18, right: 44, bottom: 34, left: 72 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const maxVal = Math.max(0.3, ...ordered.map((d) => d.mean_abs)) * 1.1;
      const rowH = plotH / ordered.length;

      ordered.forEach((d, idx) => {
        const cy = pad.top + rowH * (idx + 0.5);
        const barH = Math.min(20, rowH * 0.62);
        const w = (d.mean_abs / maxVal) * plotW;

        ctx.fillStyle = "#1d4ed8";
        ctx.fillRect(pad.left, cy - barH / 2, w, barH);

        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 12px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(d.key === "alpha" ? "α" : d.key, pad.left - 10, cy + 4);

        ctx.textAlign = "left";
        ctx.font = "11px ui-monospace, monospace";
        ctx.fillText(fmt(d.mean_abs, 3), pad.left + w + 6, cy + 4);

        chartHitRegions["canvasShapBar"].push({
          type: "rect",
          x: pad.left,
          y: cy - rowH / 2,
          w: plotW,
          h: rowH,
          html: `<strong>Fitur: ${d.key}</strong><br>Mean |SHAP|: ${fmt(d.mean_abs, 4)}`
        });
      });

      ctx.fillStyle = "#64748b";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Mean |SHAP Value| (Dampak Rata-rata terhadap FK)", pad.left + plotW / 2, height - 8);
    }

    // 2. SHAP Beeswarm Plot
    const sBee = setupHiDPICanvas("canvasShapBeeswarm");
    if (sBee) {
      const { ctx, width, height } = sBee;
      const pad = { top: 18, right: 24, bottom: 34, left: 72 };
      const plotW = width - pad.left - pad.right;
      const plotH = height - pad.top - pad.bottom;

      const allShap = ordered.flatMap((d) => d.points.map((p) => p[0]));
      const maxAbs = Math.max(0.45, ...allShap.map(Math.abs)) * 1.08;
      const toX = (v) => pad.left + plotW / 2 + (v / maxAbs) * (plotW / 2);
      const zeroX = toX(0);

      ctx.strokeStyle = "#94a3b8";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(zeroX, pad.top);
      ctx.lineTo(zeroX, pad.top + plotH);
      ctx.stroke();
      ctx.setLineDash([]);

      const rowH = plotH / ordered.length;
      ordered.forEach((d, idx) => {
        const cy = pad.top + rowH * (idx + 0.5);

        ctx.fillStyle = "#0f172a";
        ctx.font = "bold 12px ui-monospace, monospace";
        ctx.textAlign = "right";
        ctx.fillText(d.key === "alpha" ? "α" : d.key, pad.left - 10, cy + 4);

        d.points.forEach((pt, pIdx) => {
          const [shapVal, featNorm] = pt;
          const x = toX(shapVal);
          const jitter = ((pIdx % 3) - 1) * 4.5;
          const y = cy + jitter;

          // Interpolasi warna Biru (rendah=0) -> Ungu -> Merah (tinggi=1)
          const r = Math.round(37 + featNorm * 183);
          const g = Math.round(99 - featNorm * 61);
          const b = Math.round(235 - featNorm * 197);

          ctx.fillStyle = `rgb(${r},${g},${b})`;
          ctx.beginPath();
          ctx.arc(x, y, 4.5, 0, Math.PI * 2);
          ctx.fill();

          chartHitRegions["canvasShapBeeswarm"].push({
            type: "circle",
            x,
            y,
            r: 7,
            html: `<strong>${d.key}</strong><br>Nilai SHAP: ${shapVal >= 0 ? "+" : ""}${fmt(shapVal, 3)}<br>Nilai Fitur Relatif: ${Math.round(featNorm * 100)}%`
          });
        });
      });

      ctx.fillStyle = "#64748b";
      ctx.font = "11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Nilai SHAP (Kontribusi Negatif vs Positif terhadap FK)", pad.left + plotW / 2, height - 8);
    }

    // Ringkasan Otomatis Geoteknik
    const top3 = ordered.slice(0, 3).map((d) => (d.key === "alpha" ? "Sudut Lereng (α)" : d.key));
    document.getElementById("shapInsightBox").innerHTML = `
      <strong>Interpretasi Geoteknik (${modelKey.toUpperCase()}):</strong>
      Tiga faktor paling dominan yang mengendalikan kestabilan lereng adalah <strong>${top3.join(", ")}</strong>.
      Nilai <strong>GSI</strong> dan <strong>UCS</strong> yang tinggi memberikan kontribusi SHAP positif (menaikkan FK),
      sedangkan peningkatan <strong>α</strong>, <strong>H</strong>, faktor gangguan peledakan (<strong>D</strong>), dan tekanan air pori (<strong>r<sub>u</sub></strong>) menggeser nilai SHAP ke arah negatif (menurunkan FK).
    `;
  }

  /* =========================================================================
     10. TAB 5: SLOPE DESIGN CURVE (H vs α DENGAN AMBANG FK ≥ 1,30)
     ========================================================================= */
  function renderDesignTab() {
    const baseParams = getCurrentParams();
    const modelKey = document.getElementById("designModelSelect").value;
    const mode = document.getElementById("designModeSelect").value;

    document.getElementById("designActiveContext").textContent =
      `Parameter Massa Batuan Aktif: GSI=${baseParams.GSI} | UCS=${baseParams.UCS} MPa | mi=${baseParams.mi} | y=${baseParams.y} kN/m³ | D=${baseParams.D} | ru=${baseParams.ru} | Titik Aktif: H=${baseParams.H} m, α=${baseParams.alpha}°`;

    const setup = setupHiDPICanvas("canvasDesignCurve");
    if (!setup) return;
    const { ctx, width, height } = setup;

    if (mode === "contour_2d") {
      renderDesignContour2D(ctx, width, height, baseParams, modelKey);
      return;
    }

    const pad = { top: 28, right: 28, bottom: 44, left: 56 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const isAlphaX = mode === "fk_vs_alpha";
    const xMin = isAlphaX ? 25 : 10;
    const xMax = isAlphaX ? 80 : 120;
    const yMin = 0.6;
    const yMax = 2.4;

    const toX = (v) => pad.left + ((v - xMin) / (xMax - xMin)) * plotW;
    const toY = (v) => pad.top + plotH - ((Math.min(yMax, Math.max(yMin, v)) - yMin) / (yMax - yMin)) * plotH;

    // Grid
    ctx.strokeStyle = "#e2e8f0";
    ctx.font = "11px ui-monospace, monospace";
    ctx.fillStyle = "#64748b";
    ctx.textAlign = "right";

    for (let yv = 0.6; yv <= 2.41; yv += 0.3) {
      const y = toY(yv);
      ctx.beginPath();
      ctx.moveTo(pad.left, y);
      ctx.lineTo(pad.left + plotW, y);
      ctx.stroke();
      ctx.fillText(fmt(yv, 2), pad.left - 8, y + 4);
    }

    ctx.textAlign = "center";
    const xTicks = 6;
    for (let i = 0; i <= xTicks; i++) {
      const xv = xMin + ((xMax - xMin) * i) / xTicks;
      const x = toX(xv);
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + plotH);
      ctx.stroke();
      ctx.fillText(isAlphaX ? `${Math.round(xv)}°` : `${Math.round(xv)} m`, x, pad.top + plotH + 18);
    }

    // Zona Tidak Aman (FK < 1,30) diarsir lembut
    const yThresh = toY(FK_THRESHOLD);
    ctx.fillStyle = "rgba(220, 38, 38, 0.06)";
    ctx.fillRect(pad.left, yThresh, plotW, pad.top + plotH - yThresh);

    // Garis Ambang FK = 1,30
    ctx.save();
    ctx.strokeStyle = "#dc2626";
    ctx.lineWidth = 2.2;
    ctx.setLineDash([7, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yThresh);
    ctx.lineTo(pad.left + plotW, yThresh);
    ctx.stroke();
    ctx.restore();

    ctx.fillStyle = "#dc2626";
    ctx.textAlign = "left";
    ctx.font = "bold 11.5px ui-monospace, monospace";
    ctx.fillText("Batas Desain Kritis FK = 1,30 (Di bawah garis = Tidak Memenuhi)", pad.left + 8, yThresh - 6);

    // Kurva Multi-Seri
    const seriesConfigs = isAlphaX
      ? [
          { val: 20, label: "H = 20 m", color: "#059669" },
          { val: 35, label: "H = 35 m", color: "#1d4ed8" },
          { val: 55, label: "H = 55 m", color: "#d97706" },
          { val: 80, label: "H = 80 m", color: "#7c3aed" }
        ]
      : [
          { val: 35, label: "α = 35°", color: "#059669" },
          { val: 45, label: "α = 45°", color: "#1d4ed8" },
          { val: 55, label: "α = 55°", color: "#d97706" },
          { val: 65, label: "α = 65°", color: "#7c3aed" }
        ];

    seriesConfigs.forEach((sc, idx) => {
      ctx.strokeStyle = sc.color;
      ctx.lineWidth = 2.3;
      ctx.beginPath();

      const steps = 28;
      for (let s = 0; s <= steps; s++) {
        const xVal = xMin + ((xMax - xMin) * s) / steps;
        const p = isAlphaX
          ? { ...baseParams, alpha: xVal, H: sc.val }
          : { ...baseParams, H: xVal, alpha: sc.val };
        const pred = predictSingleModel(modelKey, p);
        const px = toX(xVal);
        const py = toY(pred.p50);
        if (s === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);

        if (s % 2 === 0) {
          chartHitRegions["canvasDesignCurve"].push({
            type: "circle",
            x: px,
            y: py,
            r: 7,
            html: `<strong>${sc.label}</strong><br>${isAlphaX ? "α" : "H"}: ${fmt(xVal, 1)}${isAlphaX ? "°" : " m"}<br>FK P50: ${fmt(pred.p50, 2)} (${pred.p50 >= FK_THRESHOLD ? "Memenuhi" : "Tidak Memenuhi"})`
          });
        }
      }
      ctx.stroke();

      // Legenda Seri di Kanan Atas
      ctx.fillStyle = sc.color;
      ctx.font = "bold 11.5px sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(`— ${sc.label}`, pad.left + plotW - 8, pad.top + 18 + idx * 17);
    });

    // Plot Titik Desain Aktif
    const currPred = predictSingleModel(modelKey, baseParams);
    const currX = toX(isAlphaX ? baseParams.alpha : baseParams.H);
    const currY = toY(currPred.p50);
    if (currX >= pad.left && currX <= pad.left + plotW) {
      ctx.fillStyle = "#0f172a";
      ctx.beginPath();
      ctx.arc(currX, currY, 6, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Label Sumbu
    ctx.fillStyle = "#0f172a";
    ctx.font = "bold 12px sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(
      isAlphaX ? "Sudut Kemiringan Lereng, α (°)" : "Tinggi Lereng, H (m)",
      pad.left + plotW / 2,
      height - 8
    );
  }

  function renderDesignContour2D(ctx, width, height, baseParams, modelKey) {
    const pad = { top: 24, right: 24, bottom: 44, left: 60 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const alphaMin = 25, alphaMax = 80;
    const hMin = 10, hMax = 110;
    const cols = 22, rows = 20;
    const cellW = plotW / cols;
    const cellH = plotH / rows;

    for (let r = 0; r < rows; r++) {
      const hVal = hMax - ((hMax - hMin) * (r + 0.5)) / rows;
      for (let c = 0; c < cols; c++) {
        const aVal = alphaMin + ((alphaMax - alphaMin) * (c + 0.5)) / cols;
        const pred = predictSingleModel(modelKey, { ...baseParams, H: hVal, alpha: aVal });
        const fk = pred.p50;

        // Warna: Hijau jika FK >= 1.30, Merah jika FK < 1.30
        if (fk >= FK_THRESHOLD) {
          const intensity = Math.min(1, (fk - FK_THRESHOLD) / 0.7);
          ctx.fillStyle = `rgba(16, 185, 129, ${0.28 + intensity * 0.52})`;
        } else {
          const deficit = Math.min(1, (FK_THRESHOLD - fk) / 0.6);
          ctx.fillStyle = `rgba(239, 68, 68, ${0.28 + deficit * 0.55})`;
        }

        const x = pad.left + c * cellW;
        const y = pad.top + r * cellH;
        ctx.fillRect(x, y, cellW + 0.5, cellH + 0.5);

        chartHitRegions["canvasDesignCurve"].push({
          type: "rect",
          x,
          y,
          w: cellW,
          h: cellH,
          html: `<strong>Kombinasi Desain</strong><br>Tinggi (H): ${fmt(hVal, 1)} m<br>Sudut (&alpha;): ${fmt(aVal, 1)}&deg;<br>FK P50: ${fmt(fk, 2)} (${fk >= FK_THRESHOLD ? "MEMENUHI" : "TIDAK MEMENUHI"})`
        });
      }
    }

    // Label Sumbu
    ctx.fillStyle = "#0f172a";
    ctx.font = "11px ui-monospace, monospace";
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i++) {
      const hv = hMin + ((hMax - hMin) * i) / 5;
      const y = pad.top + plotH - (i / 5) * plotH;
      ctx.fillText(`${Math.round(hv)} m`, pad.left - 8, y + 4);
    }

    ctx.textAlign = "center";
    for (let i = 0; i <= 5; i++) {
      const av = alphaMin + ((alphaMax - alphaMin) * i) / 5;
      const x = pad.left + (i / 5) * plotW;
      ctx.fillText(`${Math.round(av)}°`, x, pad.top + plotH + 18);
    }

    ctx.font = "bold 12px sans-serif";
    ctx.fillText("Sudut Kemiringan Lereng, α (°) — Hijau: FK ≥ 1,30 | Merah: FK < 1,30", pad.left + plotW / 2, height - 8);
  }

  /* =========================================================================
     11. UNGGAH ARTEFAK MODEL JSON & TEMPLATE CSV
     ========================================================================= */
  function initGlobalActions() {
    // Muat model_bundle.json baru
    document.getElementById("jsonBundleInput").addEventListener("change", (e) => {
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {
        try {
          const parsed = JSON.parse(ev.target.result);
          if (!parsed.models || !parsed.models.mlp || !parsed.models.xgboost || !parsed.models.qrf) {
            alert("Format JSON tidak valid: harus memuat objek 'models' (mlp, xgboost, qrf).");
            return;
          }
          bundle = parsed;
          document.getElementById("activeModelTag").textContent =
            `Model: ${parsed.metadata?.name || file.name}`;
          updateSinglePrediction();
          renderEvalTab();
          renderShapTab();
          renderDesignTab();
          alert("Bundel model JSON berhasil dimuat ke dashboard!");
        } catch (err) {
          alert("Gagal membaca file JSON: " + err.message);
        }
      };
      reader.readAsText(file);
    });

    // Unduh Template CSV
    document.getElementById("btnDownloadTemplate").addEventListener("click", () => {
      const csv = [
        "GSI,UCS,mi,y,D,ru,H,alpha",
        "45,35,12,24.5,0.50,0.20,30,50",
        "60,65,16,25.5,0.25,0.10,40,45"
      ].join("\n");
      const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "template_input_lereng_hoek_brown.csv";
      a.click();
      URL.revokeObjectURL(url);
    });

    document.getElementById("evalFoldFilter").addEventListener("change", renderEvalTab);
    document.getElementById("shapModelSelect").addEventListener("change", renderShapTab);
    document.getElementById("designModelSelect").addEventListener("change", renderDesignTab);
    document.getElementById("designModeSelect").addEventListener("change", renderDesignTab);

    window.addEventListener("resize", () => {
      renderSingleCharts();
      if (document.getElementById("tab-eval").classList.contains("active")) renderEvalTab();
      if (document.getElementById("tab-shap").classList.contains("active")) renderShapTab();
      if (document.getElementById("tab-design").classList.contains("active")) renderDesignTab();
    });
  }

  /* =========================================================================
     12. INISIALISASI SAAT HALAMAN DIMUAT
     ========================================================================= */
  document.addEventListener("DOMContentLoaded", () => {
    initTabs();
    initSingleInputs();
    initBatchEvents();
    initGlobalActions();
    registerTooltipEvents();

    // Langsung jalankan prediksi awal saat dashboard dibuka
    updateSinglePrediction();
  });
})();
