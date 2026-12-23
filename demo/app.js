/* ============================================================================
   VN BANKING RISK & CLUSTERING DESK — STANDALONE WEB DEMO (ZERO DEPENDENCIES)
   Uses exact data & statsmodels OLS No-NVB parameters from demo/data.js
   ============================================================================ */

(function () {
  "use strict";

  const DATA = window.BANKING_DEMO_DATA;
  if (!DATA) {
    document.body.innerHTML =
      "<p style='padding:24px;font-family:sans-serif'>Không tải được tệp <code>data.js</code>. Hãy kiểm tra lại thư mục <code>demo/</code>.</p>";
    return;
  }

  const CLUSTER_COLORS = {
    0: "#0B5D69",
    2: "#1B7A4E",
    1: "#B87414",
    3: "#C43B2B",
  };

  const CLUSTER_SHORT = {
    0: "Cụm 0: Big 4 & SHB",
    2: "Cụm 2: Tư nhân Bán lẻ",
    1: "Cụm 1: NHTM Nhỏ/TB",
    3: "Cụm 3: Ngoại lệ NVB",
  };

  const SLIDER_SPECS = [
    { key: "npl", label: "Tỷ lệ Nợ xấu hiện tại NPL", unit: "%", min: 0.1, max: 15.0, step: 0.05, decimals: 2, hint: "Giữ nguyên khi chạy Stress Test thuần vĩ mô" },
    { key: "roa", label: "Tỷ suất sinh lời ROA", unit: "%", min: -1.0, max: 5.0, step: 0.05, decimals: 2, hint: "Lợi nhuận sau thuế / Tổng tài sản" },
    { key: "car", label: "VCSH / Tổng tài sản (CAR Proxy)", unit: "%", min: 3.0, max: 20.0, step: 0.1, decimals: 1, hint: "Đệm vốn tự có chống chịu rủi ro" },
    { key: "ldr", label: "Tỷ lệ Cho vay / Huy động LDR", unit: "%", min: 50.0, max: 120.0, step: 0.5, decimals: 1, hint: "Áp lực thanh khoản bảng cân đối" },
    { key: "cir", label: "Chi phí hoạt động / Thu nhập CIR", unit: "%", min: 15.0, max: 95.0, step: 0.5, decimals: 1, hint: "Hiệu quả vận hành nội bộ" },
    { key: "cg", label: "Tăng trưởng Tín dụng Quý (QoQ)", unit: "%", min: -5.0, max: 15.0, step: 0.5, decimals: 1, hint: "Đơn vị theo quý (3.5%/quý ≈ 14%/năm)" },
    { key: "gdp", label: "Tăng trưởng Kinh tế GDP", unit: "%", min: 1.0, max: 10.0, step: 0.1, decimals: 1, hint: "Tăng trưởng GDP thực tế YoY" },
    { key: "cpi", label: "Chỉ số Giá tiêu dùng CPI", unit: "", min: 98.0, max: 110.0, step: 0.1, decimals: 1, hint: "Tín hiệu HC3 có ý nghĩa (p = 0.00745)" },
    { key: "tui", label: "Bất định Tin tức TUI", unit: " bài", min: 5.0, max: 120.0, step: 1.0, decimals: 0, hint: "Tín hiệu HC3 mạnh nhất (p = 0.00036)" },
  ];

  // Application state
  const state = {
    tab: "profile",
    bank: "VCB",
    regime: "ALL",
    visibleClusters: new Set([0, 1, 2, 3]),
    preset: "baseline",
    sliders: {},
    evalScope: "all_81",
    testModel: "pred_ols_nonvb",
  };

  // Helpers
  const $ = (id) => document.getElementById(id);
  const fmtNum = (v, d = 2) => Number(v).toFixed(d);
  const fmtInt = (v) => Math.round(Number(v)).toLocaleString("vi-VN");
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

  function getBankProfile(code) {
    return DATA.banks.find((b) => b.code === code) || DATA.banks[0];
  }

  function getBankSeries(code, regime = "ALL") {
    const arr = DATA.series[code] || [];
    if (regime === "ALL") return arr;
    return arr.filter((r) => r.regime === regime);
  }

  function getLatestRow(code) {
    const arr = DATA.series[code] || [];
    return arr[arr.length - 1];
  }

  // Exact statsmodels OLS No-NVB prediction + 95% mean CI + recursive 4Q trajectory
  function buildFeatureVector(inp, sizeVal) {
    // Order matches DATA.ols_model.param_order:
    // ["const", "NPL", "ROA", "CAR", "LDR", "CIR", "SIZE", "Credit_Growth", "GDP", "CPI", "TUI", "Macro_Regime_COVID", "Macro_Regime_Post_COVID"]
    return [
      1.0,
      inp.npl / 100.0,
      inp.roa / 100.0,
      inp.car / 100.0,
      inp.ldr / 100.0,
      inp.cir / 100.0,
      sizeVal,
      inp.cg / 100.0,
      inp.gdp / 100.0,
      inp.cpi,
      inp.tui,
      0.0,
      1.0,
    ];
  }

  function olsPredictPoint(xVec) {
    const b = DATA.ols_model.params;
    let y = 0.0;
    for (let i = 0; i < b.length; i++) y += xVec[i] * b[i];
    return y;
  }

  function olsPredictHorizon(inp, sizeVal, steps = 4) {
    const x = buildFeatureVector(inp, sizeVal);
    const cov = DATA.ols_model.cov_matrix;
    const tCrit = DATA.ols_model.t_crit_95;

    const y1 = olsPredictPoint(x);
    // Variance of mean prediction: x' * Cov(beta) * x
    let varMean = 0.0;
    for (let i = 0; i < x.length; i++) {
      let rowDot = 0.0;
      for (let j = 0; j < x.length; j++) rowDot += cov[i][j] * x[j];
      varMean += x[i] * rowDot;
    }
    const seMean = Math.sqrt(Math.max(0.0, varMean));
    const q1 = Math.max(0.0, y1 * 100.0);
    const ciLow = Math.max(0.0, (y1 - tCrit * seMean) * 100.0);
    const ciUp = Math.max(0.0, (y1 + tCrit * seMean) * 100.0);

    const path = [inp.npl, q1];
    let cur = q1 / 100.0;
    for (let s = 1; s < steps; s++) {
      const xNext = x.slice();
      xNext[1] = cur; // NPL index = 1
      cur = Math.max(0.0, olsPredictPoint(xNext));
      path.push(cur * 100.0);
    }
    return { q1, ciLow, ciUp, q4: path[path.length - 1], path };
  }

  function scenarioInputsForBank(latest, preset) {
    const base = {
      npl: clamp(latest.npl, 0.1, 15.0),
      roa: latest.roa,
      car: latest.car,
      ldr: latest.ldr,
      cir: latest.cir,
      cg: 3.5,
      gdp: 6.5,
      cpi: 103.5,
      tui: 35.0,
    };
    if (preset === "stress") {
      // Pure macro & bank-internal shock: NEVER multiply NPL manually
      base.roa -= 0.5;
      base.car -= 1.5;
      base.ldr += 10.0;
      base.cir += 6.0;
      base.cg = 5.5;
      base.gdp = 3.5;
      base.cpi = 105.5;
      base.tui = 85.0;
    } else if (preset === "favorable") {
      base.roa += 0.3;
      base.car += 1.5;
      base.ldr -= 5.0;
      base.cir -= 3.0;
      base.cg = 3.0;
      base.gdp = 7.5;
      base.cpi = 102.0;
      base.tui = 15.0;
    }
    SLIDER_SPECS.forEach((s) => {
      base[s.key] = Number(clamp(base[s.key], s.min, s.max).toFixed(s.decimals));
    });
    return base;
  }

  // Exact scenario builder (no slider rounding) matching step_08_evaluation_final.py & app.py cluster matrix
  function scenarioInputsExact(avg, preset) {
    let droa = 0.0, dcar = 0.0, dldr = 0.0, dcir = 0.0;
    let cg = 3.5, gdp = 6.5, cpi = 103.5, tui = 35.0;
    if (preset === "stress") {
      droa = -0.5; dcar = -1.5; dldr = 10.0; dcir = 6.0;
      cg = 5.5; gdp = 3.5; cpi = 105.5; tui = 85.0;
    } else if (preset === "favorable") {
      droa = 0.3; dcar = 1.5; dldr = -5.0; dcir = -3.0;
      cg = 3.0; gdp = 7.5; cpi = 102.0; tui = 15.0;
    }
    return {
      npl: avg.npl,
      roa: Math.max(0.0, avg.roa + droa),
      car: Math.max(4.0, avg.car + dcar),
      ldr: Math.min(120.0, avg.ldr + dldr),
      cir: Math.min(90.0, avg.cir + dcir),
      cg,
      gdp,
      cpi,
      tui,
    };
  }

  // Tooltip controller
  const tooltipEl = $("chartTooltip");
  function showTooltip(evt, html) {
    tooltipEl.innerHTML = html;
    tooltipEl.hidden = false;
    const pad = 14;
    const rect = tooltipEl.getBoundingClientRect();
    let x = evt.clientX + pad;
    let y = evt.clientY - rect.height / 2;
    if (x + rect.width > window.innerWidth - 10) x = evt.clientX - rect.width - pad;
    if (y < 10) y = 10;
    if (y + rect.height > window.innerHeight - 10) y = window.innerHeight - rect.height - 10;
    tooltipEl.style.left = `${x}px`;
    tooltipEl.style.top = `${y}px`;
  }
  function hideTooltip() {
    tooltipEl.hidden = true;
  }

  function svgEl(tag, attrs = {}, textContent = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    if (textContent !== null) el.textContent = textContent;
    return el;
  }

  // ============================================================================
  // INIT CONTROLS
  // ============================================================================
  function initControls() {
    const sel = $("bankSelect");
    DATA.banks.forEach((b) => {
      const opt = document.createElement("option");
      opt.value = b.code;
      opt.textContent = `${b.code} — ${b.name}`;
      sel.appendChild(opt);
    });
    sel.value = state.bank;
    sel.addEventListener("change", () => selectBank(sel.value));

    document.querySelectorAll(".quick-btn").forEach((btn) => {
      btn.addEventListener("click", () => selectBank(btn.dataset.bank));
    });

    document.querySelectorAll(".regime-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.regime = btn.dataset.regime;
        document.querySelectorAll(".regime-btn").forEach((b) =>
          b.classList.toggle("is-active", b.dataset.regime === state.regime)
        );
        renderProfileTab();
      });
    });

    document.querySelectorAll(".nav-tab").forEach((tabBtn) => {
      tabBtn.addEventListener("click", () => {
        state.tab = tabBtn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((b) => {
          const active = b.dataset.tab === state.tab;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.querySelectorAll(".tab-panel").forEach((p) => {
          const active = p.id === `panel-${state.tab}`;
          p.hidden = !active;
          p.classList.toggle("is-active", active);
        });
        hideTooltip();
        renderActiveTab();
      });
    });

    // Cluster filter chips
    const filterBar = $("clusterFilterBar");
    DATA.clusters.forEach((c) => {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "cluster-chip";
      chip.dataset.cid = String(c.id);
      chip.innerHTML = `<span class="chip-dot" style="background:${CLUSTER_COLORS[c.id]}"></span>${c.name} (${c.count})`;
      chip.addEventListener("click", () => {
        if (state.visibleClusters.has(c.id)) {
          if (state.visibleClusters.size > 1) state.visibleClusters.delete(c.id);
        } else {
          state.visibleClusters.add(c.id);
        }
        chip.classList.toggle("is-off", !state.visibleClusters.has(c.id));
        renderPCAChart();
      });
      filterBar.appendChild(chip);
    });

    // Stress Test presets
    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.preset = btn.dataset.preset;
        state.sliders = scenarioInputsForBank(getLatestRow(state.bank), state.preset);
        syncPresetUI();
        renderSlidersUI();
        renderStressOutputs();
      });
    });

    $("resetSlidersBtn").addEventListener("click", () => {
      state.preset = "baseline";
      state.sliders = scenarioInputsForBank(getLatestRow(state.bank), "baseline");
      syncPresetUI();
      renderSlidersUI();
      renderStressOutputs();
    });

    // Evaluation scope & model switch
    document.querySelectorAll(".scope-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.evalScope = btn.dataset.scope;
        document.querySelectorAll(".scope-btn").forEach((b) =>
          b.classList.toggle("is-active", b.dataset.scope === state.evalScope)
        );
        renderEvaluationTab();
      });
    });

    $("testModelSelect").addEventListener("change", (e) => {
      state.testModel = e.target.value;
      renderActualVsPredChart();
    });

    // Build initial sliders DOM
    state.sliders = scenarioInputsForBank(getLatestRow(state.bank), "baseline");
    buildSlidersDOM();
    renderClusterStressTable();
    renderHC3Table();
  }

  function selectBank(code) {
    state.bank = code;
    $("bankSelect").value = code;
    document.querySelectorAll(".quick-btn").forEach((b) =>
      b.classList.toggle("is-selected", b.dataset.bank === code)
    );
    state.preset = "baseline";
    state.sliders = scenarioInputsForBank(getLatestRow(code), "baseline");
    syncPresetUI();
    renderSlidersUI();
    renderBankRail();
    renderActiveTab();
  }

  function syncPresetUI() {
    document.querySelectorAll(".preset-btn").forEach((b) =>
      b.classList.toggle("is-active", b.dataset.preset === state.preset)
    );
  }

  function renderActiveTab() {
    if (state.tab === "profile") renderProfileTab();
    else if (state.tab === "clustering") renderClusteringTab();
    else if (state.tab === "stress") renderStressTab();
    else if (state.tab === "evaluation") renderEvaluationTab();
  }

  // ============================================================================
  // LEFT BANK RAIL
  // ============================================================================
  function renderBankRail() {
    const b = getBankProfile(state.bank);
    const col = CLUSTER_COLORS[b.cluster_k4] || "#0B5D69";
    const rhoPct = clamp((b.rho / 1.25) * 100, 4, 100);
    const rhoCol = b.rho >= 1.0 ? "#C43B2B" : b.rho >= 0.75 ? "#B87414" : "#1B7A4E";
    const dbText = b.cluster_dbscan === -1 ? "Dị biệt (DBSCAN = -1)" : "Cốt lõi (DBSCAN = 0)";

    const card = $("bankIdentityCard");
    card.style.borderLeftColor = col;
    card.innerHTML = `
      <div class="id-header">
        <span class="id-code">${b.code}</span>
        <span style="font-size:11.5px;color:var(--ink-muted)">${dbText}</span>
      </div>
      <p class="id-name">${b.name}</p>
      <span class="cluster-badge" style="background:${col}18;color:${col}">${b.cluster_name}</span>
      <div class="id-stats">
        <div>
          <div class="id-stat-label">Tổng tài sản TB</div>
          <div class="id-stat-val">${fmtInt(b.size_abs)} Tỷ</div>
        </div>
        <div>
          <div class="id-stat-label">NPL Trung bình</div>
          <div class="id-stat-val">${fmtNum(b.npl, 2)}%</div>
        </div>
      </div>
      <div class="rho-meter">
        <div style="display:flex;justify-content:space-between;font-size:12px;">
          <span style="color:var(--ink-secondary)">Quán tính nợ xấu (ρ)</span>
          <strong class="num" style="color:${rhoCol}">${fmtNum(b.rho, 4)}</strong>
        </div>
        <div class="rho-track">
          <div class="rho-fill" style="width:${rhoPct}%;background:${rhoCol}"></div>
        </div>
      </div>
    `;
  }

  // ============================================================================
  // TAB 1: BANK PROFILE (KPI + COMBO + RADAR + PEER TABLE)
  // ============================================================================
  function renderProfileTab() {
    const b = getBankProfile(state.bank);
    const series = getBankSeries(state.bank, state.regime);
    const latest = series[series.length - 1];
    const prev = series.length > 1 ? series[series.length - 2] : null;

    $("profileHeading").textContent = `${b.code} — ${b.name}`;
    $("profileSubheading").textContent = `Dữ liệu mới nhất trong bộ lọc: ${latest.t} (${series.length} quý) — ${b.cluster_name}`;

    const pill = $("profileRiskPill");
    if (latest.npl < 1.5) {
      pill.textContent = `NPL ${fmtNum(latest.npl, 2)}% — Vùng An toàn (< 1.5%)`;
      pill.style.cssText = "background:#EDF7F2;color:#124E32;border-color:#A7DAC0;";
    } else if (latest.npl <= 3.0) {
      pill.textContent = `NPL ${fmtNum(latest.npl, 2)}% — Vùng Cần chú ý (1.5%–3.0%)`;
      pill.style.cssText = "background:#FDF6E7;color:#6B4208;border-color:#E8C987;";
    } else {
      pill.textContent = `NPL ${fmtNum(latest.npl, 2)}% — Vượt trần NHNN 3.0%`;
      pill.style.cssText = "background:#FBECEB;color:#7A1F14;border-color:#E8ABA4;";
    }

    const kpis = [
      { label: "Tỷ lệ Nợ xấu NPL", val: `${fmtNum(latest.npl, 2)}%`, d: prev ? latest.npl - prev.npl : null, inv: true },
      { label: "Sinh lời ROA", val: `${fmtNum(latest.roa, 2)}%`, d: prev ? latest.roa - prev.roa : null, inv: false },
      { label: "Sinh lời ROE", val: `${fmtNum(latest.roe, 2)}%`, d: prev ? latest.roe - prev.roe : null, inv: false },
      { label: "VCSH / TTS (CAR)", val: `${fmtNum(latest.car, 2)}%`, d: prev ? latest.car - prev.car : null, inv: false },
      { label: "Cho vay / Huy động LDR", val: `${fmtNum(latest.ldr, 2)}%`, d: prev ? latest.ldr - prev.ldr : null, inv: true },
      { label: "Chi phí / Thu nhập CIR", val: `${fmtNum(latest.cir, 2)}%`, d: prev ? latest.cir - prev.cir : null, inv: true },
    ];

    $("kpiStrip").innerHTML = kpis
      .map((k) => {
        let deltaHtml = `<div class="kpi-delta neutral">Quý đầu bộ lọc</div>`;
        if (k.d !== null) {
          const sign = k.d >= 0 ? "+" : "";
          const cls = Math.abs(k.d) < 0.005 ? "neutral" : (k.inv ? (k.d < 0 ? "good" : "bad") : (k.d > 0 ? "good" : "bad"));
          deltaHtml = `<div class="kpi-delta ${cls}">${sign}${fmtNum(k.d, 2)}% so với quý trước</div>`;
        }
        return `<div class="kpi-cell"><div class="kpi-label">${k.label}</div><div class="kpi-value">${k.val}</div>${deltaHtml}</div>`;
      })
      .join("");

    renderComboChart(series);
    renderRadarChart(b);
    renderPeerTable(b);
  }

  function renderComboChart(series) {
    const host = $("comboChartHost");
    host.innerHTML = "";
    const W = 720, H = 340;
    const m = { t: 22, r: 52, b: 48, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const indMap = Object.fromEntries(DATA.industry_quarters.map((q) => [q.t, q.npl_26]));
    const maxProfit = Math.max(25, ...series.map((d) => Math.max(d.roe, d.roa))) * 1.12;
    const minProfit = Math.min(0, ...series.map((d) => Math.min(d.roe, d.roa)));
    const maxNpl = Math.max(3.6, ...series.map((d) => Math.max(d.npl, indMap[d.t] || 0))) * 1.15;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const xBand = pw / Math.max(1, series.length);
    const yLeft = (v) => m.t + ph * (1 - (v - minProfit) / (maxProfit - minProfit));
    const yRight = (v) => m.t + ph * (1 - v / maxNpl);
    const yZeroL = yLeft(0);

    // Gridlines (right axis driven for NPL clarity)
    const ticks = 4;
    for (let i = 0; i <= ticks; i++) {
      const y = m.t + (ph / ticks) * i;
      svg.appendChild(svgEl("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "#EAEFF3", "stroke-width": 1 }));
      const valL = maxProfit - ((maxProfit - minProfit) / ticks) * i;
      const valR = maxNpl - (maxNpl / ticks) * i;
      svg.appendChild(svgEl("text", { x: m.l - 7, y: y + 4, "text-anchor": "end", fill: "#4A6070", "font-size": 10.5 }, `${valL.toFixed(0)}%`));
      svg.appendChild(svgEl("text", { x: W - m.r + 7, y: y + 4, "text-anchor": "start", fill: "#C43B2B", "font-size": 10.5 }, `${valR.toFixed(1)}%`));
    }

    // Axis titles
    svg.appendChild(svgEl("text", { x: m.l, y: 12, fill: "#4A6070", "font-size": 10.5, "font-weight": 600 }, "ROA / ROE (%)"));
    svg.appendChild(svgEl("text", { x: W - m.r, y: 12, "text-anchor": "end", fill: "#C43B2B", "font-size": 10.5, "font-weight": 600 }, "Nợ xấu NPL (%)"));

    // SBV 3.0% threshold line
    const y3 = yRight(3.0);
    if (y3 >= m.t && y3 <= m.t + ph) {
      svg.appendChild(svgEl("line", { x1: m.l, y1: y3, x2: W - m.r, y2: y3, stroke: "#C43B2B", "stroke-width": 1.3, "stroke-dasharray": "5 4" }));
      svg.appendChild(svgEl("text", { x: W - m.r - 4, y: y3 - 5, "text-anchor": "end", fill: "#C43B2B", "font-size": 10, "font-weight": 600 }, "Trần NHNN 3.0%"));
    }

    // Bars (ROA & ROE)
    const barW = Math.max(3, Math.min(12, xBand * 0.34));
    series.forEach((d, i) => {
      const cx = m.l + (i + 0.5) * xBand;
      const drawBar = (val, xPos, fill, op) => {
        const yV = yLeft(val);
        const yTop = Math.min(yV, yZeroL);
        const h = Math.max(1, Math.abs(yV - yZeroL));
        svg.appendChild(svgEl("rect", { x: xPos, y: yTop, width: barW, height: h, fill, opacity: op, rx: 1.5 }));
      };
      drawBar(d.roa, cx - barW - 0.5, "#1B7A4E", 0.82);
      drawBar(d.roe, cx + 0.5, "#0B5D69", 0.52);

      // X-axis label (sparse if many quarters)
      const step = series.length > 16 ? 3 : series.length > 10 ? 2 : 1;
      if (i % step === 0 || i === series.length - 1) {
        svg.appendChild(svgEl("text", {
          x: cx, y: H - m.b + 16, "text-anchor": "middle", fill: "#4A6070", "font-size": 10,
          transform: series.length > 14 ? `rotate(-30 ${cx} ${H - m.b + 16})` : "",
        }, d.t));
      }
    });

    // Industry 26-bank average NPL line
    const indPts = series.map((d, i) => `${m.l + (i + 0.5) * xBand},${yRight(indMap[d.t] || 0)}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: indPts, fill: "none", stroke: "#4A6070", "stroke-width": 1.8, "stroke-dasharray": "4 3" }));

    // Bank NPL line
    const nplPts = series.map((d, i) => `${m.l + (i + 0.5) * xBand},${yRight(d.npl)}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: nplPts, fill: "none", stroke: "#C43B2B", "stroke-width": 2.6 }));

    // Interactive hover columns + dots
    series.forEach((d, i) => {
      const cx = m.l + (i + 0.5) * xBand;
      const cy = yRight(d.npl);
      svg.appendChild(svgEl("circle", { cx, cy, r: 3.6, fill: "#FFFFFF", stroke: "#C43B2B", "stroke-width": 2 }));

      const hit = svgEl("rect", { x: m.l + i * xBand, y: m.t, width: xBand, height: ph, fill: "transparent", style: "cursor:crosshair" });
      hit.addEventListener("mousemove", (evt) => {
        showTooltip(evt, `
          <strong>${state.bank} — ${d.t}</strong>
          NPL ngân hàng: <b>${fmtNum(d.npl, 2)}%</b><br>
          TB Ngành 26 NH: <b>${fmtNum(indMap[d.t] || 0, 2)}%</b><br>
          ROA: ${fmtNum(d.roa, 2)}% | ROE: ${fmtNum(d.roe, 2)}%<br>
          CAR: ${fmtNum(d.car, 2)}% | CIR: ${fmtNum(d.cir, 2)}%
        `);
      });
      hit.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(hit);
    });

    host.appendChild(svg);
  }

  function renderRadarChart(bank) {
    const host = $("radarChartHost");
    host.innerHTML = "";
    const W = 400, H = 340;
    const cx = W / 2, cy = H / 2 + 4, R = 112;

    const healthy = DATA.banks.filter((b) => b.code !== "NVB");
    const axes = [
      { key: "roa", label: "ROA", inv: false },
      { key: "roe", label: "ROE", inv: false },
      { key: "car", label: "CAR (Vốn)", inv: false },
      { key: "ldr", label: "LDR (Th.khoản)", inv: true },
      { key: "cir", label: "CIR (Chi phí)", inv: true },
      { key: "npl", label: "NPL (An toàn)", inv: true },
    ];

    const norm = (val, key, inv) => {
      const vals = healthy.map((x) => x[key]);
      const lo = Math.min(...vals), hi = Math.max(...vals);
      let pct = ((val - lo) / (hi - lo)) * 100;
      if (inv) pct = 100 - pct;
      return clamp(pct, 0, 100);
    };

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const n = axes.length;
    const angle = (i) => -Math.PI / 2 + (2 * Math.PI * i) / n;

    // Concentric polygons (25, 50, 75, 100)
    [25, 50, 75, 100].forEach((lvl) => {
      const r = (lvl / 100) * R;
      const pts = axes.map((_, i) => `${cx + r * Math.cos(angle(i))},${cy + r * Math.sin(angle(i))}`).join(" ");
      svg.appendChild(svgEl("polygon", { points: pts, fill: "none", stroke: "#E2E8EE", "stroke-width": 1 }));
    });

    // Spokes & labels
    axes.forEach((a, i) => {
      const xEnd = cx + R * Math.cos(angle(i));
      const yEnd = cy + R * Math.sin(angle(i));
      svg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: xEnd, y2: yEnd, stroke: "#E2E8EE", "stroke-width": 1 }));
      const lx = cx + (R + 24) * Math.cos(angle(i));
      const ly = cy + (R + 20) * Math.sin(angle(i));
      const anchor = Math.abs(Math.cos(angle(i))) < 0.2 ? "middle" : Math.cos(angle(i)) > 0 ? "start" : "end";
      svg.appendChild(svgEl("text", { x: lx, y: ly + 4, "text-anchor": anchor, fill: "#364F5E", "font-size": 11, "font-weight": 600 }, a.label));
    });

    const medScores = axes.map((a) => norm(DATA.industry_median[a.key], a.key, a.inv));
    const bankScores = axes.map((a) => norm(bank[a.key], a.key, a.inv));

    const toPoly = (scores) =>
      scores.map((s, i) => `${cx + ((s / 100) * R) * Math.cos(angle(i))},${cy + ((s / 100) * R) * Math.sin(angle(i))}`).join(" ");

    svg.appendChild(svgEl("polygon", {
      points: toPoly(medScores), fill: "rgba(184, 116, 20, 0.14)", stroke: "#B87414", "stroke-width": 1.8, "stroke-dasharray": "4 3",
    }));
    svg.appendChild(svgEl("polygon", {
      points: toPoly(bankScores), fill: "rgba(11, 93, 105, 0.24)", stroke: "#0B5D69", "stroke-width": 2.4,
    }));

    // Interactive vertex points
    bankScores.forEach((s, i) => {
      const a = axes[i];
      const px = cx + ((s / 100) * R) * Math.cos(angle(i));
      const py = cy + ((s / 100) * R) * Math.sin(angle(i));
      const dot = svgEl("circle", { cx: px, cy: py, r: 4.5, fill: "#0B5D69", stroke: "#FFFFFF", "stroke-width": 1.6, style: "cursor:pointer" });
      dot.addEventListener("mousemove", (evt) => {
        showTooltip(evt, `
          <strong>${a.label}</strong>
          ${bank.code}: <b>${fmtNum(bank[a.key], 2)}%</b> (điểm ${fmtNum(s, 0)}/100)<br>
          Trung vị ngành: <b>${fmtNum(DATA.industry_median[a.key], 2)}%</b> (điểm ${fmtNum(medScores[i], 0)}/100)
        `);
      });
      dot.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(dot);
    });

    // Inline legend at bottom
    svg.appendChild(svgEl("rect", { x: 90, y: H - 18, width: 11, height: 11, fill: "#0B5D69", rx: 2 }));
    svg.appendChild(svgEl("text", { x: 106, y: H - 9, fill: "#102A3A", "font-size": 11, "font-weight": 600 }, bank.code));
    svg.appendChild(svgEl("rect", { x: 185, y: H - 18, width: 11, height: 11, fill: "#B87414", rx: 2 }));
    svg.appendChild(svgEl("text", { x: 201, y: H - 9, fill: "#4A6070", "font-size": 11 }, "Trung vị 26 NH"));

    host.appendChild(svg);
  }

  function renderPeerTable(bank) {
    const peers = DATA.banks.filter((x) => x.cluster_k4 === bank.cluster_k4).sort((a, b) => a.npl - b.npl);
    $("peerTableTitle").textContent = `Ngân hàng cùng phân cụm (${bank.cluster_name} — ${peers.length} NH)`;

    const tbl = $("peerTable");
    tbl.innerHTML = `
      <thead>
        <tr>
          <th>Mã NH</th>
          <th>Tên Ngân hàng</th>
          <th class="num">Tổng TS TB (Tỷ)</th>
          <th class="num">ROA</th>
          <th class="num">ROE</th>
          <th class="num">CAR</th>
          <th class="num">CIR</th>
          <th class="num">NPL TB</th>
          <th class="num">Quán tính ρ</th>
        </tr>
      </thead>
      <tbody>
        ${peers
          .map(
            (p) => `
          <tr class="clickable ${p.code === bank.code ? "is-current" : ""}" data-code="${p.code}">
            <td><strong>${p.code}</strong></td>
            <td>${p.name}</td>
            <td class="num">${fmtInt(p.size_abs)}</td>
            <td class="num">${fmtNum(p.roa, 2)}%</td>
            <td class="num">${fmtNum(p.roe, 2)}%</td>
            <td class="num">${fmtNum(p.car, 2)}%</td>
            <td class="num">${fmtNum(p.cir, 2)}%</td>
            <td class="num" style="color:${p.npl > 3 ? "#C43B2B" : "inherit"}">${fmtNum(p.npl, 2)}%</td>
            <td class="num">${fmtNum(p.rho, 3)}</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
    tbl.querySelectorAll("tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => selectBank(tr.dataset.code));
    });
  }

  // ============================================================================
  // TAB 2: CLUSTERING & PCA 2D
  // ============================================================================
  function renderClusteringTab() {
    renderPCAChart();
    renderRhoChart();
    renderClusterTable();
  }

  function renderPCAChart() {
    const host = $("pcaChartHost");
    host.innerHTML = "";
    const W = 720, H = 440;
    const m = { t: 20, r: 26, b: 46, l: 50 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const minX = -3.6, maxX = 7.2;
    const minY = -2.8, maxY = 3.1;
    const sx = (v) => m.l + ((v - minX) / (maxX - minX)) * pw;
    const sy = (v) => m.t + ph * (1 - (v - minY) / (maxY - minY));

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    // Gridlines
    [-3, -1, 1, 3, 5, 7].forEach((gx) => {
      const x = sx(gx);
      svg.appendChild(svgEl("line", { x1: x, y1: m.t, x2: x, y2: m.t + ph, stroke: gx === 0 ? "#CBD5E1" : "#EDF1F4", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x, y: H - m.b + 16, "text-anchor": "middle", fill: "#4A6070", "font-size": 10.5 }, String(gx)));
    });
    [-2, -1, 0, 1, 2, 3].forEach((gy) => {
      const y = sy(gy);
      svg.appendChild(svgEl("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: gy === 0 ? "#CBD5E1" : "#EDF1F4", "stroke-width": gy === 0 ? 1.3 : 1 }));
      svg.appendChild(svgEl("text", { x: m.l - 8, y: y + 4, "text-anchor": "end", fill: "#4A6070", "font-size": 10.5 }, String(gy)));
    });
    // Zero vertical line
    svg.appendChild(svgEl("line", { x1: sx(0), y1: m.t, x2: sx(0), y2: m.t + ph, stroke: "#CBD5E1", "stroke-width": 1.3 }));

    svg.appendChild(svgEl("text", { x: m.l + pw / 2, y: H - 8, "text-anchor": "middle", fill: "#364F5E", "font-size": 11.5, "font-weight": 600 }, "PC1 — Quy mô & Hiệu quả sinh lời (50.98% phương sai)"));
    svg.appendChild(svgEl("text", { x: 14, y: m.t + ph / 2, "text-anchor": "middle", fill: "#364F5E", "font-size": 11.5, "font-weight": 600, transform: `rotate(-90 14 ${m.t + ph / 2})` }, "PC2 — Đệm vốn & Quán tính nợ (18.51%)"));

    const maxAssets = Math.max(...DATA.banks.map((b) => b.size_abs));
    const sortedBanks = [...DATA.banks].sort((a, b) => b.size_abs - a.size_abs);

    sortedBanks.forEach((b) => {
      if (!state.visibleClusters.has(b.cluster_k4)) return;
      const x = sx(b.pc1);
      const y = sy(b.pc2);
      const r = 6 + Math.sqrt(b.size_abs / maxAssets) * 18;
      const col = CLUSTER_COLORS[b.cluster_k4];
      const isSel = b.code === state.bank;

      if (isSel) {
        svg.appendChild(svgEl("circle", { cx: x, cy: y, r: r + 5, fill: "none", stroke: "#102A3A", "stroke-width": 2.4, "stroke-dasharray": "3 2" }));
      }
      const circle = svgEl("circle", {
        cx: x, cy: y, r, fill: col, opacity: isSel ? 0.95 : 0.78,
        stroke: isSel ? "#FFD166" : "#FFFFFF", "stroke-width": isSel ? 2.6 : 1.4,
        style: "cursor:pointer",
      });
      circle.addEventListener("mousemove", (evt) => {
        showTooltip(evt, `
          <strong>${b.code} — ${b.name}</strong>
          ${b.cluster_name}<br>
          Tổng TS TB: <b>${fmtInt(b.size_abs)} Tỷ VNĐ</b><br>
          NPL TB: <b>${fmtNum(b.npl, 2)}%</b> | ROA: <b>${fmtNum(b.roa, 2)}%</b><br>
          Quán tính ρ: <b>${fmtNum(b.rho, 3)}</b> | PC1=${fmtNum(b.pc1, 2)}, PC2=${fmtNum(b.pc2, 2)}
        `);
      });
      circle.addEventListener("mouseleave", hideTooltip);
      circle.addEventListener("click", () => selectBank(b.code));
      svg.appendChild(circle);

      svg.appendChild(svgEl("text", {
        x, y: y - r - 4, "text-anchor": "middle",
        fill: isSel ? "#102A3A" : "#364F5E",
        "font-size": isSel ? 11.5 : 10,
        "font-weight": isSel ? 700 : 600,
        style: "pointer-events:none",
      }, isSel ? `★ ${b.code}` : b.code));
    });

    host.appendChild(svg);
  }

  function renderRhoChart() {
    const host = $("rhoChartHost");
    host.innerHTML = "";
    const W = 440, H = 175;
    const m = { t: 16, r: 58, b: 30, l: 138 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    const maxV = 1.3;
    const sx = (v) => m.l + (v / maxV) * pw;

    // 1.0 threshold line
    const x1 = sx(1.0);
    svg.appendChild(svgEl("line", { x1, y1: m.t, x2: x1, y2: m.t + ph, stroke: "#C43B2B", "stroke-width": 1.3, "stroke-dasharray": "4 3" }));
    svg.appendChild(svgEl("text", { x: x1, y: m.t - 4, "text-anchor": "middle", fill: "#C43B2B", "font-size": 9.8, "font-weight": 600 }, "ρ = 1.0"));

    const rowH = ph / DATA.clusters.length;
    DATA.clusters.forEach((c, i) => {
      const y = m.t + i * rowH + rowH * 0.2;
      const bh = rowH * 0.58;
      const bw = Math.max(2, sx(c.rho) - m.l);
      svg.appendChild(svgEl("text", { x: m.l - 8, y: y + bh / 2 + 4, "text-anchor": "end", fill: "#102A3A", "font-size": 11, "font-weight": 600 }, CLUSTER_SHORT[c.id]));
      svg.appendChild(svgEl("rect", { x: m.l, y, width: bw, height: bh, fill: CLUSTER_COLORS[c.id], rx: 3 }));
      svg.appendChild(svgEl("text", { x: m.l + bw + 6, y: y + bh / 2 + 4, fill: "#102A3A", "font-size": 11, "font-weight": 700 }, `ρ = ${fmtNum(c.rho, 2)}`));
    });

    [0, 0.5, 1.0].forEach((t) => {
      svg.appendChild(svgEl("text", { x: sx(t), y: H - 8, "text-anchor": "middle", fill: "#4A6070", "font-size": 10 }, fmtNum(t, 1)));
    });

    host.appendChild(svg);
  }

  function renderClusterTable() {
    $("clusterTable").innerHTML = `
      <thead>
        <tr>
          <th>Cụm</th>
          <th class="num">Số NH</th>
          <th class="num">TTS TB (Tỷ)</th>
          <th class="num">ROA</th>
          <th class="num">NPL</th>
          <th class="num">CAR</th>
        </tr>
      </thead>
      <tbody>
        ${DATA.clusters
          .map(
            (c) => `
          <tr>
            <td><span class="chip-dot" style="display:inline-block;background:${CLUSTER_COLORS[c.id]};margin-right:6px;vertical-align:middle"></span>${CLUSTER_SHORT[c.id]}</td>
            <td class="num">${c.count}</td>
            <td class="num">${fmtInt(c.size_abs)}</td>
            <td class="num">${fmtNum(c.roa, 2)}%</td>
            <td class="num">${fmtNum(c.npl, 2)}%</td>
            <td class="num">${fmtNum(c.car, 2)}%</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  // ============================================================================
  // TAB 3: STRESS TESTING & FORECASTING (REAL-TIME OLS NO-NVB)
  // ============================================================================
  function buildSlidersDOM() {
    const grid = $("slidersGrid");
    grid.innerHTML = "";
    SLIDER_SPECS.forEach((s) => {
      const wrap = document.createElement("div");
      wrap.className = "slider-item";
      wrap.innerHTML = `
        <div class="slider-top">
          <label for="sl-${s.key}">${s.label}</label>
          <span class="slider-val" id="val-${s.key}"></span>
        </div>
        <input type="range" id="sl-${s.key}" min="${s.min}" max="${s.max}" step="${s.step}" />
        <span class="slider-hint">${s.hint}</span>
      `;
      const input = wrap.querySelector("input");
      input.addEventListener("input", () => {
        state.sliders[s.key] = parseFloat(input.value);
        state.preset = "custom";
        syncPresetUI();
        $(`val-${s.key}`).textContent = `${fmtNum(state.sliders[s.key], s.decimals)}${s.unit}`;
        renderStressOutputs();
      });
      grid.appendChild(wrap);
    });
    renderSlidersUI();
  }

  function renderSlidersUI() {
    SLIDER_SPECS.forEach((s) => {
      const inp = $(`sl-${s.key}`);
      const lbl = $(`val-${s.key}`);
      if (!inp || !lbl) return;
      inp.value = String(state.sliders[s.key]);
      lbl.textContent = `${fmtNum(state.sliders[s.key], s.decimals)}${s.unit}`;
    });
  }

  function renderStressTab() {
    const b = getBankProfile(state.bank);
    $("stressHeading").textContent = `Stress Testing & Dự báo Sớm Nợ xấu: ${b.code} — ${b.name}`;
    renderSlidersUI();
    renderStressOutputs();
  }

  function renderStressOutputs() {
    const b = getBankProfile(state.bank);
    const latest = getLatestRow(state.bank);

    const resUser = olsPredictHorizon(state.sliders, b.size, 4);
    const resBase = olsPredictHorizon(scenarioInputsForBank(latest, "baseline"), b.size, 4);
    const resStress = olsPredictHorizon(scenarioInputsForBank(latest, "stress"), b.size, 4);

    // Risk Banner
    const banner = $("riskBanner");
    let cls = "safe", heading = "Vùng An toàn cao", note = "Nợ xấu dự báo thấp hơn đáng kể trần 3.0% của Ngân hàng Nhà nước.";
    if (resUser.q1 > 3.0) {
      cls = "alert";
      heading = "Vùng Báo động đỏ — Vượt trần NHNN 3.0%";
      note = "Cần tăng trích lập dự phòng rủi ro và kiểm soát chặt chất lượng giải ngân mới.";
    } else if (resUser.q1 >= 1.5) {
      cls = "watch";
      heading = "Vùng Cần chú ý (1.5% – 3.0%)";
      note = "Nằm trong ngưỡng kiểm soát nhưng cần theo dõi áp lực tích lũy nếu cú sốc kéo dài.";
    }
    banner.className = `risk-banner ${cls}`;
    banner.innerHTML = `
      <div>
        <h3>${heading}</h3>
        <p>${note}</p>
      </div>
      <div class="risk-kpis">
        <div class="risk-kpi-box">
          <div class="lbl">Dự báo 1 quý (t+1)</div>
          <div class="val">${fmtNum(resUser.q1, 2)}%</div>
        </div>
        <div class="risk-kpi-box">
          <div class="lbl">Khoảng tin cậy 95%</div>
          <div class="val">[${fmtNum(resUser.ciLow, 2)}% – ${fmtNum(resUser.ciUp, 2)}%]</div>
        </div>
        <div class="risk-kpi-box">
          <div class="lbl">Tích lũy 4 quý (t+4)</div>
          <div class="val">${fmtNum(resUser.q4, 2)}%</div>
        </div>
      </div>
    `;

    renderGaugeChart(resUser.q1, state.sliders.npl);
    renderTrajectoryChart(resUser, resBase, resStress);
  }

  function renderGaugeChart(val, refVal) {
    const host = $("gaugeChartHost");
    host.innerHTML = "";
    const W = 360, H = 225;
    const cx = W / 2, cy = 175, R = 122;
    const maxV = Math.max(8.0, Math.ceil(val + 1));

    const toAngle = (v) => Math.PI + (clamp(v, 0, maxV) / maxV) * Math.PI;
    const arcPath = (v0, v1, r) => {
      const a0 = toAngle(v0), a1 = toAngle(v1);
      const x0 = cx + r * Math.cos(a0), y0 = cy + r * Math.sin(a0);
      const x1 = cx + r * Math.cos(a1), y1 = cy + r * Math.sin(a1);
      const large = a1 - a0 > Math.PI ? 1 : 0;
      return `M ${x0} ${y0} A ${r} ${r} 0 ${large} 1 ${x1} ${y1}`;
    };

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    svg.appendChild(svgEl("path", { d: arcPath(0, 1.5, R), fill: "none", stroke: "#A7DAC0", "stroke-width": 22 }));
    svg.appendChild(svgEl("path", { d: arcPath(1.5, 3.0, R), fill: "none", stroke: "#E8C987", "stroke-width": 22 }));
    svg.appendChild(svgEl("path", { d: arcPath(3.0, maxV, R), fill: "none", stroke: "#E8ABA4", "stroke-width": 22 }));

    // 3.0% SBV marker
    const a3 = toAngle(3.0);
    svg.appendChild(svgEl("line", {
      x1: cx + (R - 16) * Math.cos(a3), y1: cy + (R - 16) * Math.sin(a3),
      x2: cx + (R + 16) * Math.cos(a3), y2: cy + (R + 16) * Math.sin(a3),
      stroke: "#C43B2B", "stroke-width": 3,
    }));
    svg.appendChild(svgEl("text", {
      x: cx + (R + 24) * Math.cos(a3), y: cy + (R + 24) * Math.sin(a3),
      "text-anchor": "middle", fill: "#C43B2B", "font-size": 10.5, "font-weight": 700,
    }, "3.0%"));

    // Needle
    const av = toAngle(val);
    const nx = cx + (R - 14) * Math.cos(av);
    const ny = cy + (R - 14) * Math.sin(av);
    svg.appendChild(svgEl("line", { x1: cx, y1: cy, x2: nx, y2: ny, stroke: "#102A3A", "stroke-width": 3.5, "stroke-linecap": "round" }));
    svg.appendChild(svgEl("circle", { cx, cy, r: 7, fill: "#0B5D69", stroke: "#FFFFFF", "stroke-width": 2 }));

    // Center readout
    const diff = val - refVal;
    const diffColor = diff > 0.01 ? "#C43B2B" : diff < -0.01 ? "#1B7A4E" : "#4A6070";
    svg.appendChild(svgEl("text", { x: cx, y: cy + 32, "text-anchor": "middle", fill: "#102A3A", "font-size": 24, "font-weight": 700 }, `${fmtNum(val, 2)}%`));
    svg.appendChild(svgEl("text", { x: cx, y: cy + 48, "text-anchor": "middle", fill: diffColor, "font-size": 11.5, "font-weight": 600 }, `${diff >= 0 ? "+" : ""}${fmtNum(diff, 2)}% so với NPL hiện tại (${fmtNum(refVal, 2)}%)`));

    // Min/Max ticks
    svg.appendChild(svgEl("text", { x: cx - R, y: cy + 16, "text-anchor": "middle", fill: "#6C808E", "font-size": 10 }, "0%"));
    svg.appendChild(svgEl("text", { x: cx + R, y: cy + 16, "text-anchor": "middle", fill: "#6C808E", "font-size": 10 }, `${maxV}%`));

    host.appendChild(svg);
  }

  function renderTrajectoryChart(resUser, resBase, resStress) {
    const host = $("trajectoryChartHost");
    host.innerHTML = "";
    const W = 640, H = 245;
    const m = { t: 24, r: 28, b: 36, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const labels = ["Hiện tại (t)", "Quý t+1", "Quý t+2", "Quý t+3", "Quý t+4 (1 năm)"];
    const allY = [...resUser.path, ...resBase.path, ...resStress.path, resUser.ciUp, 3.3];
    const maxY = Math.max(...allY) * 1.15;

    const sx = (i) => m.l + (i / (labels.length - 1)) * pw;
    const sy = (v) => m.t + ph * (1 - v / maxY);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });

    // Grid
    for (let i = 0; i <= 4; i++) {
      const y = m.t + (ph / 4) * i;
      const v = maxY - (maxY / 4) * i;
      svg.appendChild(svgEl("line", { x1: m.l, y1: y, x2: W - m.r, y2: y, stroke: "#EAEFF3", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: m.l - 7, y: y + 4, "text-anchor": "end", fill: "#4A6070", "font-size": 10.5 }, `${v.toFixed(1)}%`));
    }

    // 3.0% SBV threshold
    const y3 = sy(3.0);
    svg.appendChild(svgEl("line", { x1: m.l, y1: y3, x2: W - m.r, y2: y3, stroke: "#C43B2B", "stroke-width": 1.3, "stroke-dasharray": "5 4" }));
    svg.appendChild(svgEl("text", { x: W - m.r - 4, y: y3 - 5, "text-anchor": "end", fill: "#C43B2B", "font-size": 10, "font-weight": 600 }, "Trần NHNN 3.0%"));

    const drawLine = (path, stroke, width, dash = "") => {
      const pts = path.map((v, i) => `${sx(i)},${sy(v)}`).join(" ");
      svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke, "stroke-width": width, "stroke-dasharray": dash }));
    };

    drawLine(resStress.path, "#C43B2B", 1.8, "3 3");
    drawLine(resBase.path, "#4A6070", 1.8, "5 4");

    // 95% CI vertical bar at t+1
    const x1 = sx(1);
    svg.appendChild(svgEl("line", { x1, y1: sy(resUser.ciLow), x2: x1, y2: sy(resUser.ciUp), stroke: "#0B5D69", "stroke-width": 2.2, opacity: 0.7 }));
    svg.appendChild(svgEl("line", { x1: x1 - 6, y1: sy(resUser.ciLow), x2: x1 + 6, y2: sy(resUser.ciLow), stroke: "#0B5D69", "stroke-width": 2 }));
    svg.appendChild(svgEl("line", { x1: x1 - 6, y1: sy(resUser.ciUp), x2: x1 + 6, y2: sy(resUser.ciUp), stroke: "#0B5D69", "stroke-width": 2 }));

    drawLine(resUser.path, "#0B5D69", 3.0);

    // Points + labels
    resUser.path.forEach((v, i) => {
      const x = sx(i), y = sy(v);
      const dot = svgEl("circle", { cx: x, cy: y, r: 4.5, fill: "#FFFFFF", stroke: "#0B5D69", "stroke-width": 2.4, style: "cursor:pointer" });
      dot.addEventListener("mousemove", (evt) => {
        const extra = i === 1 ? `<br>KTC 95%: [${fmtNum(resUser.ciLow, 2)}% – ${fmtNum(resUser.ciUp, 2)}%]` : "";
        showTooltip(evt, `
          <strong>${labels[i]}</strong>
          Đang mô phỏng: <b>${fmtNum(v, 2)}%</b>${extra}<br>
          Cơ sở: ${fmtNum(resBase.path[i], 2)}% | Căng thẳng: ${fmtNum(resStress.path[i], 2)}%
        `);
      });
      dot.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(dot);

      svg.appendChild(svgEl("text", { x, y: y - 10, "text-anchor": "middle", fill: "#102A3A", "font-size": 11, "font-weight": 700 }, `${fmtNum(v, 2)}%`));
      svg.appendChild(svgEl("text", { x, y: H - 10, "text-anchor": "middle", fill: "#4A6070", "font-size": 10.5 }, labels[i]));
    });

    host.appendChild(svg);
  }

  function renderClusterStressTable() {
    const cMap = Object.fromEntries(DATA.clusters.map((c) => [c.id, c]));
    const entities = [
      { name: "26 NH Lành mạnh (Toàn ngành)", avg: DATA.healthy26_avg },
      { name: "Cụm 0: Trụ cột Big 4 & SHB", avg: cMap[0] },
      { name: "Cụm 2: Tư nhân Bán lẻ", avg: cMap[2] },
      { name: "Cụm 1: NHTM Nhỏ & Trung bình", avg: cMap[1] },
    ];
    const presets = [
      { key: "favorable", label: "Phục hồi (Favorable)" },
      { key: "baseline", label: "Cơ sở (Baseline)" },
      { key: "stress", label: "Căng thẳng (Adverse Stress)" },
    ];

    const rows = [];
    entities.forEach((ent) => {
      presets.forEach((pr) => {
        const inp = scenarioInputsExact(ent.avg, pr.key);
        const res = olsPredictHorizon(inp, ent.avg.size, 4);
        rows.push({ entity: ent.name, scenario: pr.label, key: pr.key, base: ent.avg.npl, res });
      });
    });

    $("clusterStressTable").innerHTML = `
      <thead>
        <tr>
          <th>Nhóm Ngân hàng</th>
          <th>Kịch bản</th>
          <th class="num">NPL Gốc</th>
          <th class="num">Dự báo 1Q (t+1)</th>
          <th class="num">Khoảng tin cậy 95%</th>
          <th class="num">Tích lũy 4Q (t+4)</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            (r) => `
          <tr>
            <td><strong>${r.entity}</strong></td>
            <td>${r.scenario}</td>
            <td class="num">${fmtNum(r.base, 2)}%</td>
            <td class="num"><strong>${fmtNum(r.res.q1, 2)}%</strong></td>
            <td class="num">[${fmtNum(r.res.ciLow, 2)}% – ${fmtNum(r.res.ciUp, 2)}%]</td>
            <td class="num" style="font-weight:700;color:${r.res.q4 > 3.0 ? "#C43B2B" : "#102A3A"}">${fmtNum(r.res.q4, 2)}%</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  // ============================================================================
  // TAB 4: MODEL EVALUATION & TEST SET
  // ============================================================================
  function renderEvaluationTab() {
    const list = DATA.model_metrics[state.evalScope];
    $("leaderboardTitle").textContent =
      state.evalScope === "all_81"
        ? "Xếp hạng Hiệu năng Mô hình — Toàn bộ 81 quan sát Test (gồm NVB)"
        : "Xếp hạng Hiệu năng Mô hình — 26 NH lành mạnh (78 quan sát, loại NVB)";

    // Bar chart
    const host = $("leaderboardChartHost");
    host.innerHTML = "";
    const W = 680, H = 310;
    const m = { t: 12, r: 95, b: 30, l: 215 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const minR2 = Math.min(0, ...list.map((d) => d.r2));
    const maxR2 = 1.05;
    const sx = (v) => m.l + ((v - minR2) / (maxR2 - minR2)) * pw;
    const x0 = sx(0);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    svg.appendChild(svgEl("line", { x1: x0, y1: m.t, x2: x0, y2: m.t + ph, stroke: "#CBD5E1", "stroke-width": 1.2 }));

    const rowH = ph / list.length;
    list.forEach((d, i) => {
      const y = m.t + i * rowH + rowH * 0.16;
      const bh = rowH * 0.68;
      const xVal = sx(d.r2);
      const bx = Math.min(x0, xVal);
      const bw = Math.max(2, Math.abs(xVal - x0));
      const fill = i === 0 ? "#0B5D69" : i < 4 ? "#4A6070" : "#9FB0BC";

      svg.appendChild(svgEl("text", { x: m.l - 8, y: y + bh / 2 + 4, "text-anchor": "end", fill: "#102A3A", "font-size": 11, "font-weight": i === 0 ? 700 : 500 }, d.model));
      const rect = svgEl("rect", { x: bx, y, width: bw, height: bh, fill, rx: 3, style: "cursor:pointer" });
      rect.addEventListener("mousemove", (evt) => {
        showTooltip(evt, `
          <strong>#${i + 1} ${d.model}</strong>
          R² Test: <b>${fmtNum(d.r2, 4)}</b><br>
          MAE: <b>${fmtNum(d.mae, 4)}%</b> | RMSE: <b>${fmtNum(d.rmse, 4)}%</b><br>
          MAPE: ${fmtNum(d.mape, 2)}%
        `);
      });
      rect.addEventListener("mouseleave", hideTooltip);
      svg.appendChild(rect);

      svg.appendChild(svgEl("text", { x: Math.max(x0, xVal) + 6, y: y + bh / 2 + 4, fill: "#102A3A", "font-size": 10.8, "font-weight": 600 }, `R² ${fmtNum(d.r2, 4)}`));
    });

    [0, 0.5, 1.0].forEach((t) => {
      if (t >= minR2) svg.appendChild(svgEl("text", { x: sx(t), y: H - 8, "text-anchor": "middle", fill: "#4A6070", "font-size": 10.5 }, fmtNum(t, 1)));
    });
    host.appendChild(svg);

    // Metrics table
    $("metricsTable").innerHTML = `
      <thead>
        <tr>
          <th>#</th>
          <th>Mô hình</th>
          <th class="num">R² Test</th>
          <th class="num">MAE</th>
          <th class="num">RMSE</th>
          <th class="num">MAPE</th>
        </tr>
      </thead>
      <tbody>
        ${list
          .map(
            (d, i) => `
          <tr class="${i === 0 ? "is-current" : ""}">
            <td>${i + 1}</td>
            <td>${d.model}</td>
            <td class="num"><strong>${fmtNum(d.r2, 4)}</strong></td>
            <td class="num">${fmtNum(d.mae, 3)}%</td>
            <td class="num">${fmtNum(d.rmse, 3)}%</td>
            <td class="num">${fmtNum(d.mape, 1)}%</td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;

    renderActualVsPredChart();
  }

  function renderActualVsPredChart() {
    const host = $("avpChartHost");
    host.innerHTML = "";
    const W = 540, H = 330;
    const m = { t: 18, r: 22, b: 42, l: 48 };
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;

    const rows =
      state.evalScope === "healthy_78"
        ? DATA.test_predictions.filter((r) => r.bank !== "NVB")
        : DATA.test_predictions;

    const key = state.testModel;
    const maxV = Math.max(...rows.map((r) => Math.max(r.actual, r[key]))) * 1.08;

    const sx = (v) => m.l + (v / maxV) * pw;
    const sy = (v) => m.t + ph * (1 - v / maxV);

    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` });
    for (let i = 0; i <= 4; i++) {
      const v = (maxV / 4) * i;
      svg.appendChild(svgEl("line", { x1: m.l, y1: sy(v), x2: W - m.r, y2: sy(v), stroke: "#EAEFF3", "stroke-width": 1 }));
      svg.appendChild(svgEl("line", { x1: sx(v), y1: m.t, x2: sx(v), y2: m.t + ph, stroke: "#EAEFF3", "stroke-width": 1 }));
      svg.appendChild(svgEl("text", { x: m.l - 7, y: sy(v) + 4, "text-anchor": "end", fill: "#4A6070", "font-size": 10 }, `${v.toFixed(1)}%`));
      svg.appendChild(svgEl("text", { x: sx(v), y: H - m.b + 16, "text-anchor": "middle", fill: "#4A6070", "font-size": 10 }, `${v.toFixed(1)}%`));
    }

    // 45-degree perfect line
    svg.appendChild(svgEl("line", { x1: sx(0), y1: sy(0), x2: sx(maxV), y2: sy(maxV), stroke: "#4A6070", "stroke-width": 1.4, "stroke-dasharray": "5 4" }));

    svg.appendChild(svgEl("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: "#364F5E", "font-size": 11, "font-weight": 600 }, "NPL Thực tế quý t+1 (%)"));
    svg.appendChild(svgEl("text", { x: 14, y: m.t + ph / 2, "text-anchor": "middle", fill: "#364F5E", "font-size": 11, "font-weight": 600, transform: `rotate(-90 14 ${m.t + ph / 2})` }, "NPL Dự báo (%)"));

    rows.forEach((r) => {
      const isSel = r.bank === state.bank;
      const cx = sx(r.actual), cy = sy(r[key]);
      const dot = svgEl("circle", {
        cx, cy, r: isSel ? 6 : 4,
        fill: isSel ? "#C43B2B" : "#0B5D69",
        opacity: isSel ? 0.95 : 0.72,
        stroke: "#FFFFFF", "stroke-width": 1.2,
        style: "cursor:pointer",
      });
      dot.addEventListener("mousemove", (evt) => {
        const err = Math.abs(r.actual - r[key]);
        showTooltip(evt, `
          <strong>${r.bank} — ${r.time}</strong>
          Thực tế (t+1): <b>${fmtNum(r.actual, 2)}%</b><br>
          Dự báo: <b>${fmtNum(r[key], 2)}%</b><br>
          Sai số tuyệt đối: <b>${fmtNum(err, 2)}%</b>
        `);
      });
      dot.addEventListener("mouseleave", hideTooltip);
      dot.addEventListener("click", () => selectBank(r.bank));
      svg.appendChild(dot);
    });

    host.appendChild(svg);
  }

  function renderHC3Table() {
    $("hc3Table").innerHTML = `
      <thead>
        <tr>
          <th>Biến số</th>
          <th class="num">Hệ số B</th>
          <th class="num">p-value (HC3)</th>
          <th class="num">Std Beta</th>
          <th>Ý nghĩa (5%)</th>
        </tr>
      </thead>
      <tbody>
        ${DATA.ols_model.hc3_table
          .map(
            (r) => `
          <tr class="${r.significant ? "is-current" : ""}">
            <td><code>${r.feature}</code></td>
            <td class="num">${r.coef >= 0 ? "+" : ""}${fmtNum(r.coef, 5)}</td>
            <td class="num">${fmtNum(r.p_hc3, 5)}</td>
            <td class="num">${r.std_beta >= 0 ? "+" : ""}${fmtNum(r.std_beta, 4)}</td>
            <td><span class="sig-pill ${r.significant ? "sig-yes" : "sig-no"}">${r.significant ? "Có ý nghĩa" : "Không"}</span></td>
          </tr>`
          )
          .join("")}
      </tbody>
    `;
  }

  // Boot (supports optional URL params: ?bank=VCB&tab=stress&preset=stress)
  initControls();
  const urlParams = new URLSearchParams(window.location.search);
  const initBank = urlParams.get("bank");
  selectBank(initBank && getBankProfile(initBank) ? initBank : "VCB");
  const initTab = urlParams.get("tab");
  if (initTab) {
    const tabBtn = document.querySelector(`.nav-tab[data-tab="${initTab}"]`);
    if (tabBtn) tabBtn.click();
  }
  const initPreset = urlParams.get("preset");
  if (initPreset) {
    const pBtn = document.querySelector(`.preset-btn[data-preset="${initPreset}"]`);
    if (pBtn) pBtn.click();
  }
})();
