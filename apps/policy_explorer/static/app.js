/* History Policy Explorer — Frontend Controller & Native SVG Charts (Offline / Zero-CDN) */
(() => {
  "use strict";

  const COLORS = {
    navy: "#1b365d",
    teal: "#0f766e",
    charcoal: "#374151",
    orange: "#c25e00",
    purple: "#6d4c9e",
    olive: "#6b7280",
    muted: "#94a3b8",
    grid: "#e2e8f0",
    axis: "#475569",
    danger: "#b91c1c",
  };

  const state = {
    activeView: "studio",
    studioCohort: "retrospective",
    presets: [],
    activePresetId: null,
    lastCompile: null,
    lastDemoBatch: null,
    qrCohort: "retrospective",
    qrData: {},
    qrSelectedFamilies: new Set(),
    qrSort: { key: "auc", dir: "desc" },
    xdataMode: "quality",
    scaleData: null,
    scaleDomain: "native",
    concMetric: "rps",
    offeredMetric: "achieved_rps",
    storageWs: "spanning",
    netWorkers: 8,
    evidenceData: null,
  };

  const $ = (sel) => document.querySelector(sel);
  const $$ = (sel) => Array.from(document.querySelectorAll(sel));

  const fmtInt = (v) => (v == null ? "—" : Math.round(v).toLocaleString("en-US"));
  const fmtNum = (v, d = 2) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
  const fmtK = (v) => (v == null ? "—" : `${(Number(v) / 1000).toFixed(1)} k`);

  async function apiGet(url) {
    const res = await fetch(url);
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  async function apiPost(url, payload) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
    return data;
  }

  /* ---- Tooltip helper ---- */
  const tooltip = $("#svg-tooltip");
  function showTip(evt, html) {
    tooltip.innerHTML = html;
    tooltip.classList.add("visible");
    const pad = 12;
    let x = evt.clientX + pad;
    let y = evt.clientY + pad;
    if (x + 280 > window.innerWidth) x = evt.clientX - 280 - pad;
    if (y + 120 > window.innerHeight) y = evt.clientY - 120 - pad;
    tooltip.style.left = `${Math.max(8, x)}px`;
    tooltip.style.top = `${Math.max(8, y)}px`;
  }
  function hideTip() {
    tooltip.classList.remove("visible");
  }

  /* ---- SVG element helper ---- */
  function svgEl(tag, attrs = {}, text = null) {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
    if (text !== null) el.textContent = text;
    return el;
  }

  function clearSvg(svg) {
    while (svg.firstChild) svg.removeChild(svg.firstChild);
  }

  function drawAxes(svg, { W, H, m, xMin, xMax, yMin, yMax, xTicks, yTicks, xLabel, yLabel, xFmt, yFmt, logY = false }) {
    const pw = W - m.l - m.r;
    const ph = H - m.t - m.b;
    const sx = (v) => m.l + ((v - xMin) / Math.max(1e-12, xMax - xMin)) * pw;
    const sy = (v) => {
      if (logY) {
        const lv = Math.log10(Math.max(v, yMin));
        const l0 = Math.log10(yMin);
        const l1 = Math.log10(yMax);
        return m.t + ph - ((lv - l0) / Math.max(1e-12, l1 - l0)) * ph;
      }
      return m.t + ph - ((v - yMin) / Math.max(1e-12, yMax - yMin)) * ph;
    };

    // Grid & Y ticks
    for (const yt of yTicks) {
      const py = sy(yt);
      if (py < m.t - 2 || py > m.t + ph + 2) continue;
      svg.appendChild(svgEl("line", { x1: m.l, y1: py, x2: W - m.r, y2: py, stroke: COLORS.grid, "stroke-dasharray": "2,2" }));
      svg.appendChild(svgEl("text", { x: m.l - 7, y: py + 3.5, "text-anchor": "end", fill: COLORS.axis, "font-size": 10.5 }, yFmt(yt)));
    }
    // Grid & X ticks
    for (const xt of xTicks) {
      const px = sx(xt);
      if (px < m.l - 2 || px > W - m.r + 2) continue;
      svg.appendChild(svgEl("line", { x1: px, y1: m.t, x2: px, y2: m.t + ph, stroke: COLORS.grid, "stroke-dasharray": "2,2" }));
      svg.appendChild(svgEl("text", { x: px, y: m.t + ph + 15, "text-anchor": "middle", fill: COLORS.axis, "font-size": 10.5 }, xFmt(xt)));
    }

    // Main axes
    svg.appendChild(svgEl("line", { x1: m.l, y1: m.t, x2: m.l, y2: m.t + ph, stroke: COLORS.axis, "stroke-width": 1.1 }));
    svg.appendChild(svgEl("line", { x1: m.l, y1: m.t + ph, x2: W - m.r, y2: m.t + ph, stroke: COLORS.axis, "stroke-width": 1.1 }));

    // Axis titles
    svg.appendChild(svgEl("text", { x: m.l + pw / 2, y: H - 6, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11, "font-weight": 600 }, xLabel));
    const yLbl = svgEl("text", {
      x: 14, y: m.t + ph / 2, "text-anchor": "middle", fill: COLORS.axis, "font-size": 11, "font-weight": 600,
      transform: `rotate(-90 14 ${m.t + ph / 2})`,
    }, yLabel);
    svg.appendChild(yLbl);
    return { sx, sy, pw, ph };
  }

  function niceTicks(minV, maxV, count = 5) {
    const span = maxV - minV;
    if (span <= 0) return [minV];
    const step0 = span / count;
    const mag = Math.pow(10, Math.floor(Math.log10(step0)));
    const norm = step0 / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = [];
    const start = Math.ceil(minV / step) * step;
    for (let v = start; v <= maxV + 1e-12; v += step) out.push(Number(v.toPrecision(8)));
    return out;
  }

  /* ===================================================================== */
  /* NAVIGATION                                                            */
  /* ===================================================================== */
  function switchView(viewId) {
    state.activeView = viewId;
    $$(".nav-tab").forEach((b) => {
      const on = b.dataset.view === viewId;
      b.classList.toggle("active", on);
      b.setAttribute("aria-selected", on ? "true" : "false");
    });
    $$(".view-panel").forEach((p) => p.classList.toggle("active", p.id === `view-${viewId}`));
    if (viewId === "qr") loadQualityResource(state.qrCohort);
    if (viewId === "scalability") loadScalability();
    if (viewId === "evidence") loadEvidence();
  }

  $$(".nav-tab").forEach((b) => b.addEventListener("click", () => switchView(b.dataset.view)));

  /* ===================================================================== */
  /* VIEW 1: POLICY STUDIO                                                 */
  /* ===================================================================== */
  function setError(msg) {
    const box = $("#compile-error");
    if (!msg) {
      box.textContent = "";
      box.classList.remove("visible");
    } else {
      box.textContent = msg;
      box.classList.add("visible");
    }
  }

  function populateFormFromDoc(doc) {
    const p = doc.preferences;
    const alpha = Number(p.quality_weight);
    $("#ctrl-alpha").value = String(alpha);
    $("#ctrl-alpha-range").value = String(alpha);
    $("#alpha-display").textContent = `${alpha.toFixed(2)} (cost = ${(1 - alpha).toFixed(2)})`;
    $("#ctrl-revision").value = String(doc.revision);
    const cw = p.cost_weights || [1, 1, 1];
    // Preserve readable display ratios (show 1,1,1 when equal 1/3)
    const eq = Math.abs(cw[0] - cw[1]) < 1e-9 && Math.abs(cw[1] - cw[2]) < 1e-9;
    $("#ctrl-w-tok").value = eq ? "1" : String(Number(cw[0].toFixed(4)));
    $("#ctrl-w-bytes").value = eq ? "1" : String(Number(cw[1].toFixed(4)));
    $("#ctrl-w-macs").value = eq ? "1" : String(Number(cw[2].toFixed(4)));
    $("#ctrl-max-tokens").value = String(p.max_read_tokens);
    $("#ctrl-max-bytes").value = p.max_logical_bytes == null ? "" : String(p.max_logical_bytes);
    $("#ctrl-max-macs").value = p.max_linear_macs == null ? "" : String(p.max_linear_macs);
    $("#ctrl-avg-tokens").value = doc.average_tokens == null ? "" : String(doc.average_tokens);
  }

  function parseOptionalIntInput(id) {
    const raw = $(id).value.trim();
    if (raw === "") return null;
    const n = Number(raw);
    if (!Number.isInteger(n)) return n; // let backend reject non-integer strictly without silent clamping
    return n;
  }

  function readDocFromForm() {
    const alpha = Number($("#ctrl-alpha").value);
    const revRaw = Number($("#ctrl-revision").value);
    const maxTokRaw = Number($("#ctrl-max-tokens").value);
    const avgRaw = $("#ctrl-avg-tokens").value.trim();
    const avgVal = avgRaw === "" ? null : Number(avgRaw);
    return {
      revision: Number.isInteger(revRaw) ? revRaw : revRaw,
      preferences: {
        quality_weight: alpha,
        cost_weight: Number((1 - alpha).toFixed(12)),
        cost_weights: [
          Number($("#ctrl-w-tok").value),
          Number($("#ctrl-w-bytes").value),
          Number($("#ctrl-w-macs").value),
        ],
        max_read_tokens: Number.isInteger(maxTokRaw) ? maxTokRaw : maxTokRaw,
        max_logical_bytes: parseOptionalIntInput("#ctrl-max-bytes"),
        max_linear_macs: parseOptionalIntInput("#ctrl-max-macs"),
        grid: "original",
      },
      average_tokens: avgVal,
    };
  }

  function renderPresets() {
    const wrap = $("#preset-buttons");
    wrap.innerHTML = "";
    state.presets.forEach((pr) => {
      const btn = document.createElement("button");
      btn.className = `btn btn-preset${pr.id === state.activePresetId ? " active" : ""}`;
      btn.textContent = pr.label;
      btn.title = pr.description;
      btn.addEventListener("click", () => {
        state.activePresetId = pr.id;
        populateFormFromDoc(pr.document);
        renderPresets();
        compileCurrentDocument(pr.document);
      });
      wrap.appendChild(btn);
    });
  }

  async function bootstrapStudio(cohort) {
    state.studioCohort = cohort;
    $$("[data-studio-cohort]").forEach((b) => b.classList.toggle("active", b.dataset.studioCohort === cohort));
    setError(null);
    const data = await apiGet(`/api/bootstrap?cohort=${encodeURIComponent(cohort)}`);
    state.presets = data.presets;
    state.activePresetId = data.default_preset_id;
    const def = state.presets.find((p) => p.id === state.activePresetId) || state.presets[0];
    populateFormFromDoc(def.document);
    renderPresets();
    applyCompileResult(data.initial_compile, data.initial_demo_batch);
  }

  async function compileCurrentDocument(explicitDoc = null) {
    setError(null);
    const doc = explicitDoc || readDocFromForm();
    try {
      const res = await apiPost("/api/compile", { cohort: state.studioCohort, document: doc });
      applyCompileResult(res, res.demo_batch);
    } catch (err) {
      setError(err.message);
    }
  }

  function applyCompileResult(res, batch) {
    state.lastCompile = res;
    state.lastDemoBatch = batch;
    const d = res.derived;
    const p = res.compiled_plan;
    const cm = res.calibration_meta;

    $("#studio-cohort-badge").textContent =
      res.cohort === "retrospective"
        ? `Retrospective · ${fmtInt(cm.fit_requests)} val-fit reqs`
        : `Chronological · ${fmtInt(cm.fit_requests)} val-fit reqs (${cm.fit_users} users)`;

    // KPIs (Calibration estimates)
    if (d.is_mixture) {
      $("#kpi-plan").textContent = `K ∈ {${p.k_a}, ${p.k_b}}`;
      $("#kpi-plan-sub").textContent = `Mixture · p(${p.k_b})=${(d.prob_b * 100).toFixed(2)}%`;
    } else {
      $("#kpi-plan").textContent = `Fixed K = ${p.k_a}`;
      $("#kpi-plan-sub").textContent = "Fixed-budget policy (100%)";
    }
    $("#kpi-tokens").textContent = fmtNum(d.expected_tokens, 2);
    $("#kpi-tokens-sub").textContent = `−${fmtNum(d.reduction_vs_full_pct.tokens, 2)}% vs. Full (${fmtNum(d.full_reference.mean_tokens, 1)})`;
    $("#kpi-bytes").textContent = `${fmtNum(d.expected_logical_bytes, 0)} B`;
    $("#kpi-bytes-sub").textContent = `−${fmtNum(d.reduction_vs_full_pct.logical_bytes, 2)}% vs. Full`;
    $("#kpi-macs").textContent = fmtK(d.expected_linear_macs);
    $("#kpi-macs-sub").textContent = `−${fmtNum(d.reduction_vs_full_pct.linear_macs, 2)}% vs. Full`;
    $("#kpi-bce").textContent = fmtNum(d.expected_bce, 6);
    const bceD = d.reduction_vs_full_pct.bce_delta;
    $("#kpi-bce-sub").textContent = `${bceD >= 0 ? "+" : ""}${bceD.toFixed(6)} vs. Full`;
    $("#kpi-cost").textContent = fmtNum(d.expected_cost, 4);
    $("#kpi-obj-sub").textContent = `Obj: ${fmtNum(d.objective, 6)}`;

    renderArchivedMatch(res.archived_test_match);
    renderGeometryChart(res);
    renderConstraintsTable(res);
    runSingleAssignment();
    renderBatchDistribution(batch);
  }

  function renderArchivedMatch(match) {
    const badge = $("#archived-match-badge");
    const body = $("#archived-match-body");
    if (!match) {
      badge.className = "badge badge-orange";
      badge.textContent = "No Archived Test Match";
      body.innerHTML =
        `<div class="divider-note" style="margin-top:0;"><strong>No archived test evaluation for this exact plan.</strong> ` +
        `Custom operating points display validation calibration estimates above; test AUC, Log Loss, and serving latency are never interpolated from neighboring policies.</div>`;
      return;
    }
    badge.className = "badge badge-ok";
    badge.textContent = `Exact Match: ${match.policy_id}`;
    const ci =
      match.delta_auc != null && match.delta_auc_lo95 != null
        ? `${match.delta_auc >= 0 ? "+" : ""}${match.delta_auc.toFixed(6)} [${match.delta_auc_lo95 >= 0 ? "+" : ""}${match.delta_auc_lo95.toFixed(6)}, ${match.delta_auc_hi95 >= 0 ? "+" : ""}${match.delta_auc_hi95.toFixed(6)}]`
        : "—";
    body.innerHTML = `
      <div class="table-wrap" style="max-height:110px;">
        <table>
          <thead>
            <tr>
              <th>Archived Policy</th>
              <th class="num">Test AUC</th>
              <th class="num">&Delta;AUC vs. Full [95% CI]</th>
              <th class="num">Test gAUC</th>
              <th class="num">Test Log Loss</th>
              <th class="num">Realized Tok</th>
              <th class="num">Logical B</th>
              <th class="num">kMACs</th>
            </tr>
          </thead>
          <tbody>
            <tr class="row-highlight">
              <td><strong>${match.policy_id}</strong> <span class="badge badge-slate">${match.cohort}</span></td>
              <td class="num"><strong>${fmtNum(match.auc, 6)}</strong></td>
              <td class="num">${ci}</td>
              <td class="num">${fmtNum(match.gauc, 6)}</td>
              <td class="num">${fmtNum(match.logloss, 6)}</td>
              <td class="num">${fmtNum(match.read_tokens, 2)}</td>
              <td class="num">${fmtNum(match.logical_bytes, 1)}</td>
              <td class="num">${fmtK(match.linear_macs)}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="meta-foot"><span>${match.note}</span><span class="mono-inline">${match.revision.slice(0, 7)}:${match.artifact_path}</span></div>
    `;
  }

  function renderGeometryChart(res) {
    const svg = $("#svg-geometry");
    clearSvg(svg);
    const xKey = $("#geom-x-axis").value;
    const zoom100 = $("#geom-zoom-100").checked;
    const rows = res.constraints_by_k;
    const p = res.compiled_plan;
    const d = res.derived;

    const xLabelMap = {
      mean_tokens: "Calibration Mean Read Tokens",
      mean_logical_bytes: "Calibration Mean Logical Bytes (B)",
      mean_linear_macs: "Calibration Mean Linear MACs",
      normalized_cost: "Normalized Resource Cost",
    };

    const selectedXMap = {
      mean_tokens: d.expected_tokens,
      mean_logical_bytes: d.expected_logical_bytes,
      mean_linear_macs: d.expected_linear_macs,
      normalized_cost: d.expected_cost,
    };
    const selX = selectedXMap[xKey];
    const selY = d.expected_bce;

    const visibleRows = zoom100 && p.k_b <= 100 ? rows.filter((r) => r.k <= 100) : rows;
    const xVals = visibleRows.map((r) => r[xKey]).concat([selX]);
    const yVals = visibleRows.map((r) => r.mean_bce).concat([selY]);
    if (xKey === "mean_tokens" && p.average_tokens != null && (!zoom100 || p.average_tokens <= 105)) {
      xVals.push(p.average_tokens);
    }

    const xMin = 0;
    const xMax = Math.max(...xVals) * 1.12 || 1;
    const yMinRaw = Math.min(...yVals);
    const yMaxRaw = Math.max(...yVals);
    const yPad = Math.max(0.0005, (yMaxRaw - yMinRaw) * 0.16);
    const yMin = yMinRaw - yPad;
    const yMax = yMaxRaw + yPad;

    const W = 880, H = 280, m = { l: 68, r: 24, t: 18, b: 40 };
    const { sx, sy, ph } = drawAxes(svg, {
      W, H, m, xMin, xMax, yMin, yMax,
      xTicks: niceTicks(xMin, xMax, 6),
      yTicks: niceTicks(yMin, yMax, 5),
      xLabel: xLabelMap[xKey],
      yLabel: "Validation Mean BCE (lower is better)",
      xFmt: (v) => (xKey === "mean_linear_macs" ? `${(v / 1000).toFixed(0)}k` : xKey === "normalized_cost" ? v.toFixed(2) : v.toFixed(0)),
      yFmt: (v) => v.toFixed(4),
    });

    // Full History BCE horizontal reference line
    const fullY = sy(d.full_reference.mean_bce);
    if (fullY >= m.t && fullY <= m.t + ph) {
      svg.appendChild(svgEl("line", { x1: m.l, y1: fullY, x2: W - m.r, y2: fullY, stroke: COLORS.charcoal, "stroke-dasharray": "4,3", "stroke-width": 1.1 }));
      svg.appendChild(svgEl("text", { x: m.l + (W - m.l - m.r) * 0.74, y: fullY - 5, "text-anchor": "middle", fill: COLORS.charcoal, "font-size": 10, "font-weight": 600 }, `Full (K=2048) BCE: ${d.full_reference.mean_bce.toFixed(5)}`));
    }

    // Average budget reference line (only on mean_tokens / logical_bytes axes)
    if (p.average_tokens != null && (xKey === "mean_tokens" || xKey === "mean_logical_bytes")) {
      const targetXVal = xKey === "mean_logical_bytes" ? 16 * p.average_tokens : p.average_tokens;
      if (targetXVal <= xMax) {
        const vx = sx(targetXVal);
        svg.appendChild(svgEl("line", { x1: vx, y1: m.t, x2: vx, y2: m.t + ph, stroke: COLORS.orange, "stroke-dasharray": "5,3", "stroke-width": 1.3 }));
        svg.appendChild(svgEl("text", { x: vx + 5, y: m.t + 12, fill: COLORS.orange, "font-size": 10, "font-weight": 700 }, `Avg cap: ${p.average_tokens} tok`));
      }
    }

    // Lower convex envelope (only when quality-only on mean_tokens axis)
    const rowByK = Object.fromEntries(rows.map((r) => [r.k, r]));
    if (res.geometry.show_lower_convex_envelope && xKey === "mean_tokens" && res.geometry.lower_convex_envelope_ks.length >= 2) {
      const envVisible = res.geometry.lower_convex_envelope_ks.filter((k) => visibleRows.some((r) => r.k === k));
      if (envVisible.length >= 2) {
        const pts = envVisible.map((k) => `${sx(rowByK[k][xKey])},${sy(rowByK[k].mean_bce)}`).join(" ");
        svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: COLORS.teal, "stroke-width": 1.5, "stroke-dasharray": "4,2", opacity: 0.85 }));
      }
    }

    // Selected mixture segment
    if (d.is_mixture && rowByK[p.k_a] && rowByK[p.k_b]) {
      const ra = rowByK[p.k_a];
      const rb = rowByK[p.k_b];
      if (ra[xKey] <= xMax && rb[xKey] <= xMax) {
        svg.appendChild(svgEl("line", {
          x1: sx(ra[xKey]), y1: sy(ra.mean_bce), x2: sx(rb[xKey]), y2: sy(rb.mean_bce),
          stroke: COLORS.navy, "stroke-width": 2.4,
        }));
      }
    }

    // Fixed action points
    visibleRows.forEach((r) => {
      const cx = sx(r[xKey]);
      const cy = sy(r.mean_bce);
      const isSupport = d.support_ks.includes(r.k);
      const col = !r.hard_feasible ? COLORS.muted : isSupport ? COLORS.navy : COLORS.teal;
      const dot = svgEl("circle", {
        cx, cy, r: isSupport ? 5.5 : 4.5,
        fill: r.hard_feasible ? col : "#ffffff",
        stroke: r.hard_feasible ? "#0f172a" : COLORS.danger,
        "stroke-width": r.hard_feasible ? 1.1 : 1.5,
        "stroke-dasharray": r.hard_feasible ? "" : "2,1",
        style: "cursor:pointer;",
      });
      dot.addEventListener("mousemove", (e) => {
        showTip(e,
          `<strong>Fixed K = ${r.k}</strong> (${r.hard_feasible ? "Hard-cap feasible" : "Infeasible under hard caps"})<br>` +
          `Mean tokens: ${r.mean_tokens.toFixed(2)}<br>` +
          `Mean logical bytes: ${r.mean_logical_bytes.toFixed(1)} B<br>` +
          `Mean linear MACs: ${fmtInt(r.mean_linear_macs)}<br>` +
          `Validation BCE: ${r.mean_bce.toFixed(6)}`
        );
      });
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);

      const lblDy = r.k === 1 ? -9 : r.k === 0 ? -9 : 14;
      svg.appendChild(svgEl("text", {
        x: cx + (r.k === 0 ? 7 : 0), y: cy + lblDy,
        "text-anchor": r.k === 0 ? "start" : "middle",
        fill: r.hard_feasible ? COLORS.charcoal : COLORS.muted,
        "font-size": 9.8, "font-weight": isSupport ? 700 : 500,
      }, `K=${r.k}`));
    });

    // Selected operating point (star/diamond)
    const ox = sx(selX);
    const oy = sy(selY);
    const diamond = svgEl("polygon", {
      points: `${ox},${oy - 7.5} ${ox + 7.5},${oy} ${ox},${oy + 7.5} ${ox - 7.5},${oy}`,
      fill: COLORS.orange, stroke: "#0f172a", "stroke-width": 1.3, style: "cursor:pointer;",
    });
    diamond.addEventListener("mousemove", (e) => {
      showTip(e,
        `<strong>Selected Plan (${d.policy_type})</strong><br>` +
        `Support: K_a=${p.k_a}, K_b=${p.k_b}, p_b=${(d.prob_b * 100).toFixed(2)}%<br>` +
        `Expected tokens: ${d.expected_tokens.toFixed(2)}<br>` +
        `Expected bytes: ${d.expected_logical_bytes.toFixed(1)} B<br>` +
        `Expected MACs: ${fmtInt(d.expected_linear_macs)}<br>` +
        `Expected BCE: ${d.expected_bce.toFixed(6)}`
      );
    });
    diamond.addEventListener("mouseleave", hideTip);
    svg.appendChild(diamond);

    // Legend & Disclaimer
    const legendItems = [
      `<span class="legend-item"><span class="swatch" style="background:${COLORS.navy}"></span>Active support arm(s)</span>`,
      `<span class="legend-item"><span class="swatch" style="background:${COLORS.orange}"></span>Selected compiled operating point</span>`,
      `<span class="legend-item"><span class="swatch" style="background:${COLORS.teal}"></span>Feasible fixed action</span>`,
      `<span class="legend-item"><span class="swatch" style="background:#fff;border:1.5px dashed ${COLORS.danger}"></span>Hard-cap infeasible</span>`,
    ];
    if (res.geometry.show_lower_convex_envelope && xKey === "mean_tokens") {
      legendItems.push(`<span class="legend-item"><span class="swatch" style="background:${COLORS.teal};height:2px"></span>Lower BCE convex envelope (visual ref.)</span>`);
    }
    $("#geom-legend").innerHTML = legendItems.join("");
    $("#geom-disclaimer").textContent = res.geometry.show_lower_convex_envelope ? res.geometry.envelope_disclaimer : "Compiled plan minimizes the weighted validation-calibrated scalar objective under active constraints.";
    $("#geom-provenance").textContent = `${res.calibration_meta.revision.slice(0, 7)}:${res.calibration_meta.artifact_path}`;
  }

  function renderConstraintsTable(res) {
    const d = res.derived;
    $("#support-bounds-summary").textContent =
      `Max support nominal bounds: K ≤ ${d.max_support_nominal_tokens}, ${fmtInt(d.max_support_nominal_bytes)} B, ${fmtInt(d.max_support_nominal_macs)} MACs`;
    const tbody = $("#tbl-constraints tbody");
    tbody.innerHTML = "";
    res.constraints_by_k.forEach((c) => {
      const isSupport = d.support_ks.includes(c.k);
      const tr = document.createElement("tr");
      if (isSupport) tr.className = "row-highlight";
      else if (!c.hard_feasible) tr.className = "row-infeasible";

      const hardBadge = c.hard_feasible
        ? `<span class="badge badge-ok">Pass</span>`
        : `<span class="badge badge-danger">${!c.pass_max_read_tokens ? "Tok" : !c.pass_max_logical_bytes ? "Bytes" : "MACs"} Cap</span>`;

      let avgBadge = `<span class="badge badge-slate">No cap</span>`;
      if (res.compiled_plan.average_tokens != null) {
        if (c.fixed_within_average_budget) avgBadge = `<span class="badge badge-ok">Yes</span>`;
        else if (c.eligible_as_upper_mixture_arm) avgBadge = `<span class="badge badge-navy">Upper arm</span>`;
        else avgBadge = `<span class="badge badge-slate">Above</span>`;
      }

      tr.innerHTML = `
        <td><strong>K=${c.k}</strong>${isSupport ? ' <span class="badge badge-navy">In plan</span>' : ""}</td>
        <td class="num">${fmtInt(c.nominal_logical_bytes)}</td>
        <td class="num">${fmtInt(c.nominal_linear_macs)}</td>
        <td class="num">${fmtNum(c.mean_tokens, 2)}</td>
        <td>${hardBadge}</td>
        <td>${avgBadge}</td>
      `;
      tbody.appendChild(tr);
    });
  }

  async function runSingleAssignment() {
    if (!state.lastCompile) return;
    const key = $("#assign-key").value.trim();
    const availRaw = $("#assign-avail").value.trim();
    const avail = availRaw === "" ? null : Number(availRaw);
    try {
      const res = await apiPost("/api/assign", {
        cohort: state.studioCohort,
        document: state.lastCompile.input_document,
        key,
        available_history_length: avail,
        batch_prefix: "demo",
        batch_count: 100,
      });
      const s = res.single;
      let txt = `select("${s.key}") -> K=${s.selected_k}`;
      if (s.effective_tokens != null) {
        txt += ` | eff=${s.effective_tokens} tok (${fmtInt(s.modeled_logical_bytes)} B, ${fmtInt(s.modeled_linear_macs)} MACs)`;
      } else {
        txt += ` | nominal bound: ${fmtInt(s.nominal_logical_bytes_bound)} B, ${fmtInt(s.nominal_linear_macs_bound)} MACs`;
      }
      $("#assign-single-out").textContent = txt;
      renderBatchDistribution(res.batch);
    } catch (err) {
      $("#assign-single-out").textContent = `Error: ${err.message}`;
    }
  }

  function renderBatchDistribution(batch) {
    const wrap = $("#assign-batch-bars");
    if (!batch) return;
    const rowsHtml = batch.distribution
      .map(
        (item) => `
      <div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;font-size:12px;">
        <span class="mono-inline" style="width:54px;text-align:right;">K=${item.k}</span>
        <div class="bar-track"><div class="bar-fill" style="width:${(item.share * 100).toFixed(1)}%"></div></div>
        <span class="mono-inline" style="width:82px;text-align:right;">${item.count}/${batch.count} (${(item.share * 100).toFixed(0)}%)</span>
      </div>`
      )
      .join("");
    wrap.innerHTML = `<div class="card-subtitle" style="margin-bottom:6px;">Realized distribution across ${batch.key_range}:</div>${rowsHtml}`;
  }

  function exportJson(filename, obj, copyOnly) {
    const text = JSON.stringify(obj, null, 2);
    if (copyOnly) {
      navigator.clipboard?.writeText(text).then(
        () => ($("#export-status").textContent = `Copied ${filename} to clipboard.`),
        () => ($("#export-status").textContent = `Clipboard unavailable; use Download for ${filename}.`)
      );
      return;
    }
    const blob = new Blob([text + "\n"], { type: "application/json" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = filename;
    a.click();
    URL.revokeObjectURL(a.href);
    $("#export-status").textContent = `Downloaded ${filename}.`;
  }

  // Studio event wiring
  $$("[data-studio-cohort]").forEach((b) =>
    b.addEventListener("click", () => bootstrapStudio(b.dataset.studioCohort))
  );
  $("#ctrl-alpha-range").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    $("#ctrl-alpha").value = String(v);
    $("#alpha-display").textContent = `${v.toFixed(2)} (cost = ${(1 - v).toFixed(2)})`;
    state.activePresetId = null;
    renderPresets();
  });
  $("#ctrl-alpha").addEventListener("input", (e) => {
    const v = Number(e.target.value);
    if (!Number.isNaN(v) && v >= 0 && v <= 1) {
      $("#ctrl-alpha-range").value = String(v);
      $("#alpha-display").textContent = `${v.toFixed(2)} (cost = ${(1 - v).toFixed(2)})`;
    }
    state.activePresetId = null;
    renderPresets();
  });
  $("#btn-compile").addEventListener("click", () => compileCurrentDocument());
  $("#btn-reset-b30").addEventListener("click", () => {
    const b30 = state.presets.find((p) => p.id.includes("budget_30")) || state.presets[0];
    state.activePresetId = b30.id;
    populateFormFromDoc(b30.document);
    renderPresets();
    compileCurrentDocument(b30.document);
  });
  $("#geom-x-axis").addEventListener("change", () => state.lastCompile && renderGeometryChart(state.lastCompile));
  $("#geom-zoom-100").addEventListener("change", () => state.lastCompile && renderGeometryChart(state.lastCompile));
  $("#btn-assign").addEventListener("click", runSingleAssignment);
  $("#btn-copy-doc").addEventListener("click", () => state.lastCompile && exportJson(`policy_input_${state.studioCohort}.json`, state.lastCompile.input_document, true));
  $("#btn-dl-doc").addEventListener("click", () => state.lastCompile && exportJson(`policy_input_${state.studioCohort}.json`, state.lastCompile.input_document, false));
  $("#btn-copy-plan").addEventListener("click", () => state.lastCompile && exportJson(`compiled_plan_${state.studioCohort}.json`, state.lastCompile.compiled_plan, true));
  $("#btn-dl-plan").addEventListener("click", () => state.lastCompile && exportJson(`compiled_plan_${state.studioCohort}.json`, state.lastCompile.compiled_plan, false));

  /* ===================================================================== */
  /* VIEW 2: QUALITY-RESOURCE LAB                                          */
  /* ===================================================================== */
  async function loadQualityResource(cohort) {
    state.qrCohort = cohort;
    $$("[data-qr-cohort]").forEach((b) => b.classList.toggle("active", b.dataset.qrCohort === cohort));
    if (!state.qrData[cohort]) {
      state.qrData[cohort] = await apiGet(`/api/quality_resource?cohort=${encodeURIComponent(cohort)}`);
    }
    const d = state.qrData[cohort];
    state.qrSelectedFamilies = new Set(d.families);
    renderQrFixedChart();
    renderQrFamilyChips();
    renderQrPareto();
    renderQrTable();
    renderCrossDataset();
  }

  function renderQrFixedChart() {
    const d = state.qrData[state.qrCohort];
    if (!d) return;
    const metric = $("#qr-fixed-metric").value;
    const higherBetter = metric === "auc" || metric === "gauc";
    const dirEl = $("#qr-fixed-dir");
    dirEl.textContent = higherBetter ? "Higher is better" : "Lower is better";
    dirEl.className = `badge ${higherBetter ? "badge-teal" : "badge-orange"}`;

    const svg = $("#svg-qr-fixed");
    clearSvg(svg);
    const sweep = d.fixed_k_sweep;
    const fullRow = sweep.find((r) => r.k === 2048);
    const fullVal = fullRow[metric];
    const ys = sweep.map((r) => r[metric]);
    const yMinRaw = Math.min(...ys);
    const yMaxRaw = Math.max(...ys);
    const yPad = Math.max(1e-4, (yMaxRaw - yMinRaw) * 0.14);

    const W = 640, H = 270, m = { l: 64, r: 20, t: 18, b: 42 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin: 0, xMax: sweep.length - 1, yMin: yMinRaw - yPad, yMax: yMaxRaw + yPad,
      xTicks: sweep.map((_, i) => i),
      yTicks: niceTicks(yMinRaw - yPad, yMaxRaw + yPad, 5),
      xLabel: "Nominal Fixed-K Budget (14 evaluated points)",
      yLabel: metric.toUpperCase(),
      xFmt: (i) => String(sweep[Math.round(i)]?.k ?? ""),
      yFmt: (v) => (metric === "linear_macs" ? `${(v / 1000).toFixed(0)}k` : metric.includes("tokens") || metric.includes("bytes") ? v.toFixed(0) : v.toFixed(4)),
    });

    // Full History reference line
    const fy = sy(fullVal);
    svg.appendChild(svgEl("line", { x1: m.l, y1: fy, x2: W - m.r, y2: fy, stroke: COLORS.charcoal, "stroke-dasharray": "4,3" }));
    svg.appendChild(svgEl("text", { x: W - m.r - 4, y: fy - 5, "text-anchor": "end", fill: COLORS.charcoal, "font-size": 9.8, "font-weight": 600 }, `Full (2048): ${metric.includes("macs") ? fmtK(fullVal) : fmtNum(fullVal, metric.includes("tok") || metric.includes("byt") ? 1 : 4)}`));

    // Line
    const pts = sweep.map((r, i) => `${sx(i)},${sy(r[metric])}`).join(" ");
    svg.appendChild(svgEl("polyline", { points: pts, fill: "none", stroke: COLORS.navy, "stroke-width": 2 }));

    // CI error bars where actually archived
    const ciKeyLo = metric === "auc" ? "delta_auc_lo95" : metric === "gauc" && d.has_gauc_ci ? "delta_gauc_lo95" : metric === "logloss" && d.has_logloss_ci ? "delta_logloss_lo95" : null;
    const ciKeyHi = metric === "auc" ? "delta_auc_hi95" : metric === "gauc" && d.has_gauc_ci ? "delta_gauc_hi95" : metric === "logloss" && d.has_logloss_ci ? "delta_logloss_hi95" : null;

    sweep.forEach((r, i) => {
      const cx = sx(i);
      const cy = sy(r[metric]);
      if (ciKeyLo && r[ciKeyLo] != null && r[ciKeyHi] != null && r.k !== 2048) {
        const yLo = sy(fullVal + r[ciKeyLo]);
        const yHi = sy(fullVal + r[ciKeyHi]);
        svg.appendChild(svgEl("line", { x1: cx, y1: yLo, x2: cx, y2: yHi, stroke: COLORS.teal, "stroke-width": 1.3, opacity: 0.7 }));
      }
      const c = svgEl("circle", { cx, cy, r: r.k === 50 ? 5.2 : 4, fill: r.k === 50 ? COLORS.teal : COLORS.navy, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer;" });
      c.addEventListener("mousemove", (e) => {
        const ciStr = ciKeyLo && r[ciKeyLo] != null ? `<br>&Delta; vs. Full 95% CI: [${r[ciKeyLo].toFixed(5)}, ${r[ciKeyHi].toFixed(5)}]` : "";
        showTip(e, `<strong>Fixed-${r.k} (${d.cohort})</strong><br>AUC: ${r.auc.toFixed(6)} | gAUC: ${r.gauc.toFixed(6)}<br>Log Loss: ${r.logloss.toFixed(6)}<br>Read tok: ${r.read_tokens.toFixed(2)} | Bytes: ${r.logical_bytes.toFixed(0)} B${ciStr}`);
      });
      c.addEventListener("mouseleave", hideTip);
      c.addEventListener("click", () => {
        $("#qr-fixed-selected").textContent = `Fixed-${r.k}: AUC=${r.auc.toFixed(6)}, gAUC=${r.gauc.toFixed(6)}, LogLoss=${r.logloss.toFixed(6)}, ReadTok=${r.read_tokens.toFixed(2)}, Bytes=${r.logical_bytes.toFixed(0)} B`;
      });
      svg.appendChild(c);
    });

    $("#qr-fixed-ci-note").textContent =
      d.cohort === "chronological" && (metric === "gauc" || metric === "logloss")
        ? "Chronological 95% CIs are archived for AUC only (none for gAUC / Log Loss)."
        : ciKeyLo
        ? "Teal vertical bars show Full + paired 95% user-cluster bootstrap CI."
        : `${d.revision.slice(0, 7)}:${d.artifact_path}`;
  }

  function renderQrFamilyChips() {
    const d = state.qrData[state.qrCohort];
    const wrap = $("#qr-family-chips");
    wrap.innerHTML = "";
    const allBtn = document.createElement("button");
    allBtn.className = `chip${state.qrSelectedFamilies.size === d.families.length ? " active" : ""}`;
    allBtn.textContent = "All families";
    allBtn.addEventListener("click", () => {
      state.qrSelectedFamilies = new Set(d.families);
      renderQrFamilyChips();
      renderQrPareto();
      renderQrTable();
    });
    wrap.appendChild(allBtn);

    d.families.forEach((fam) => {
      const chip = document.createElement("button");
      chip.className = `chip${state.qrSelectedFamilies.has(fam) ? " active" : ""}`;
      chip.textContent = fam;
      chip.addEventListener("click", () => {
        if (state.qrSelectedFamilies.has(fam) && state.qrSelectedFamilies.size > 1) {
          state.qrSelectedFamilies.delete(fam);
        } else {
          state.qrSelectedFamilies.add(fam);
        }
        renderQrFamilyChips();
        renderQrPareto();
        renderQrTable();
      });
      wrap.appendChild(chip);
    });
  }

  function computeFilteredFrontier(points, maxQ) {
    const EPS = 1e-12;
    const nd = new Set();
    for (const p of points) {
      let dominated = false;
      for (const o of points) {
        const betterOrEqR = o.resource <= p.resource + EPS;
        const betterOrEqQ = maxQ ? o.quality >= p.quality - EPS : o.quality <= p.quality + EPS;
        const strictlyBetterR = o.resource < p.resource - EPS;
        const strictlyBetterQ = maxQ ? o.quality > p.quality + EPS : o.quality < p.quality - EPS;
        if (betterOrEqR && betterOrEqQ && (strictlyBetterR || strictlyBetterQ)) {
          dominated = true;
          break;
        }
      }
      if (!dominated) nd.add(p.policy);
    }
    return nd;
  }

  function renderQrPareto() {
    const d = state.qrData[state.qrCohort];
    if (!d) return;
    const qKey = $("#qr-pareto-q").value;
    const rKey = $("#qr-pareto-r").value;
    const maxQ = qKey !== "logloss";
    const isFullSet = state.qrSelectedFamilies.size === d.families.length;
    const archivedKey = `${qKey}|${rKey}`;
    const archivedRows = isFullSet && d.extended_pareto_datasets ? d.extended_pareto_datasets[archivedKey] : null;

    let plotRows;
    let ndSet;
    let modeLabel;
    let sourceLabel;
    if (archivedRows && archivedRows.length > 0) {
      plotRows = archivedRows;
      ndSet = new Set(archivedRows.filter((r) => r.non_dominated).map((r) => r.policy));
      modeLabel = "Authoritative archived extended frontier (includes matched context-free operating points)";
      sourceLabel = "algorithmic_extended_pareto.csv (125 configs)";
    } else {
      plotRows = d.policies
        .filter((p) => state.qrSelectedFamilies.has(p.family))
        .map((p) => ({
          policy: p.policy,
          family: p.family,
          equivalence_class: p.equivalence_class,
          quality: p[qKey],
          resource: p[rKey],
        }));
      ndSet = computeFilteredFrontier(plotRows, maxQ);
      modeLabel = isFullSet
        ? `${d.cohort === "chronological" ? "Chronological" : "Displayed"} empirical frontier (${plotRows.length} policies; exact ties preserved)`
        : `Filtered empirical frontier (${plotRows.length} displayed configs; does not imply full-comparator dominance)`;
      sourceLabel = isFullSet ? d.artifact_path.split("/").pop() : "Filtered subset";
    }

    const svg = $("#svg-qr-pareto");
    clearSvg(svg);
    const xs = plotRows.map((p) => p.resource);
    const ys = plotRows.map((p) => p.quality);
    const xMax = Math.max(...xs) * 1.06 || 1;
    const yMinRaw = Math.min(...ys);
    const yMaxRaw = Math.max(...ys);
    const yPad = Math.max(0.001, (yMaxRaw - yMinRaw) * 0.12);

    const W = 640, H = 260, m = { l: 62, r: 18, t: 16, b: 38 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin: 0, xMax, yMin: yMinRaw - yPad, yMax: yMaxRaw + yPad,
      xTicks: niceTicks(0, xMax, 5),
      yTicks: niceTicks(yMinRaw - yPad, yMaxRaw + yPad, 5),
      xLabel: rKey.replace("_", " "),
      yLabel: `${qKey.toUpperCase()} (${maxQ ? "higher" : "lower"} is better)`,
      xFmt: (v) => (rKey === "linear_macs" ? `${(v / 1000).toFixed(0)}k` : v.toFixed(0)),
      yFmt: (v) => v.toFixed(4),
    });

    // Group identical (resource, quality) coordinates so tied non-dominated configs stay transparent
    const groups = new Map();
    plotRows.forEach((p) => {
      const gk = `${p.resource.toFixed(6)}|${p.quality.toFixed(6)}`;
      if (!groups.has(gk)) groups.set(gk, []);
      groups.get(gk).push(p);
    });

    const ndGroups = [];
    for (const members of groups.values()) {
      if (members.some((p) => ndSet.has(p.policy))) {
        ndGroups.push(members);
      }
    }
    ndGroups.sort((a, b) => a[0].resource - b[0].resource);
    if (ndGroups.length >= 2) {
      svg.appendChild(svgEl("polyline", {
        points: ndGroups.map((g) => `${sx(g[0].resource)},${sy(g[0].quality)}`).join(" "),
        fill: "none", stroke: COLORS.charcoal, "stroke-width": 1.6, "stroke-dasharray": "4,2",
      }));
    }

    for (const members of groups.values()) {
      const rep = members[0];
      const isNd = members.some((p) => ndSet.has(p.policy));
      const isGhp = members.some((p) => p.family.toLowerCase().includes("global"));
      const isCf = members.some((p) => p.family.toLowerCase().includes("context-free matched"));
      const col = isGhp
        ? COLORS.navy
        : isCf
        ? COLORS.purple
        : rep.family.toLowerCase().includes("fixed")
        ? COLORS.teal
        : rep.family.toLowerCase().includes("extra") || rep.family.toLowerCase().includes("learned")
        ? COLORS.orange
        : COLORS.olive;
      const dot = svgEl("circle", {
        cx: sx(rep.resource), cy: sy(rep.quality), r: isGhp ? 4.9 : isNd ? 4.4 : 3.2,
        fill: isNd || isGhp ? col : "#cbd5e1",
        stroke: isNd ? "#0f172a" : "#ffffff",
        "stroke-width": isNd ? 1.15 : 0.6,
        opacity: isNd || isGhp ? 0.95 : 0.65,
        style: "cursor:pointer;",
      });
      const names = members.map((p) => p.policy);
      const labelHtml =
        names.length === 1
          ? `<strong>${rep.policy}</strong> (${rep.family})`
          : `<strong>${names.length} tied configs</strong>: ${names.slice(0, 4).join(", ")}${names.length > 4 ? ` (+${names.length - 4} more)` : ""}`;
      dot.addEventListener("mousemove", (e) => {
        showTip(
          e,
          `${labelHtml}<br>${qKey.toUpperCase()}: ${rep.quality.toFixed(6)}<br>${rKey}: ${rKey === "linear_macs" ? fmtInt(rep.resource) : rep.resource.toFixed(2)}<br>Non-dominated: ${isNd ? "Yes" : "No"}`
        );
      });
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);
    }

    const ndPolicyCount = plotRows.filter((p) => ndSet.has(p.policy)).length;
    $("#qr-pareto-status").textContent = `${modeLabel} — ${ndGroups.length} distinct frontier coordinates (${ndPolicyCount} configs incl. ties).`;
    $("#qr-pareto-source").textContent = sourceLabel;
  }

  function renderQrTable() {
    const d = state.qrData[state.qrCohort];
    if (!d) return;
    const q = ($("#qr-search").value || "").trim().toLowerCase();
    let rows = d.policies.filter(
      (p) => state.qrSelectedFamilies.has(p.family) && (!q || p.policy.toLowerCase().includes(q) || p.family.toLowerCase().includes(q))
    );
    const { key, dir } = state.qrSort;
    rows.sort((a, b) => {
      const av = a[key], bv = b[key];
      if (typeof av === "string") return dir === "asc" ? av.localeCompare(bv) : bv.localeCompare(av);
      return dir === "asc" ? av - bv : bv - av;
    });
    const eqCount = new Set(rows.map((r) => r.equivalence_class)).size;
    $("#qr-count-badge").textContent = `${rows.length} configs / ${eqCount} equiv. classes`;
    const tbody = $("#tbl-qr-policies tbody");
    tbody.innerHTML = rows
      .map(
        (r) => `
      <tr class="${r.family.toLowerCase().includes("global") ? "row-highlight" : ""}">
        <td><strong>${r.policy}</strong></td>
        <td>${r.family}</td>
        <td class="num">${fmtNum(r.auc, 6)}</td>
        <td class="num">${fmtNum(r.gauc, 6)}</td>
        <td class="num">${fmtNum(r.logloss, 6)}</td>
        <td class="num">${fmtNum(r.read_tokens, 2)}</td>
        <td class="num">${fmtNum(r.model_tokens, 2)}</td>
        <td class="num">${fmtNum(r.logical_bytes, 1)}</td>
        <td class="num">${fmtK(r.linear_macs)}</td>
        <td class="mono-inline">${r.equivalence_class}</td>
      </tr>`
      )
      .join("");
  }

  function renderCrossDataset() {
    const d = state.qrData[state.qrCohort];
    if (!d) return;
    const wrap = $("#xdata-grid");
    wrap.innerHTML = d.cross_dataset.datasets
      .map((ds) => {
        const p = ds.policies;
        const ci = ds.learned_minus_ghp;
        const ciTxt = ci.ci95 ? `${ci.delta_auc >= 0 ? "+" : ""}${ci.delta_auc.toFixed(4)} [${ci.ci95[0] >= 0 ? "+" : ""}${ci.ci95[0].toFixed(4)}, ${ci.ci95[1] >= 0 ? "+" : ""}${ci.ci95[1].toFixed(4)}]` : "—";
        const rows = [
          ["Full History", p.full],
          ["Fixed-50", p.fixed50],
          ["GHP q0.9", p["global_q0.9"]],
          ["Learned q0.9", p["extra_trees_q0.9"]],
        ]
          .map(([lbl, m]) =>
            state.xdataMode === "quality"
              ? `<tr><td>${lbl}</td><td class="num">${m.auc.toFixed(4)}</td><td class="num">${m.gauc.toFixed(4)}</td><td class="num">${m.bce.toFixed(4)}</td></tr>`
              : `<tr><td>${lbl}</td><td class="num">${m.mean_k.toFixed(1)}</td><td class="num">${fmtInt(m.mean_bytes)} B</td><td class="num">${((1 - m.mean_bytes / p.full.mean_bytes) * 100).toFixed(1)}%</td></tr>`
          )
          .join("");
        const head =
          state.xdataMode === "quality"
            ? "<tr><th>Policy</th><th class='num'>AUC</th><th class='num'>gAUC</th><th class='num'>BCE</th></tr>"
            : "<tr><th>Policy</th><th class='num'>Mean K</th><th class='num'>Bytes</th><th class='num'>Saved</th></tr>";
        return `
          <div class="card" style="margin-bottom:0;">
            <div style="font-weight:700;color:var(--navy);">${ds.dataset}</div>
            <div class="card-subtitle" style="margin-bottom:8px;">Label: ${ds.label} · ${ds.git_commit.slice(0, 7)}</div>
            <table><thead>${head}</thead><tbody>${rows}</tbody></table>
            <div class="meta-foot"><span>Learned &minus; GHP &Delta;AUC: <strong>${ciTxt}</strong></span></div>
          </div>`;
      })
      .join("");
  }

  $$("[data-qr-cohort]").forEach((b) => b.addEventListener("click", () => loadQualityResource(b.dataset.qrCohort)));
  $("#qr-fixed-metric").addEventListener("change", renderQrFixedChart);
  $("#qr-pareto-q").addEventListener("change", renderQrPareto);
  $("#qr-pareto-r").addEventListener("change", renderQrPareto);
  $("#qr-search").addEventListener("input", renderQrTable);
  $$("#tbl-qr-policies th.sortable").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (state.qrSort.key === k) state.qrSort.dir = state.qrSort.dir === "asc" ? "desc" : "asc";
      else state.qrSort = { key: k, dir: k === "policy" || k === "family" ? "asc" : "desc" };
      renderQrTable();
    });
  });
  $$("[data-xdata-mode]").forEach((b) =>
    b.addEventListener("click", () => {
      state.xdataMode = b.dataset.xdataMode;
      $$("[data-xdata-mode]").forEach((x) => x.classList.toggle("active", x === b));
      renderCrossDataset();
    })
  );

  /* ===================================================================== */
  /* VIEW 3: SCALABILITY LAB                                               */
  /* ===================================================================== */
  async function loadScalability() {
    if (!state.scaleData) {
      state.scaleData = await apiGet("/api/scalability");
      $("#scale-scope-banner").textContent = state.scaleData.scope_banner;
    }
    renderScaleMatched();
    renderScaleConcurrency();
    renderScaleOffered();
    renderScaleSustained();
    renderScaleStorage();
    renderScaleNetwork();
    updateDelayCalculator();
  }

  function renderScaleMatched() {
    const svg = $("#svg-scale-matched");
    clearSvg(svg);
    const isNative = state.scaleDomain === "native";
    const rows = isNative ? state.scaleData.native_matched.rows : state.scaleData.docker_8w.rows;
    const xs = rows.map((r) => r.p95_ms);
    const ys = rows.map((r) => r.auc);
    const xMin = Math.min(...xs) * 0.96;
    const xMax = Math.max(...xs) * 1.05;
    const yMin = Math.min(...ys) - 0.004;
    const yMax = Math.max(...ys) + 0.004;

    const W = 640, H = 250, m = { l: 60, r: 18, t: 16, b: 38 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin, xMax, yMin, yMax,
      xTicks: niceTicks(xMin, xMax, 5), yTicks: niceTicks(yMin, yMax, 5),
      xLabel: isNative ? "Native CPU Pilot p95 Latency (ms)" : "Published Docker 8w p95 Latency (ms)",
      yLabel: "Matched 256-Key AUC",
      xFmt: (v) => v.toFixed(isNative ? 2 : 1), yFmt: (v) => v.toFixed(3),
    });

    rows.forEach((r) => {
      const col = r.profile.includes("budget") ? COLORS.navy : r.profile.includes("fixed_50") ? COLORS.teal : r.profile.includes("2048") || r.profile === "q1" ? COLORS.charcoal : r.profile.includes("m5") || r.profile.includes("m6") ? COLORS.orange : COLORS.purple;
      const dot = svgEl("circle", { cx: sx(r.p95_ms), cy: sy(r.auc), r: 5, fill: col, stroke: "#0f172a", "stroke-width": 1, style: "cursor:pointer;" });
      dot.addEventListener("mousemove", (e) => {
        const extra = isNative
          ? `<br>CPU: ${r.cpu_ms_per_req.toFixed(3)} ms/req | RSS: ${r.rss_mib.toFixed(0)} MiB<br>Sel/Sto/Mod: ${r.mean_selector_ms.toFixed(3)} / ${r.mean_storage_ms.toFixed(3)} / ${r.mean_model_ms.toFixed(3)} ms`
          : `<br>RPS: ${r.rps.toFixed(1)} | p99: ${r.p99_ms.toFixed(2)} ms`;
        showTip(e, `<strong>${r.profile}</strong> (${r.engine})<br>256-key AUC: ${r.auc.toFixed(4)}<br>p95: ${r.p95_ms.toFixed(3)} ms | RPS: ${r.rps.toFixed(1)}${extra}`);
      });
      dot.addEventListener("mouseleave", hideTip);
      svg.appendChild(dot);
    });

    const thead = $("#tbl-scale-matched thead");
    const tbody = $("#tbl-scale-matched tbody");
    if (isNative) {
      thead.innerHTML = "<tr><th>Profile</th><th class='num'>256-AUC</th><th class='num'>p95 ms</th><th class='num'>RPS</th><th class='num'>CPU ms</th><th class='num'>RSS MiB</th><th class='num'>Sel/Sto ms</th></tr>";
      tbody.innerHTML = rows
        .map(
          (r) => `<tr class="${r.profile.startsWith("budget") ? "row-highlight" : ""}"><td><strong>${r.profile}</strong></td><td class="num">${r.auc.toFixed(4)}</td><td class="num">${r.p95_ms.toFixed(3)}</td><td class="num">${r.rps.toFixed(1)}</td><td class="num">${r.cpu_ms_per_req.toFixed(3)}</td><td class="num">${r.rss_mib.toFixed(0)}</td><td class="num">${r.mean_selector_ms.toFixed(3)}/${r.mean_storage_ms.toFixed(3)}</td></tr>`
        )
        .join("");
    } else {
      thead.innerHTML = "<tr><th>Profile</th><th class='num'>256-AUC</th><th class='num'>p95 ms</th><th class='num'>p99 ms</th><th class='num'>RPS</th><th class='num'>Logical B</th></tr>";
      tbody.innerHTML = rows
        .map(
          (r) => `<tr class="${r.profile.startsWith("budget") ? "row-highlight" : ""}"><td><strong>${r.profile}</strong></td><td class="num">${r.auc.toFixed(4)}</td><td class="num">${r.p95_ms.toFixed(2)}</td><td class="num">${r.p99_ms.toFixed(2)}</td><td class="num">${r.rps.toFixed(1)}</td><td class="num">${fmtInt(r.mean_logical_bytes)}</td></tr>`
        )
        .join("");
    }
  }

  function renderScaleConcurrency() {
    const svg = $("#svg-scale-concurrency");
    clearSvg(svg);
    const rows = state.scaleData.concurrency.rows;
    const workers = [1, 4, 8, 16, 32];
    const profiles = [
      ["budget_30", "GHP Budget-30", COLORS.navy, ""],
      ["fixed_50", "Fixed-50", COLORS.teal, "5,3"],
      ["fixed_2048", "Full History", COLORS.charcoal, "2,2"],
    ];
    const metric = state.concMetric;
    const W = 640, H = 255, m = { l: 62, r: 22, t: 18, b: 38 };

    const isLat = metric === "latency";
    const yMin = isLat ? 30 : 0;
    const yMax = isLat ? 2600 : metric === "rps" ? 640 : 200;
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin: 0, xMax: 4, yMin, yMax, logY: isLat,
      xTicks: [0, 1, 2, 3, 4],
      yTicks: isLat ? [50, 100, 250, 500, 1000, 2000] : niceTicks(yMin, yMax, 5),
      xLabel: "Concurrent HTTP Workers (2 CPUs / 6 GiB Docker)",
      yLabel: isLat ? "Latency (ms, log scale)" : metric === "rps" ? "Median Throughput (req/s)" : "Container CPU (% of 1 core)",
      xFmt: (i) => `${workers[i]}w`,
      yFmt: (v) => String(Math.round(v)),
    });

    profiles.forEach(([pk, lbl, col, dash]) => {
      const series = workers.map((w) => rows.find((r) => r.profile === pk && r.workers === w));
      const key = isLat ? "p95_ms" : metric === "rps" ? "rps" : "container_cpu_pct";
      svg.appendChild(svgEl("polyline", {
        points: series.map((r, i) => `${sx(i)},${sy(r[key])}`).join(" "),
        fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": dash,
      }));
      if (isLat) {
        svg.appendChild(svgEl("polyline", {
          points: series.map((r, i) => `${sx(i)},${sy(r.p99_ms)}`).join(" "),
          fill: "none", stroke: col, "stroke-width": 1.1, "stroke-dasharray": "2,2", opacity: 0.75,
        }));
      }
      series.forEach((r, i) => {
        const dot = svgEl("circle", { cx: sx(i), cy: sy(r[key]), r: 4.5, fill: col, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer;" });
        dot.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>${lbl} @ ${r.workers}w</strong><br>RPS: ${r.rps.toFixed(2)} | p95: ${r.p95_ms.toFixed(2)} ms | p99: ${r.p99_ms.toFixed(2)} ms<br>CPU: ${r.container_cpu_pct.toFixed(1)}% | Mem: ${r.container_mem_gb.toFixed(2)} GB`);
        });
        dot.addEventListener("mouseleave", hideTip);
        svg.appendChild(dot);
      });
    });

    // Direct 32w callouts
    const b30 = rows.find((r) => r.profile === "budget_30" && r.workers === 32);
    const full = rows.find((r) => r.profile === "fixed_2048" && r.workers === 32);
    if (metric === "rps") {
      svg.appendChild(svgEl("text", { x: sx(4) - 8, y: sy(b30.rps) - 8, "text-anchor": "end", fill: COLORS.navy, "font-size": 10.5, "font-weight": 700 }, `B30: ${b30.rps.toFixed(1)} req/s (10.25× Full)`));
      svg.appendChild(svgEl("text", { x: sx(3.95), y: sy(full.rps) - 24, "text-anchor": "end", fill: COLORS.charcoal, "font-size": 10.5, "font-weight": 700 }, `Full: ${full.rps.toFixed(1)} req/s (saturated)`));
    } else if (isLat) {
      svg.appendChild(svgEl("text", { x: sx(4) - 8, y: sy(full.p95_ms) - 8, "text-anchor": "end", fill: COLORS.charcoal, "font-size": 10.2, "font-weight": 700 }, `Full p95: 1,430.6 ms (p99: 1,906 ms)`));
      svg.appendChild(svgEl("text", { x: sx(4) - 8, y: sy(b30.p95_ms) - 10, "text-anchor": "end", fill: COLORS.navy, "font-size": 10.2, "font-weight": 700 }, `B30 p95: 70.1 ms (−95.1%)`));
    }
  }

  function renderScaleOffered() {
    const svg = $("#svg-scale-offered");
    clearSvg(svg);
    const rows = state.scaleData.offered_load.rows;
    const metric = state.offeredMetric;
    const xMin = 280, xMax = 1200;
    const yMin = 0;
    const yMax = metric === "achieved_rps" ? 1100 : metric === "drop_pct" ? 45 : 165;
    const W = 640, H = 255, m = { l: 58, r: 20, t: 18, b: 38 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin, xMax, yMin, yMax,
      xTicks: [300, 500, 700, 900, 1100],
      yTicks: niceTicks(yMin, yMax, 5),
      xLabel: "Absolute Offered Arrival Rate (req/s)",
      yLabel: metric === "achieved_rps" ? "Achieved RPS" : metric === "drop_pct" ? "Pre-Admission Drop %" : "Latency p95 (ms, unsummed)",
      xFmt: (v) => String(v), yFmt: (v) => String(Math.round(v)),
    });

    if (metric === "achieved_rps") {
      svg.appendChild(svgEl("line", { x1: sx(280), y1: sy(280), x2: sx(1100), y2: sy(1100), stroke: COLORS.muted, "stroke-dasharray": "3,3" }));
    }

    [["budget_30", "GHP Budget-30", COLORS.navy, ""], ["fixed_50", "Fixed-50", COLORS.teal, "5,3"]].forEach(([pk, lbl, col, dash]) => {
      const series = rows.filter((r) => r.profile === pk).sort((a, b) => a.offered_rps - b.offered_rps);
      svg.appendChild(svgEl("polyline", {
        points: series.map((r) => `${sx(r.offered_rps)},${sy(r[metric])}`).join(" "),
        fill: "none", stroke: col, "stroke-width": 2.1, "stroke-dasharray": dash,
      }));
      if (metric === "queue_p95_ms") {
        svg.appendChild(svgEl("polyline", {
          points: series.map((r) => `${sx(r.offered_rps)},${sy(r.p95_ms)}`).join(" "),
          fill: "none", stroke: col, "stroke-width": 1.3, "stroke-dasharray": "2,2", opacity: 0.7,
        }));
      }
      series.forEach((r) => {
        const dot = svgEl("circle", { cx: sx(r.offered_rps), cy: sy(r[metric]), r: 4.8, fill: col, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer;" });
        dot.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>${lbl} @ ${r.offered_rps.toFixed(1)} req/s (${r.load_factor}×)</strong><br>Achieved: ${r.achieved_rps.toFixed(1)} req/s | Drops: ${r.drop_pct.toFixed(2)}%<br>Queue p95: ${r.queue_p95_ms.toFixed(2)} ms | Resp. p95: ${r.p95_ms.toFixed(2)} ms`);
        });
        dot.addEventListener("mouseleave", hideTip);
        dot.addEventListener("click", () => {
          $("#offered-point-detail").innerHTML =
            `<strong>${lbl} (${r.load_factor}× ref, ${r.offered_rps.toFixed(2)} offered req/s):</strong> ` +
            `Offered ${fmtInt(r.offered)} | Admitted ${fmtInt(r.admitted)} | Completed ${fmtInt(r.completed)} | Pre-admission dropped ${fmtInt(r.dropped)} (${r.drop_pct.toFixed(2)}%) | Errors/Timeouts: ${r.errors}/${r.timeouts} | Queue p95 ${r.queue_p95_ms.toFixed(2)} ms, Response p95 ${r.p95_ms.toFixed(2)} ms (separate quantiles).`;
        });
        svg.appendChild(dot);
      });
    });
  }

  function renderScaleSustained() {
    const svg = $("#svg-scale-sustained");
    clearSvg(svg);
    const wins = state.scaleData.sustained_load.windows;
    const W = 640, H = 230, m = { l: 55, r: 18, t: 16, b: 36 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin: 0, xMax: 280, yMin: 0, yMax: 55,
      xTicks: [0, 60, 120, 180, 240, 270], yTicks: [0, 10, 20, 30, 40, 50],
      xLabel: "30-Second Window Start Offset (s)", yLabel: "Window Response p95 (ms)",
      xFmt: (v) => `${v}s`, yFmt: (v) => String(v),
    });

    [["fixed_50", "Fixed-50 (444.5 req/s offered)", COLORS.teal, "5,3"], ["budget_30", "GHP Budget-30 (347.3 req/s offered)", COLORS.navy, ""]].forEach(([pk, lbl, col, dash]) => {
      const s = wins.filter((w) => w.profile === pk).sort((a, b) => a.offset_s - b.offset_s);
      svg.appendChild(svgEl("polyline", { points: s.map((w) => `${sx(w.offset_s)},${sy(w.p95_ms)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2, "stroke-dasharray": dash }));
      s.forEach((w) => {
        const dot = svgEl("circle", { cx: sx(w.offset_s), cy: sy(w.p95_ms), r: 4, fill: col, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer;" });
        dot.addEventListener("mousemove", (e) => showTip(e, `<strong>${lbl}</strong><br>Window t=${w.offset_s}–${w.offset_s + 30}s<br>Resp. p95: ${w.p95_ms.toFixed(2)} ms | Queue p95: ${w.queue_p95_ms.toFixed(2)} ms<br>Completed: ${fmtInt(w.completed)} | Dropped: ${w.dropped}`));
        dot.addEventListener("mouseleave", hideTip);
        svg.appendChild(dot);
      });
    });

    const sums = state.scaleData.sustained_load.rows;
    $("#sustained-summary-strip").innerHTML = sums
      .map((r) => `<span><strong>${r.profile}</strong> (${r.offered_rps.toFixed(1)} req/s): ${fmtInt(r.completed)} done, ${r.drop_pct.toFixed(3)}% drop, resp p95 ${r.p95_ms.toFixed(2)} ms</span>`)
      .join("");
  }

  function renderScaleStorage() {
    const svg = $("#svg-scale-storage");
    clearSvg(svg);
    const ws = state.storageWs;
    const rows = state.scaleData.storage_scaling.rows.filter((r) => r.working_set === ws);
    const scales = [1, 2, 5, 10];
    const W = 640, H = 230, m = { l: 55, r: 18, t: 16, b: 36 };
    const { sx, sy } = drawAxes(svg, {
      W, H, m, xMin: 0, xMax: 3, yMin: 35, yMax: 74,
      xTicks: [0, 1, 2, 3], yTicks: [40, 50, 60, 70],
      xLabel: `Cloned Keyspace Scale (${ws} placement)`, yLabel: "Docker 8w HTTP p95 (ms)",
      xFmt: (i) => `${scales[i]}×`, yFmt: (v) => String(v),
    });

    [["fixed_50", "Fixed-50", COLORS.teal, ""], ["fixed_2048", "Full History", COLORS.orange, "5,3"]].forEach(([pk, lbl, col, dash]) => {
      const s = scales.map((sc) => rows.find((r) => r.profile === pk && r.scale === sc));
      svg.appendChild(svgEl("polyline", { points: s.map((r, i) => `${sx(i)},${sy(r.p95_ms)}`).join(" "), fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": dash }));
      s.forEach((r, i) => {
        const dot = svgEl("circle", { cx: sx(i), cy: sy(r.p95_ms), r: 4.8, fill: col, stroke: "#fff", "stroke-width": 1, style: "cursor:pointer;" });
        dot.addEventListener("mousemove", (e) => showTip(e, `<strong>${lbl} @ ${r.scale}× (${ws})</strong><br>Histories: ${fmtInt(r.histories)} | Rows: ${(r.token_rows / 1e6).toFixed(1)}M | Size: ${r.snapshot_mib.toFixed(1)} MiB<br>Docker p95: ${r.p95_ms.toFixed(2)} ms (${r.rps.toFixed(1)} req/s)<br>Warm native lookup p95: ${r.native_index_p95_ms.toFixed(3)} ms<br>Build/verify: ${r.build_verify_s.toFixed(2)} s | Reopen: ${r.signed_reopen_s.toFixed(3)} s`));
        dot.addEventListener("mouseleave", hideTip);
        svg.appendChild(dot);
      });
    });

    const r1 = rows.find((r) => r.profile === "fixed_50" && r.scale === 1);
    const r10 = rows.find((r) => r.profile === "fixed_50" && r.scale === 10);
    $("#storage-build-strip").innerHTML =
      `<span>1×→10× size: ${r1.snapshot_mib.toFixed(1)}→${r10.snapshot_mib.toFixed(1)} MiB (${fmtInt(r10.histories)} histories, ${(r10.token_rows / 1e6).toFixed(1)}M rows)</span>` +
      `<span>Warm native Fixed-50 lookup p95: ${r1.native_index_p95_ms.toFixed(3)}→${r10.native_index_p95_ms.toFixed(3)} ms</span>`;
  }

  function renderScaleNetwork() {
    const svg = $("#svg-scale-network");
    clearSvg(svg);
    const w = state.netWorkers;
    const envs = ["local_direct", "rpc_loopback", "same_zone_fast", "remote_moderate", "remote_constrained"];
    const envShort = ["Local direct", "Loopback", "0.5ms/1G", "2ms/100M", "10ms/10M"];
    const rows = state.scaleData.network_sensitivity.rows.filter((r) => r.workers === w);
    const profs = [
      ["budget_30", "GHP B30", COLORS.navy, -16],
      ["fixed_50", "Fixed-50", COLORS.teal, 0],
      ["fixed_2048", "Full", COLORS.charcoal, 16],
    ];
    const maxP95 = Math.max(...rows.map((r) => r.p95_ms)) * 1.15;
    const W = 640, H = 245, m = { l: 55, r: 18, t: 18, b: 38 };
    const { sx, sy, ph } = drawAxes(svg, {
      W, H, m, xMin: -0.6, xMax: 4.6, yMin: 0, yMax: maxP95,
      xTicks: [0, 1, 2, 3, 4], yTicks: niceTicks(0, maxP95, 5),
      xLabel: `Controlled Storage Network Environment (${w} workers)`, yLabel: "Median Trial p95 Latency (ms)",
      xFmt: (i) => envShort[i], yFmt: (v) => String(Math.round(v)),
    });

    envs.forEach((env, i) => {
      profs.forEach(([pk, lbl, col, dx]) => {
        const r = rows.find((x) => x.environment === env && x.profile === pk);
        if (!r) return;
        const bx = sx(i) + dx - 7;
        const by = sy(r.p95_ms);
        const bh = m.t + ph - by;
        const rect = svgEl("rect", { x: bx, y: by, width: 14, height: Math.max(1, bh), fill: col, opacity: 0.9, style: "cursor:pointer;" });
        rect.addEventListener("mousemove", (e) => {
          showTip(e, `<strong>${lbl} · ${r.env_label} (${w}w)</strong><br>p95: ${r.p95_ms.toFixed(2)} ms | p99: ${r.p99_ms.toFixed(2)} ms | RPS: ${r.rps.toFixed(1)}<br>RPC body: ${r.mean_rpc_body_bytes.toFixed(1)} B | Injected: ${r.mean_injected_ms.toFixed(2)} ms`);
        });
        rect.addEventListener("mouseleave", hideTip);
        svg.appendChild(rect);
      });
    });

    const b30rc = rows.find((x) => x.environment === "remote_constrained" && x.profile === "budget_30");
    const fullrc = rows.find((x) => x.environment === "remote_constrained" && x.profile === "fixed_2048");
    if (b30rc && fullrc) {
      $("#net-selected-info").textContent = `Remote constrained (${w}w): B30 p95 ${b30rc.p95_ms.toFixed(2)} ms (${b30rc.mean_rpc_body_bytes.toFixed(0)} B) vs. Full ${fullrc.p95_ms.toFixed(2)} ms (${fullrc.mean_rpc_body_bytes.toFixed(0)} B).`;
    }
  }

  function updateDelayCalculator() {
    const base = Math.max(0, Number($("#calc-base-ms").value) || 0);
    const mbps = Math.max(0.001, Number($("#calc-mbps").value) || 10);
    const bytes = Math.max(0, Number($("#calc-bytes").value) || 0);
    const xfer = (8 * bytes) / (mbps * 1000);
    const total = base + xfer;
    const fullTotal = base + (8 * 7815.52) / (mbps * 1000);
    $("#calc-out-ms").textContent = `${total.toFixed(2)} ms`;
    $("#calc-out-parts").textContent = `Base ${base.toFixed(2)} + Transfer ${xfer.toFixed(2)} ms`;
    $("#calc-full-ms").textContent = `${fullTotal.toFixed(2)} ms`;
    const diff = total - fullTotal;
    $("#calc-diff-ms").textContent = `Modeled diff: ${diff >= 0 ? "+" : ""}${diff.toFixed(2)} ms`;
  }

  $$("[data-scale-domain]").forEach((b) =>
    b.addEventListener("click", () => {
      state.scaleDomain = b.dataset.scaleDomain;
      $$("[data-scale-domain]").forEach((x) => x.classList.toggle("active", x === b));
      renderScaleMatched();
    })
  );
  $$("[data-conc-metric]").forEach((b) =>
    b.addEventListener("click", () => {
      state.concMetric = b.dataset.concMetric;
      $$("[data-conc-metric]").forEach((x) => x.classList.toggle("active", x === b));
      renderScaleConcurrency();
    })
  );
  $$("[data-offered-metric]").forEach((b) =>
    b.addEventListener("click", () => {
      state.offeredMetric = b.dataset.offeredMetric;
      $$("[data-offered-metric]").forEach((x) => x.classList.toggle("active", x === b));
      renderScaleOffered();
    })
  );
  $$("[data-stor-ws]").forEach((b) =>
    b.addEventListener("click", () => {
      state.storageWs = b.dataset.storWs;
      $$("[data-stor-ws]").forEach((x) => x.classList.toggle("active", x === b));
      renderScaleStorage();
    })
  );
  $$("[data-net-w]").forEach((b) =>
    b.addEventListener("click", () => {
      state.netWorkers = Number(b.dataset.netW);
      $$("[data-net-w]").forEach((x) => x.classList.toggle("active", x === b));
      renderScaleNetwork();
    })
  );
  ["#calc-base-ms", "#calc-mbps", "#calc-bytes"].forEach((id) => $(id).addEventListener("input", updateDelayCalculator));

  /* ===================================================================== */
  /* VIEW 4: EVIDENCE & METHODOLOGY                                        */
  /* ===================================================================== */
  async function loadEvidence() {
    if (!state.evidenceData) {
      state.evidenceData = await apiGet("/api/evidence");
    }
    const d = state.evidenceData;
    $("#ev-artifact-count").textContent = `${d.allowlisted_artifacts.length} Verified Pinned Artifacts`;
    $("#ev-cohorts").innerHTML = d.cohorts
      .map(
        (c) => `
      <div class="card" style="margin-bottom:0;">
        <div class="card-header">
          <h2 class="card-title">${c.name}</h2>
          <span class="badge badge-navy">${c.revision.slice(0, 7)}</span>
        </div>
        <div style="font-size:12px; display:grid; gap:4px; color:var(--ink-secondary);">
          <div><strong>Branch:</strong> <span class="mono-inline">${c.branch}</span></div>
          <div><strong>Splits:</strong> ${c.splits}</div>
          <div><strong>Calibration:</strong> ${c.calibration}</div>
          <div><strong>Checkpoint SHA-256:</strong> <span class="mono-inline">${c.checkpoint_sha256.slice(0, 16)}…</span></div>
          <div><strong>Vocab SHA-256:</strong> <span class="mono-inline">${c.vocab_sha256.slice(0, 16)}…</span></div>
          ${c.snapshot_id ? `<div><strong>Snapshot ID:</strong> <span class="mono-inline">${c.snapshot_id}</span></div>` : ""}
          ${c.test_history_oov_rate != null ? `<div><strong>Test history-token OOV:</strong> <strong>${(c.test_history_oov_rate * 100).toFixed(2)}%</strong></div>` : ""}
          <p style="margin:6px 0 0;">${c.scope}</p>
        </div>
      </div>`
      )
      .join("");

    $("#ev-boundaries").innerHTML = d.methodological_boundaries.map((b) => `<li>${b}</li>`).join("");
    $("#tbl-ev-manifest tbody").innerHTML = d.allowlisted_artifacts
      .map(
        (a) => `
      <tr>
        <td class="mono-inline">${a.key}</td>
        <td><span class="badge badge-slate">${a.cohort}</span></td>
        <td class="mono-inline">${a.revision.slice(0, 7)}</td>
        <td class="mono-inline">${a.path}</td>
        <td class="mono-inline">${a.sha256.slice(0, 12)}…</td>
        <td>${a.purpose}</td>
      </tr>`
      )
      .join("");
  }

  /* ---- Initial load (supports #studio, #qr, #scalability, #evidence) ---- */
  const initView = (window.location.hash || "").replace("#", "");
  bootstrapStudio("retrospective")
    .then(() => {
      if (["studio", "qr", "scalability", "evidence"].includes(initView) && initView !== "studio") {
        switchView(initView);
      }
    })
    .catch((err) => setError(`Initialization failed: ${err.message}`));
})();
