/**
 * Chapter 04 — Multi-Horizon Forecast, Tail-Risk Deep-Dive (Error Deciles + Scatter Cloud),
 * and Feature-Group Ablation Study with choreographed spring animations & SpringCrosshair.
 */

import {
  clearNode,
  createEdgeSafeCallout,
  createSvgUnderlineIndicator,
  el,
  formatUtcDateTime,
  kineticBtn,
  positionEdgeSafeCallout,
  svgEl,
} from "./dom.js";
import {
  SpringCrosshair,
  SpringValue,
  buildBandSvgPath,
  buildLinearSvgPath,
  buildSmoothSvgPath,
  prefersReducedMotion,
  syncSvgUnderlineRect,
} from "./spring.js";

const SVG_W = 860;
const SVG_H = 296;
const PAD = { top: 28, right: 20, bottom: 32, left: 50 };

export class ForecastInspector {
  constructor(container, artifacts) {
    this.container = container;
    this.artifacts = artifacts;
    this.activeSeason = "Q2_Spring";
    this.activeHorizon = 1;
    this.activeTab = "forecasts";
    this.regretMode = "deciles"; // "deciles" | "scatter"
    this.scatterMetric = "regret_vs_immediate"; // "regret_vs_immediate" | "regret_vs_oracle"
    this.showOfficialRef = true;
    this.showPersistence = false;

    this.lineX = new SpringValue(8, { stiffness: 260, damping: 24, mass: 1 });
    this.lineW = new SpringValue(32, { stiffness: 260, damping: 24, mass: 1 });
    this.lineRaf = 0;
    this.lineLast = 0;

    this.animRafs = [];
    this.crosshair = new SpringCrosshair({ stiffness: 320, damping: 28 });

    this._renderShell();
    this.render();
  }

  setSeason(foldName) {
    this.activeSeason = foldName;
    this.render();
  }

  _clearAnims() {
    for (const id of this.animRafs) {
      cancelAnimationFrame(id);
    }
    this.animRafs = [];
    this.crosshair.hide();
  }

  _animateStrokeDraw(pathEl, lengthHint = 1200) {
    if (prefersReducedMotion()) {
      return;
    }
    const len = typeof pathEl.getTotalLength === "function" ? Math.ceil(pathEl.getTotalLength()) : lengthHint;
    pathEl.setAttribute("stroke-dasharray", String(len));
    pathEl.setAttribute("stroke-dashoffset", String(len));
    const start = performance.now();
    const duration = 680;
    const tick = (now) => {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      pathEl.setAttribute("stroke-dashoffset", (len * (1 - eased)).toFixed(1));
      if (t < 1) {
        this.animRafs.push(requestAnimationFrame(tick));
      } else {
        pathEl.removeAttribute("stroke-dasharray");
        pathEl.removeAttribute("stroke-dashoffset");
      }
    };
    this.animRafs.push(requestAnimationFrame(tick));
  }

  _animateRectWidth(rectEl, targetWidth, delayMs = 0) {
    if (prefersReducedMotion()) {
      rectEl.setAttribute("width", targetWidth.toFixed(1));
      return;
    }
    const s = new SpringValue(0, { stiffness: 210, damping: 22, mass: 1 });
    const startT = performance.now() + delayMs;
    let last = startT;
    rectEl.setAttribute("width", "0");

    const tick = (now) => {
      if (now < startT) {
        this.animRafs.push(requestAnimationFrame(tick));
        return;
      }
      if (s.target !== targetWidth) {
        s.setTarget(targetWidth);
      }
      const dt = Math.min((now - last) / 1000, 0.032);
      last = now;
      const moving = s.step(dt);
      rectEl.setAttribute("width", Math.max(0, s.value).toFixed(1));
      if (moving) {
        this.animRafs.push(requestAnimationFrame(tick));
      }
    };
    this.animRafs.push(requestAnimationFrame(tick));
  }

  _animateBarHeight(rectEl, bottomY, targetH, delayMs = 0) {
    if (prefersReducedMotion()) {
      rectEl.setAttribute("y", (bottomY - targetH).toFixed(1));
      rectEl.setAttribute("height", Math.max(2, targetH).toFixed(1));
      return;
    }
    const s = new SpringValue(0, { stiffness: 200, damping: 21, mass: 1 });
    const startT = performance.now() + delayMs;
    let last = startT;
    rectEl.setAttribute("y", String(bottomY));
    rectEl.setAttribute("height", "0");

    const tick = (now) => {
      if (now < startT) {
        this.animRafs.push(requestAnimationFrame(tick));
        return;
      }
      if (s.target !== targetH) {
        s.setTarget(targetH);
      }
      const dt = Math.min((now - last) / 1000, 0.032);
      last = now;
      const moving = s.step(dt);
      const h = Math.max(2, s.value);
      rectEl.setAttribute("y", (bottomY - h).toFixed(1));
      rectEl.setAttribute("height", h.toFixed(1));
      if (moving) {
        this.animRafs.push(requestAnimationFrame(tick));
      }
    };
    this.animRafs.push(requestAnimationFrame(tick));
  }

  _animateCircleRadius(circleEl, targetR, delayMs = 0) {
    if (prefersReducedMotion()) {
      circleEl.setAttribute("r", targetR.toFixed(1));
      return;
    }
    const s = new SpringValue(0, { stiffness: 240, damping: 18, mass: 1 });
    const startT = performance.now() + delayMs;
    let last = startT;
    circleEl.setAttribute("r", "0");

    const tick = (now) => {
      if (now < startT) {
        this.animRafs.push(requestAnimationFrame(tick));
        return;
      }
      if (s.target !== targetR) {
        s.setTarget(targetR);
      }
      const dt = Math.min((now - last) / 1000, 0.032);
      last = now;
      const moving = s.step(dt);
      circleEl.setAttribute("r", Math.max(0.5, s.value).toFixed(2));
      if (moving) {
        this.animRafs.push(requestAnimationFrame(tick));
      }
    };
    this.animRafs.push(requestAnimationFrame(tick));
  }

  _renderShell() {
    clearNode(this.container);
    const frame = el("div", { className: "chapter-frame" });
    frame.appendChild(el("div", { className: "chapter-rule-draw", "aria-hidden": "true" }));

    this.horizonTrack = el("div", {
      className: "ed-tab-track",
      role: "tablist",
      "aria-label": "Forecast Horizon Switcher",
    });
    const indicator = createSvgUnderlineIndicator(this.horizonTrack);
    this.horizonBgSvg = indicator.bgSvg;
    this.horizonRect = indicator.rect;

    this.horizonBtns = {};
    for (const h of this.artifacts.metrics.horizons_hours) {
      const btn = el(
        "button",
        {
          type: "button",
          className: "ed-tab-btn",
          role: "tab",
          "aria-selected": h === this.activeHorizon ? "true" : "false",
          onClick: () => {
            this.activeHorizon = h;
            this._moveHorizonLine();
            this.render();
          },
        },
        `[ ${h}H ]`
      );
      this.horizonBtns[h] = btn;
      this.horizonTrack.appendChild(btn);
    }

    const viewRow = el("div", {
      className: "control-cluster",
      role: "tablist",
      "aria-label": "Analysis View Mode",
    });
    this.tabBtns = {};
    for (const [key, label, italic] of [
      ["forecasts", "FORECASTS", "forecasts"],
      ["tail", "TAIL REGRET", "tail regret"],
      ["ablation", "ABLATION", "ablation"],
    ]) {
      const btn = kineticBtn(label, {
        italicLabel: italic,
        role: "tab",
        ariaSelected: key === this.activeTab,
        onClick: () => {
          this.activeTab = key;
          this.render();
        },
      });
      this.tabBtns[key] = btn;
      viewRow.appendChild(btn);
    }

    const head = el(
      "div",
      { className: "chapter-header" },
      el("div", { className: "chapter-num", textContent: "04" }),
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "MULTI-HORIZON EVALUATION, TAIL REGRET & ABLATION" }),
        el(
          "div",
          { className: "chapter-title-clip" },
          el(
            "h2",
            { className: "chapter-title" },
            "Forecast ",
            el("em", { textContent: "Rigor" }),
            " & Regret"
          )
        ),
        el("p", {
          className: "chapter-desc",
          textContent: "Paired circular block-bootstrap 95% CIs (block=48, B=1000) across Year-2 out-of-sample folds.",
        })
      ),
      el("div", { className: "control-cluster" }, this.horizonTrack, viewRow)
    );

    this.bodyContainer = el("div", { className: "chapter-body-reveal" });
    frame.appendChild(head);
    frame.appendChild(this.bodyContainer);
    this.container.appendChild(frame);

    requestAnimationFrame(() => this._moveHorizonLine({ snap: true }));
    window.addEventListener("resize", () => this._moveHorizonLine({ snap: true }));
  }

  _moveHorizonLine({ snap = false } = {}) {
    for (const [hStr, btn] of Object.entries(this.horizonBtns)) {
      const isActive = Number(hStr) === this.activeHorizon;
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
      btn.classList.toggle("is-active", isActive);
    }
    const target = this.horizonBtns[this.activeHorizon];
    const shouldAnimate = syncSvgUnderlineRect(
      this.horizonTrack,
      this.horizonBgSvg,
      this.horizonRect,
      target,
      this.lineX,
      this.lineW,
      { snap }
    );
    if (!shouldAnimate || prefersReducedMotion()) {
      return;
    }
    if (!this.lineRaf) {
      this.lineLast = performance.now();
      const tick = (now) => {
        const dt = (now - this.lineLast) / 1000;
        this.lineLast = now;
        const a = this.lineX.step(dt);
        const b = this.lineW.step(dt);
        this.horizonRect.setAttribute("x", this.lineX.value.toFixed(2));
        this.horizonRect.setAttribute("width", Math.max(8, this.lineW.value).toFixed(2));
        if (a || b) {
          this.lineRaf = requestAnimationFrame(tick);
        } else {
          this.lineRaf = 0;
        }
      };
      this.lineRaf = requestAnimationFrame(tick);
    }
  }

  render() {
    this._clearAnims();
    for (const [k, btn] of Object.entries(this.tabBtns)) {
      const isActive = k === this.activeTab;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-selected", isActive ? "true" : "false");
    }
    clearNode(this.bodyContainer);

    if (this.activeTab === "forecasts") {
      this._renderForecastView();
    } else if (this.activeTab === "tail") {
      this._renderTailRiskView();
    } else {
      this._renderAblationView();
    }
  }

  _renderForecastView() {
    const hKey = `${this.activeHorizon}h`;
    const allSeries = this.artifacts.forecasts.series[hKey] || [];
    const points = allSeries.filter((pt) => pt.fold === this.activeSeason);
    const overall = this.artifacts.metrics.overall[hKey];
    const seasonal = this.artifacts.metrics.seasonal[this.activeSeason][hKey];
    const sig = this.artifacts.metrics.paired_significance[hKey];

    const summaryStrip = el(
      "div",
      { className: "metric-row-grid" },
      this._metricCell(
        `${this.activeSeason.replace("_", " ").toUpperCase()} LGBM MAE (${hKey.toUpperCase()})`,
        `${seasonal.lgbm.mae.value.toFixed(2)}`,
        `95% CI [${seasonal.lgbm.mae.ci_low.toFixed(2)}, ${seasonal.lgbm.mae.ci_high.toFixed(2)}] gCO2/kWh`
      ),
      this._metricCell(
        `POOLED YEAR-2 MAE (${hKey.toUpperCase()})`,
        `${overall.lgbm.mae.value.toFixed(2)}`,
        `vs Persistence ${overall.persistence.mae.value.toFixed(2)} (${sig.persistence.significant_improvement ? "sig. better" : "parity"})`
      ),
      this._metricCell(
        `POOLED RMSE / SMAPE (${hKey.toUpperCase()})`,
        `${overall.lgbm.rmse.value.toFixed(2)}`,
        `sMAPE ${overall.lgbm.smape.value.toFixed(2)}% (n=${overall.lgbm.n})`
      ),
      this._metricCell(
        `EXOGENOUS ESO REF (${hKey.toUpperCase()})`,
        `${overall.official_forecast_ref.mae.value.toFixed(2)}`,
        "External weather benchmark (excluded from inputs)"
      )
    );

    const body = el("div", { className: "col-full" });
    const esoBtn = kineticBtn("EXOGENOUS ESO REF", {
      italicLabel: "eso ref",
      active: this.showOfficialRef,
      ariaPressed: this.showOfficialRef,
      onClick: () => {
        this.showOfficialRef = !this.showOfficialRef;
        this.render();
      },
    });
    const perBtn = kineticBtn("PERSISTENCE", {
      italicLabel: "persistence",
      active: this.showPersistence,
      ariaPressed: this.showPersistence,
      onClick: () => {
        this.showPersistence = !this.showPersistence;
        this.render();
      },
    });
    const toggleBar = el("div", { className: "control-cluster" }, esoBtn, perBtn);

    const svgStage = el("div", { className: "svg-stage" });
    const svg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: `0 0 ${SVG_W} ${SVG_H}`,
      role: "img",
      "aria-label": `Multi-horizon forecast curve for ${this.activeSeason} at ${hKey}`,
    });

    const plotW = SVG_W - PAD.left - PAD.right;
    const plotH = SVG_H - PAD.top - PAD.bottom;
    const plotBottom = SVG_H - PAD.bottom;

    let yMax = 200;
    for (const pt of points) {
      yMax = Math.max(yMax, pt.actual, pt.band_high, pt.lgbm);
    }
    yMax = Math.ceil((yMax + 20) / 50) * 50;

    const xAt = (i) => PAD.left + (i / Math.max(1, points.length - 1)) * plotW;
    const yAt = (v) => PAD.top + plotH * (1 - Math.max(0, Math.min(1, v / yMax)));

    for (let g = 0; g <= 4; g += 1) {
      const v = Math.round((yMax / 4) * g);
      const y = yAt(v);
      svg.appendChild(
        svgEl("line", {
          x1: PAD.left,
          x2: SVG_W - PAD.right,
          y1: y,
          y2: y,
          stroke: "var(--rule-subtle)",
          "stroke-dasharray": "2 4",
        })
      );
      svg.appendChild(
        svgEl("text", {
          x: PAD.left - 8,
          y: y + 4,
          fill: "var(--ink-muted)",
          "font-size": "10.5",
          "text-anchor": "end",
          "font-family": "monospace",
          textContent: String(v),
        })
      );
    }

    const upperPts = points.map((pt, i) => [xAt(i), yAt(pt.band_high)]);
    const lowerPts = points.map((pt, i) => [xAt(i), yAt(pt.band_low)]);
    svg.appendChild(
      svgEl("path", {
        d: buildBandSvgPath(upperPts, lowerPts),
        fill: "var(--accent-ink)",
        "fill-opacity": "0.11",
      })
    );

    if (this.showPersistence) {
      const perPts = points.map((pt, i) => [xAt(i), yAt(pt.persistence)]);
      svg.appendChild(
        svgEl("path", {
          d: buildLinearSvgPath(perPts),
          fill: "none",
          stroke: "var(--alert-ink)",
          "stroke-width": "1.4",
          "stroke-dasharray": "4 3",
        })
      );
    }

    if (this.showOfficialRef) {
      const offPts = points
        .map((pt, i) => (pt.official_forecast_ref === null ? null : [xAt(i), yAt(pt.official_forecast_ref)]))
        .filter((p) => p !== null);
      if (offPts.length > 1) {
        svg.appendChild(
          svgEl("path", {
            d: buildLinearSvgPath(offPts),
            fill: "none",
            stroke: "var(--ink-muted)",
            "stroke-width": "1.4",
            "stroke-dasharray": "2 3",
          })
        );
      }
    }

    const actualPts = points.map((pt, i) => [xAt(i), yAt(pt.actual)]);
    const lgbmPts = points.map((pt, i) => [xAt(i), yAt(pt.lgbm)]);
    svg.appendChild(
      svgEl("path", {
        d: buildSmoothSvgPath(actualPts),
        fill: "none",
        stroke: "var(--ink-secondary)",
        "stroke-width": "2",
      })
    );
    const lgbmPath = svgEl("path", {
      d: buildSmoothSvgPath(lgbmPts),
      fill: "none",
      stroke: "var(--accent-ink)",
      "stroke-width": "2.4",
    });
    svg.appendChild(lgbmPath);

    for (let i = 0; i < points.length; i += 48) {
      svg.appendChild(
        svgEl("text", {
          x: xAt(i),
          y: SVG_H - 9,
          fill: "var(--ink-muted)",
          "font-size": "10.5",
          "text-anchor": "middle",
          "font-family": "monospace",
          textContent: points[i].ts.slice(5, 10),
        })
      );
    }

    const hoverLine = svgEl("line", {
      stroke: "var(--ink-primary)",
      "stroke-width": "1",
      "stroke-dasharray": "2 3",
      visibility: "hidden",
    });
    const hoverDot = svgEl("circle", {
      r: "4",
      fill: "var(--accent-ink)",
      stroke: "var(--bg-ground)",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    svg.appendChild(hoverLine);
    svg.appendChild(hoverDot);

    const hoverCallout = createEdgeSafeCallout(svg, { width: 256, height: 40 });

    svg.addEventListener("pointermove", (ev) => {
      if (!points.length) {
        return;
      }
      const rect = svg.getBoundingClientRect();
      const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * SVG_W;
      const ratio = Math.max(0, Math.min(1, (svgX - PAD.left) / plotW));
      const idx = Math.round(ratio * (points.length - 1));
      const pt = points[idx];
      const targetX = xAt(idx);
      const targetY = yAt(pt.lgbm);

      hoverCallout.primaryText.textContent = formatUtcDateTime(pt.ts);
      hoverCallout.secondaryText.textContent = `ACT ${pt.actual.toFixed(0)} · LGBM ${pt.lgbm.toFixed(0)} [${pt.band_low.toFixed(0)}–${pt.band_high.toFixed(0)}]`;

      this.crosshair.moveTo(targetX, targetY, (sx, sy) => {
        hoverLine.setAttribute("x1", sx.toFixed(1));
        hoverLine.setAttribute("x2", sx.toFixed(1));
        hoverLine.setAttribute("y1", String(PAD.top));
        hoverLine.setAttribute("y2", String(plotBottom));
        hoverLine.setAttribute("visibility", "visible");

        hoverDot.setAttribute("cx", sx.toFixed(1));
        hoverDot.setAttribute("cy", sy.toFixed(1));
        hoverDot.setAttribute("visibility", "visible");

        positionEdgeSafeCallout(hoverCallout, sx, sy, {
          minX: PAD.left + 4,
          maxX: SVG_W - PAD.right - 4,
          minY: PAD.top,
          maxY: plotBottom - 4,
        });
      });
    });

    svg.addEventListener("pointerleave", () => {
      this.crosshair.hide(() => {
        hoverLine.setAttribute("visibility", "hidden");
        hoverDot.setAttribute("visibility", "hidden");
        hoverCallout.group.setAttribute("visibility", "hidden");
      });
    });

    svgStage.appendChild(svg);
    this._animateStrokeDraw(lgbmPath, 1400);

    body.appendChild(toggleBar);
    body.appendChild(svgStage);
    body.appendChild(
      el(
        "div",
        { className: "legend-strip" },
        el("span", { className: "legend-key" }, el("span", { className: "key-line" }), "Ground Truth Actual"),
        el("span", { className: "legend-key" }, el("span", { className: "key-line is-accent" }), `LightGBM (${hKey}) + Val P10–P90 Band`),
        el("span", { className: "legend-key" }, el("span", { className: "key-line is-alert" }), "Persistence Baseline")
      )
    );

    this.bodyContainer.appendChild(summaryStrip);
    this.bodyContainer.appendChild(body);
  }

  _renderTailRiskView() {
    const corr = this.artifacts.simulation.regret_correlation.d2h_s12h;
    const slack24 = this.artifacts.simulation.overall_grid.d2h_s24h.policies;

    // 1-sentence editorial takeaway banner anchored strictly to verified numbers
    const takeaway = el(
      "div",
      { className: "regret-takeaway-bar" },
      el("span", { className: "telemetry-label", textContent: "WHY FORECAST ACCURACY PROTECTS TAIL RISK" }),
      el("p", {
        className: "muted-copy",
        textContent: `Because window-level forecast error correlates with bad slot choices (Spearman ρ = ${corr.spearman_vs_immediate_regret.toFixed(3)}, n = ${corr.n_jobs.toLocaleString("en-US")}), LightGBM's sharper 1h–12h predictions slash 24h-slack P95 regret from ${slack24.baseline_forecast.p95_regret_gco2_kwh.value.toFixed(1)} to ${slack24.lightgbm_forecast.p95_regret_gco2_kwh.value.toFixed(1)} gCO2/kWh.`,
      })
    );
    this.bodyContainer.appendChild(takeaway);

    const grid = el("div", { className: "split-50-50" });

    // Left: Slack vs P95 Tail Regret (Spring-Animated Bars)
    const leftCol = el("div", { className: "col-pad" });
    leftCol.appendChild(el("div", { className: "micro-label", textContent: "P95 TAIL REGRET VS IMMEDIATE (DURATION = 2H)" }));

    const barSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: "0 0 460 250",
      role: "img",
      "aria-label": "LightGBM vs Baseline P95 regret across slack windows",
    });

    const slacks = this.artifacts.simulation.slack_hours;
    slacks.forEach((sH, idx) => {
      const cfg = this.artifacts.simulation.overall_grid[`d2h_s${sH}h`].policies;
      const lgbmP95 = cfg.lightgbm_forecast.p95_regret_gco2_kwh.value;
      const baseP95 = cfg.baseline_forecast.p95_regret_gco2_kwh.value;
      const worsePct = cfg.lightgbm_forecast.pct_jobs_worse_than_immediate.value;
      const rowY = 22 + idx * 56;
      const maxBarW = 310;

      barSvg.appendChild(
        svgEl("text", {
          x: "4",
          y: String(rowY),
          fill: "var(--ink-primary)",
          "font-size": "11",
          "font-family": "monospace",
          textContent: `SLACK ${sH}H (${worsePct.toFixed(1)}% WORSE)`,
        })
      );
      barSvg.appendChild(
        svgEl("text", {
          x: "454",
          y: String(rowY),
          fill: "var(--accent-ink)",
          "font-size": "10.5",
          "font-family": "monospace",
          "text-anchor": "end",
          textContent: `LGBM ${lgbmP95.toFixed(1)} vs BASE ${baseP95.toFixed(1)}`,
        })
      );
      barSvg.appendChild(svgEl("rect", { x: "4", y: String(rowY + 8), width: String(maxBarW), height: "6", fill: "var(--rule-subtle)" }));
      const lgRect = svgEl("rect", { x: "4", y: String(rowY + 8), width: "0", height: "6", fill: "var(--accent-ink)" });
      barSvg.appendChild(lgRect);
      this._animateRectWidth(lgRect, (lgbmP95 / 65) * maxBarW, idx * 55);

      barSvg.appendChild(svgEl("rect", { x: "4", y: String(rowY + 18), width: String(maxBarW), height: "6", fill: "var(--rule-subtle)" }));
      const bsRect = svgEl("rect", { x: "4", y: String(rowY + 18), width: "0", height: "6", fill: "var(--alert-ink)" });
      barSvg.appendChild(bsRect);
      this._animateRectWidth(bsRect, (baseP95 / 65) * maxBarW, idx * 55 + 30);
    });

    leftCol.appendChild(el("div", { className: "svg-stage" }, barSvg));
    leftCol.appendChild(
      el("div", {
        className: "muted-copy",
        textContent: "Upper bar = LightGBM (gCO2/kWh 95th-percentile worst excess over Immediate); lower bar = 24h Seasonal Naive Baseline.",
      })
    );

    // Right: Forecast Error -> Tail Regret Deep-Dive (Deciles Step-Curve OR Flagship Scatter Cloud)
    const rightCol = el("div", { className: "col-pad-right" });
    const modeRow = el(
      "div",
      { className: "control-cluster", role: "tablist", "aria-label": "Error vs Regret Deep-Dive View" },
      kineticBtn("ERROR DECILE STEP-CURVE", {
        italicLabel: "decile step-curve",
        active: this.regretMode === "deciles",
        role: "tab",
        ariaSelected: this.regretMode === "deciles",
        onClick: () => {
          this.regretMode = "deciles";
          this.render();
        },
      }),
      kineticBtn("FLAGSHIP SCATTER CLOUD", {
        italicLabel: "240 test samples",
        active: this.regretMode === "scatter",
        role: "tab",
        ariaSelected: this.regretMode === "scatter",
        onClick: () => {
          this.regretMode = "scatter";
          this.render();
        },
      })
    );
    rightCol.appendChild(modeRow);

    if (this.regretMode === "deciles") {
      this._renderDecileStepView(rightCol, corr);
    } else {
      this._renderScatterCloudView(rightCol, corr);
    }

    grid.appendChild(leftCol);
    grid.appendChild(rightCol);
    this.bodyContainer.appendChild(grid);
  }

  _renderDecileStepView(col, corr) {
    const deciles = corr.decile_bins || [];
    col.appendChild(
      el("div", {
        className: "micro-label",
        textContent: `ERROR DECILES D1–D10 (PEARSON r = ${corr.pearson_vs_immediate_regret.toFixed(3)} · SPEARMAN ρ = ${corr.spearman_vs_immediate_regret.toFixed(3)})`,
      })
    );

    const decSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: "0 0 460 245",
      role: "img",
      "aria-label": "Forecast MAE deciles vs P95 and mean scheduling regret",
    });

    const maxP95 = Math.max(...deciles.map((d) => d.p95_regret_vs_immediate), 20);
    const bw = 32;
    const gap = 8;
    const leftPad = 38;
    const bottomY = 208;
    const topPad = 24;
    const chartH = bottomY - topPad;

    const meanPts = [];
    for (let i = 0; i < deciles.length; i += 1) {
      const d = deciles[i];
      const barH = (d.p95_regret_vs_immediate / maxP95) * chartH;
      const x = leftPad + i * (bw + gap);
      const yTop = bottomY - barH;
      const barRect = svgEl("rect", {
        x: x.toFixed(1),
        y: String(bottomY),
        width: String(bw),
        height: "0",
        fill: "var(--accent-ink)",
        "fill-opacity": (0.28 + (i / Math.max(1, deciles.length - 1)) * 0.6).toFixed(2),
      });
      decSvg.appendChild(barRect);
      this._animateBarHeight(barRect, bottomY, barH, i * 32);

      meanPts.push([x + bw / 2, bottomY - (d.mean_regret_vs_immediate / maxP95) * chartH]);

      decSvg.appendChild(
        svgEl("text", {
          x: (x + bw / 2).toFixed(1),
          y: String(bottomY + 15),
          fill: "var(--ink-muted)",
          "font-size": "9.5",
          "font-family": "monospace",
          "text-anchor": "middle",
          textContent: `D${d.bin_index}`,
        })
      );
      decSvg.appendChild(
        svgEl("text", {
          x: (x + bw / 2).toFixed(1),
          y: Math.max(14, yTop - 5).toFixed(1),
          fill: "var(--ink-primary)",
          "font-size": "9",
          "font-family": "monospace",
          "text-anchor": "middle",
          textContent: d.p95_regret_vs_immediate.toFixed(0),
        })
      );
    }

    // Mean regret step-line overlay
    if (meanPts.length > 1) {
      const meanLine = svgEl("path", {
        d: buildLinearSvgPath(meanPts),
        fill: "none",
        stroke: "var(--ink-primary)",
        "stroke-width": "1.8",
      });
      decSvg.appendChild(meanLine);
      this._animateStrokeDraw(meanLine, 600);
    }

    const hoverLine = svgEl("line", {
      stroke: "var(--ink-primary)",
      "stroke-width": "1",
      "stroke-dasharray": "2 3",
      visibility: "hidden",
    });
    decSvg.appendChild(hoverLine);
    const callout = createEdgeSafeCallout(decSvg, { width: 224, height: 40 });

    decSvg.addEventListener("pointermove", (ev) => {
      if (!deciles.length) {
        return;
      }
      const rect = decSvg.getBoundingClientRect();
      const sxRaw = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 460;
      const idx = Math.max(
        0,
        Math.min(deciles.length - 1, Math.round((sxRaw - leftPad - bw / 2) / (bw + gap)))
      );
      const d = deciles[idx];
      const cx = leftPad + idx * (bw + gap) + bw / 2;
      const cy = bottomY - (d.p95_regret_vs_immediate / maxP95) * chartH;

      callout.primaryText.textContent = `D${d.bin_index} MAE ${d.mae_min.toFixed(1)}–${d.mae_max.toFixed(1)} g`;
      callout.secondaryText.textContent = `P95 ${d.p95_regret_vs_immediate.toFixed(1)} · ${d.pct_worse_than_immediate.toFixed(1)}% worse`;

      this.crosshair.moveTo(cx, cy, (hx, hy) => {
        hoverLine.setAttribute("x1", hx.toFixed(1));
        hoverLine.setAttribute("x2", hx.toFixed(1));
        hoverLine.setAttribute("y1", String(topPad));
        hoverLine.setAttribute("y2", String(bottomY));
        hoverLine.setAttribute("visibility", "visible");
        positionEdgeSafeCallout(callout, hx, hy, {
          minX: 8,
          maxX: 452,
          minY: 8,
          maxY: bottomY - 4,
        });
      });
    });

    decSvg.addEventListener("pointerleave", () => {
      this.crosshair.hide(() => {
        hoverLine.setAttribute("visibility", "hidden");
        callout.group.setAttribute("visibility", "hidden");
      });
    });

    col.appendChild(el("div", { className: "svg-stage" }, decSvg));
    col.appendChild(
      el("div", {
        className: "muted-copy",
        textContent: `Flagship 2h/12h config: bars = P95 regret per forecast-error decile; line = mean regret (n=${corr.n_jobs.toLocaleString("en-US")}).`,
      })
    );
  }

  _renderScatterCloudView(col, corr) {
    const samples = corr.scatter_sample || [];
    const metricToggle = el(
      "div",
      { className: "control-cluster" },
      kineticBtn("VS IMMEDIATE REGRET", {
        italicLabel: "excess co2",
        active: this.scatterMetric === "regret_vs_immediate",
        ariaPressed: this.scatterMetric === "regret_vs_immediate",
        onClick: () => {
          this.scatterMetric = "regret_vs_immediate";
          this.render();
        },
      }),
      kineticBtn("VS ORACLE GAP", {
        italicLabel: "oracle gap",
        active: this.scatterMetric === "regret_vs_oracle",
        ariaPressed: this.scatterMetric === "regret_vs_oracle",
        onClick: () => {
          this.scatterMetric = "regret_vs_oracle";
          this.render();
        },
      })
    );
    col.appendChild(metricToggle);

    const scSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: "0 0 460 225",
      role: "img",
      "aria-label": "Scatter cloud of forecast MAE vs scheduling regret across 240 Year-2 jobs",
    });

    const pLeft = 42;
    const pRight = 14;
    const pTop = 18;
    const pBottom = 194;
    const pw = 460 - pLeft - pRight;
    const ph = pBottom - pTop;

    const maxMae = Math.max(...samples.map((s) => s.forecast_mae), 40);
    const maxReg = Math.max(...samples.map((s) => s[this.scatterMetric] || 0), 20);
    const xPos = (mae) => pLeft + (mae / maxMae) * pw;
    const yPos = (reg) => pBottom - (reg / maxReg) * ph;

    for (let g = 0; g <= 3; g += 1) {
      const val = Math.round((maxReg / 3) * g);
      const y = yPos(val);
      scSvg.appendChild(
        svgEl("line", {
          x1: pLeft,
          x2: 460 - pRight,
          y1: y.toFixed(1),
          y2: y.toFixed(1),
          stroke: "var(--rule-subtle)",
          "stroke-dasharray": "2 4",
        })
      );
      scSvg.appendChild(
        svgEl("text", {
          x: String(pLeft - 6),
          y: (y + 3).toFixed(1),
          fill: "var(--ink-muted)",
          "font-size": "9",
          "font-family": "monospace",
          "text-anchor": "end",
          textContent: String(val),
        })
      );
    }

    scSvg.appendChild(
      svgEl("text", {
        x: String(pLeft + pw / 2),
        y: "216",
        fill: "var(--ink-muted)",
        "font-size": "9.5",
        "font-family": "monospace",
        "text-anchor": "middle",
        textContent: `WINDOW FORECAST MAE (0 → ${maxMae.toFixed(0)} gCO2/kWh) · ACTIVE SEASON HIGHLIGHTED`,
      })
    );

    const coords = [];
    samples.forEach((pt, idx) => {
      const x = xPos(pt.forecast_mae);
      const y = yPos(pt[this.scatterMetric] || 0);
      const isSeason = pt.fold === this.activeSeason;
      const dot = svgEl("circle", {
        class: "scatter-point",
        cx: x.toFixed(1),
        cy: y.toFixed(1),
        r: "0",
        fill: isSeason ? "var(--accent-ink)" : "var(--ink-muted)",
        "fill-opacity": isSeason ? "0.9" : "0.42",
      });
      scSvg.appendChild(dot);
      this._animateCircleRadius(dot, isSeason ? 3.8 : 2.5, (idx % 24) * 14);
      coords.push({ x, y, pt });
    });

    const hoverDot = svgEl("circle", {
      r: "6",
      fill: "none",
      stroke: "var(--ink-primary)",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    scSvg.appendChild(hoverDot);
    const callout = createEdgeSafeCallout(scSvg, { width: 226, height: 40 });

    scSvg.addEventListener("pointermove", (ev) => {
      if (!coords.length) {
        return;
      }
      const rect = scSvg.getBoundingClientRect();
      const px = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 460;
      const py = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * 225;

      let best = coords[0];
      let bestDist = Infinity;
      for (const c of coords) {
        const d2 = (c.x - px) ** 2 + (c.y - py) ** 2;
        if (d2 < bestDist) {
          bestDist = d2;
          best = c;
        }
      }

      callout.primaryText.textContent = `${best.pt.fold.replace("_", " ")} · MAE ${best.pt.forecast_mae.toFixed(1)} g`;
      callout.secondaryText.textContent = `IMM REGRET ${best.pt.regret_vs_immediate.toFixed(1)} · ORC ${best.pt.regret_vs_oracle.toFixed(1)}`;

      this.crosshair.moveTo(best.x, best.y, (hx, hy) => {
        hoverDot.setAttribute("cx", hx.toFixed(1));
        hoverDot.setAttribute("cy", hy.toFixed(1));
        hoverDot.setAttribute("visibility", "visible");
        positionEdgeSafeCallout(callout, hx, hy, {
          minX: pLeft + 4,
          maxX: 460 - pRight - 4,
          minY: pTop,
          maxY: pBottom - 4,
        });
      });
    });

    scSvg.addEventListener("pointerleave", () => {
      this.crosshair.hide(() => {
        hoverDot.setAttribute("visibility", "hidden");
        callout.group.setAttribute("visibility", "hidden");
      });
    });

    col.appendChild(el("div", { className: "svg-stage" }, scSvg));
  }

  _renderAblationView() {
    const hKey = `${this.activeHorizon}h`;
    const ablation = this.artifacts.metrics.ablation;
    const grid = el("div", { className: "split-50-50" });

    const leftCol = el("div", { className: "col-pad" });
    leftCol.appendChild(
      el("div", {
        className: "micro-label",
        textContent: `FEATURE-GROUP ABLATION AT ${hKey.toUpperCase()} (Δ MAE VS FULL MODEL)`,
      })
    );

    const ablSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: "0 0 460 250",
      role: "img",
      "aria-label": "Feature group ablation MAE delta chart",
    });

    ablation.forEach((row, idx) => {
      const hStats = row.horizons[hKey];
      const delta = hStats.delta_mae_vs_full;
      const y = 26 + idx * 44;
      const maxBar = 280;
      const ratio = row.variant === "Full" ? 1 : Math.min(1, Math.abs(delta.value) / 3.8);

      ablSvg.appendChild(
        svgEl("text", {
          x: "4",
          y: String(y),
          fill: "var(--ink-primary)",
          "font-size": "11",
          "font-family": "monospace",
          textContent: `${row.variant.toUpperCase()} (${row.feature_count}F)`,
        })
      );
      ablSvg.appendChild(
        svgEl("text", {
          x: "454",
          y: String(y),
          fill: delta.value > 0.05 ? "var(--alert-ink)" : "var(--accent-ink)",
          "font-size": "10.5",
          "font-family": "monospace",
          "text-anchor": "end",
          textContent: `MAE ${hStats.mae.value.toFixed(2)} | Δ ${delta.value >= 0 ? "+" : ""}${delta.value.toFixed(2)} [${delta.ci_low.toFixed(2)}, ${delta.ci_high.toFixed(2)}]`,
        })
      );
      ablSvg.appendChild(svgEl("rect", { x: "4", y: String(y + 8), width: String(maxBar), height: "6", fill: "var(--rule-subtle)" }));
      const barRect = svgEl("rect", {
        x: "4",
        y: String(y + 8),
        width: "0",
        height: "6",
        fill: row.variant === "Full" ? "var(--accent-ink)" : delta.value > 0.05 ? "var(--alert-ink)" : "var(--ink-secondary)",
      });
      ablSvg.appendChild(barRect);
      this._animateRectWidth(barRect, Math.max(4, ratio * maxBar), idx * 60);
    });

    leftCol.appendChild(el("div", { className: "svg-stage" }, ablSvg));

    const rightCol = el("div", { className: "col-pad-right" });
    rightCol.appendChild(el("div", { className: "micro-label", textContent: "TOP CAUSAL FEATURES (MEAN SPLIT GAIN)" }));
    const topFeats = (this.artifacts.metrics.feature_importance || []).slice(0, 8);
    const maxGain = topFeats.length ? topFeats[0].mean_gain : 1;
    const table = el("div", { className: "spec-table" });
    for (const item of topFeats) {
      table.appendChild(
        el(
          "div",
          { className: "spec-row" },
          el("span", { className: "spec-key mono", textContent: item.feature }),
          el("span", { className: "spec-val", textContent: `${((item.mean_gain / maxGain) * 100).toFixed(0)}% REL. GAIN` })
        )
      );
    }
    rightCol.appendChild(table);

    grid.appendChild(leftCol);
    grid.appendChild(rightCol);
    this.bodyContainer.appendChild(grid);
  }

  _metricCell(label, value, sub) {
    return el(
      "div",
      { className: "metric-row-cell" },
      el("div", { className: "telemetry-label", textContent: label }),
      el("div", { className: "metric-val", textContent: value }),
      el("div", { className: "muted-copy", textContent: sub })
    );
  }
}
