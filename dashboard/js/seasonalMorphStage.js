/**
 * Chapter 01 — Morphing Season-vs-Season Editorial Telemetry Stage.
 * Pure SVG geometry, damped harmonic springs, and SpringCrosshair tracking.
 */

import {
  clearNode,
  createEdgeSafeCallout,
  el,
  formatUtcDateTime,
  kineticBtn,
  positionEdgeSafeCallout,
  svgEl,
} from "./dom.js";
import {
  SpringCrosshair,
  SpringValue,
  SpringVector,
  buildAreaSvgPath,
  buildSmoothSvgPath,
  prefersReducedMotion,
} from "./spring.js";

export const SEASON_META = {
  Q1_Winter: {
    indexLabel: "01 / 04",
    shortCode: "Q1 WINTER",
    short: "01 WINTER",
    serifPrefix: "Glacial ",
    serifItalic: "Winter",
    kicker: "01 / 04 · Q1 WINTER · JAN–MAR 2025",
    months: "JAN–MAR 2025",
    color: "#88caf8",
    compassAngle: 0,
    note: "Atlantic wind gusts drive fast-moving low-carbon troughs across winter evenings.",
  },
  Q2_Spring: {
    indexLabel: "02 / 04",
    shortCode: "Q2 SPRING",
    short: "02 SPRING",
    serifPrefix: "Botanical ",
    serifItalic: "Spring",
    kicker: "02 / 04 · Q2 SPRING · APR–JUN 2025",
    months: "APR–JUN 2025",
    color: "#7be0ad",
    compassAngle: 90,
    note: "Wind + emerging solar generation yield deep, predictable diurnal clean valleys.",
  },
  Q3_Summer: {
    indexLabel: "03 / 04",
    shortCode: "Q3 SUMMER",
    short: "03 SUMMER",
    serifPrefix: "Burnished ",
    serifItalic: "Summer",
    kicker: "03 / 04 · Q3 SUMMER · JUL–SEP 2025",
    months: "JUL–SEP 2025",
    color: "#f4be77",
    compassAngle: 180,
    note: "Midday solar PV surplus opens wide clean-energy troughs between 11:00–15:30 UTC.",
  },
  Q4_Autumn: {
    indexLabel: "04 / 04",
    shortCode: "Q4 AUTUMN",
    short: "04 AUTUMN",
    serifPrefix: "Highland ",
    serifItalic: "Autumn",
    kicker: "04 / 04 · Q4 AUTUMN · OCT–DEC 2025",
    months: "OCT–DEC 2025",
    color: "#f39877",
    compassAngle: 270,
    note: "Evening demand ramps & wind lulls produce highest volatility and tail regret.",
  },
};

const SAMPLE_POINTS = 56;
const SVG_W = 760;
const SVG_H = 260;
const PAD = { top: 24, right: 20, bottom: 28, left: 46 };
const METER_W = 320;

export class SeasonalMorphStage {
  constructor(container, artifacts, onSelectSeason) {
    this.container = container;
    this.artifacts = artifacts;
    this.onSelectSeason = onSelectSeason;
    this.activeSeason = "Q2_Spring";
    this.compareAll = false;

    this.profiles = this._buildSeasonProfiles();
    this.yMax = this._computeGlobalYMax();
    this.springCoords = new SpringVector(
      this._toSvgYArray(this.profiles[this.activeSeason].curve),
      { stiffness: 170, damping: 22, mass: 1 }
    );
    this.meterSprings = {
      red: new SpringValue(0, { stiffness: 190, damping: 22 }),
      cap: new SpringValue(0, { stiffness: 190, damping: 22 }),
      reg: new SpringValue(0, { stiffness: 190, damping: 22 }),
    };
    this.crosshair = new SpringCrosshair({ stiffness: 320, damping: 28 });

    this.rafId = 0;
    this.lastTime = 0;
    this.overlayRafs = [];

    this._renderShell();
    this.update(this.activeSeason, { snap: true });
  }

  _buildSeasonProfiles() {
    const scenarios = this.artifacts.simulation.playground_scenarios || [];
    const profiles = {};
    for (const foldName of Object.keys(SEASON_META)) {
      const typical =
        scenarios.find((s) => s.fold === foldName && s.id.includes("typical")) ||
        scenarios.find((s) => s.fold === foldName);
      const curve = typical
        ? typical.actual_curve.slice(0, SAMPLE_POINTS)
        : new Array(SAMPLE_POINTS).fill(120);
      const simCfg = this.artifacts.simulation.seasonal_grid[foldName].d2h_s12h.policies;
      const lgbmMetrics1h = this.artifacts.metrics.seasonal[foldName]["1h"].lgbm;

      profiles[foldName] = {
        fold: foldName,
        curve,
        arrivalUtc: typical ? typical.arrival_utc : "",
        co2RedPct: simCfg.lightgbm_forecast.co2_reduction_pct.value,
        co2RedCi: simCfg.lightgbm_forecast.co2_reduction_pct,
        capturePct: simCfg.lightgbm_forecast.capture_ratio_pct.value,
        p95Regret: simCfg.lightgbm_forecast.p95_regret_gco2_kwh.value,
        mae1h: lgbmMetrics1h.mae.value,
      };
    }
    return profiles;
  }

  _computeGlobalYMax() {
    let maxVal = 200;
    for (const prof of Object.values(this.profiles)) {
      for (const v of prof.curve) {
        if (v > maxVal) {
          maxVal = v;
        }
      }
    }
    return Math.ceil((maxVal + 20) / 50) * 50;
  }

  _xForIdx(idx) {
    const plotW = SVG_W - PAD.left - PAD.right;
    return PAD.left + (idx / Math.max(1, SAMPLE_POINTS - 1)) * plotW;
  }

  _yForVal(val) {
    const plotH = SVG_H - PAD.top - PAD.bottom;
    const ratio = Math.max(0, Math.min(1, val / this.yMax));
    return PAD.top + plotH * (1 - ratio);
  }

  _toSvgYArray(values) {
    return values.map((v) => this._yForVal(v));
  }

  _createSvgMeterRow(label) {
    const valNode = el("span", { className: "hw-slider-val" });
    const meterSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: `0 0 ${METER_W} 8`,
      preserveAspectRatio: "none",
      "aria-hidden": "true",
    });
    meterSvg.appendChild(
      svgEl("rect", { x: "0", y: "2", width: String(METER_W), height: "3", fill: "var(--rule-subtle)" })
    );
    const fillRect = svgEl("rect", { x: "0", y: "2", width: "0", height: "3", fill: "var(--accent-ink)" });
    meterSvg.appendChild(fillRect);

    const row = el(
      "div",
      { className: "hw-slider-block" },
      el("div", { className: "hw-slider-head" }, el("span", { className: "telemetry-label", textContent: label }), valNode),
      meterSvg
    );
    return { row, valNode, fillRect };
  }

  _renderShell() {
    clearNode(this.container);
    const frame = el("div", { className: "chapter-frame" });
    frame.appendChild(el("div", { className: "chapter-rule-draw", "aria-hidden": "true" }));

    const compareBtn = kineticBtn("4-SEASON OVERLAY", {
      italicLabel: "compare all",
      showArrow: true,
      ariaPressed: this.compareAll,
      onClick: () => {
        this.compareAll = !this.compareAll;
        compareBtn.classList.toggle("is-active", this.compareAll);
        compareBtn.setAttribute("aria-pressed", this.compareAll ? "true" : "false");
        this._renderOverlayCurves();
      },
    });

    const head = el(
      "div",
      { className: "chapter-header" },
      el("div", { className: "chapter-num", textContent: "01" }),
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "SEASON-VS-SEASON MORPHING TELEMETRY" }),
        el(
          "div",
          { className: "chapter-title-clip" },
          el(
            "h2",
            { className: "chapter-title" },
            "Seasonal ",
            el("em", { textContent: "Dynamics" })
          )
        ),
        el("p", {
          className: "chapter-desc",
          textContent: "Switching quarters morphs the 28h carbon trajectory point-by-point via damped harmonic springs.",
        })
      ),
      compareBtn
    );

    const split = el("div", { className: "split-65-35 chapter-body-reveal" });

    // Left 65%: Morphing SVG Stage with SpringCrosshair callout
    const leftCol = el("div", { className: "col-pad" });
    const svgStage = el("div", { className: "svg-stage" });
    const svg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: `0 0 ${SVG_W} ${SVG_H}`,
      role: "img",
      "aria-label": "Seasonal carbon intensity morphing curve",
    });

    const defs = svgEl("defs");
    const grad = svgEl("linearGradient", { id: "morphAreaGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    grad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "var(--accent-ink)", "stop-opacity": "0.2" }));
    grad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "var(--accent-ink)", "stop-opacity": "0.01" }));
    defs.appendChild(grad);
    svg.appendChild(defs);

    this.plotBottom = SVG_H - PAD.bottom;
    for (let g = 0; g <= 4; g += 1) {
      const val = Math.round((this.yMax / 4) * g);
      const y = this._yForVal(val);
      svg.appendChild(
        svgEl("line", {
          x1: PAD.left,
          y1: y,
          x2: SVG_W - PAD.right,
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
          textContent: String(val),
        })
      );
    }

    for (const hMark of [0, 6, 12, 18, 24]) {
      const idx = Math.min(SAMPLE_POINTS - 1, hMark * 2);
      svg.appendChild(
        svgEl("text", {
          x: this._xForIdx(idx),
          y: SVG_H - 8,
          fill: "var(--ink-muted)",
          "font-size": "10.5",
          "text-anchor": "middle",
          "font-family": "monospace",
          textContent: `+${hMark}h`,
        })
      );
    }

    this.overlayGroup = svgEl("g");
    this.morphAreaPath = svgEl("path", { fill: "url(#morphAreaGrad)" });
    this.morphLinePath = svgEl("path", {
      fill: "none",
      stroke: "var(--accent-ink)",
      "stroke-width": "2.4",
      "stroke-linecap": "round",
      "stroke-linejoin": "round",
    });

    svg.appendChild(this.overlayGroup);
    svg.appendChild(this.morphAreaPath);
    svg.appendChild(this.morphLinePath);

    this.hoverLine = svgEl("line", {
      stroke: "var(--ink-primary)",
      "stroke-width": "1",
      "stroke-dasharray": "2 3",
      visibility: "hidden",
    });
    this.hoverDot = svgEl("circle", {
      r: "4",
      fill: "var(--accent-ink)",
      stroke: "var(--bg-ground)",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    svg.appendChild(this.hoverLine);
    svg.appendChild(this.hoverDot);
    this.hoverCallout = createEdgeSafeCallout(svg, { width: 214, height: 38 });

    svg.addEventListener("pointermove", (ev) => this._handleHover(ev, svg));
    svg.addEventListener("pointerleave", () => {
      this.crosshair.hide(() => {
        this.hoverLine.setAttribute("visibility", "hidden");
        this.hoverDot.setAttribute("visibility", "hidden");
        this.hoverCallout.group.setAttribute("visibility", "hidden");
      });
    });

    svgStage.appendChild(svg);
    this.windowBadge = el("div", { className: "muted-copy mono" });
    leftCol.appendChild(svgStage);
    leftCol.appendChild(this.windowBadge);

    // Right 35%: Editorial Seasonal Meters & Selector
    const rightCol = el("div", { className: "col-pad-right" });
    this.seasonTitle = el("div", { className: "micro-label" });
    this.seasonNote = el("p", { className: "muted-copy" });

    const redM = this._createSvgMeterRow("LIGHTGBM CO2 REDUCTION (2H / 12H)");
    const capM = this._createSvgMeterRow("ORACLE CAPTURE RATIO (2H / 12H)");
    const regM = this._createSvgMeterRow("P95 TAIL REGRET (GCO2/KWH)");
    this.barRedVal = redM.valNode;
    this.barRedFill = redM.fillRect;
    this.barCapVal = capM.valNode;
    this.barCapFill = capM.fillRect;
    this.barRegVal = regM.valNode;
    this.barRegFill = regM.fillRect;
    this.barRegFill.setAttribute("fill", "var(--alert-ink)");

    const seasonList = el("div", { className: "control-cluster" });
    this.seasonRows = {};
    for (const [key, meta] of Object.entries(SEASON_META)) {
      const prof = this.profiles[key];
      const btn = kineticBtn(`${meta.short} · -${prof.co2RedPct.toFixed(1)}%`, {
        italicLabel: `${meta.serifItalic} · ${prof.capturePct.toFixed(0)}% cap`,
        ariaPressed: key === this.activeSeason,
        onClick: () => this.onSelectSeason(key),
      });
      this.seasonRows[key] = btn;
      seasonList.appendChild(btn);
    }

    rightCol.appendChild(this.seasonTitle);
    rightCol.appendChild(this.seasonNote);
    rightCol.appendChild(redM.row);
    rightCol.appendChild(capM.row);
    rightCol.appendChild(regM.row);
    rightCol.appendChild(el("div", { className: "telemetry-label", textContent: "SEASONAL BENCHMARKS" }));
    rightCol.appendChild(seasonList);

    split.appendChild(leftCol);
    split.appendChild(rightCol);
    frame.appendChild(head);
    frame.appendChild(split);
    this.container.appendChild(frame);
  }

  _handleHover(ev, svg) {
    const prof = this.profiles[this.activeSeason];
    if (!prof || !prof.curve.length) {
      return;
    }
    const rect = svg.getBoundingClientRect();
    const plotW = SVG_W - PAD.left - PAD.right;
    const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * SVG_W;
    const ratio = Math.max(0, Math.min(1, (svgX - PAD.left) / plotW));
    const idx = Math.round(ratio * (prof.curve.length - 1));
    const val = prof.curve[idx];
    const baseVal = prof.curve[0];
    const delta = val - baseVal;

    const targetX = this._xForIdx(idx);
    const targetY = this._yForVal(val);

    this.hoverCallout.primaryText.textContent = `+${(idx * 0.5).toFixed(1)}h · ${val.toFixed(1)} gCO2/kWh`;
    this.hoverCallout.secondaryText.textContent = `VS ARRIVAL: ${delta >= 0 ? "+" : ""}${delta.toFixed(1)} gCO2/kWh`;

    this.crosshair.moveTo(targetX, targetY, (sx, sy) => {
      this.hoverLine.setAttribute("x1", sx.toFixed(1));
      this.hoverLine.setAttribute("x2", sx.toFixed(1));
      this.hoverLine.setAttribute("y1", String(PAD.top));
      this.hoverLine.setAttribute("y2", String(this.plotBottom));
      this.hoverLine.setAttribute("visibility", "visible");

      this.hoverDot.setAttribute("cx", sx.toFixed(1));
      this.hoverDot.setAttribute("cy", sy.toFixed(1));
      this.hoverDot.setAttribute("visibility", "visible");

      positionEdgeSafeCallout(this.hoverCallout, sx, sy, {
        minX: PAD.left + 4,
        maxX: SVG_W - PAD.right - 4,
        minY: PAD.top,
        maxY: this.plotBottom - 4,
      });
    });
  }

  _renderOverlayCurves() {
    for (const id of this.overlayRafs) {
      cancelAnimationFrame(id);
    }
    this.overlayRafs = [];
    clearNode(this.overlayGroup);
    if (!this.compareAll) {
      return;
    }

    let order = 0;
    for (const [key, meta] of Object.entries(SEASON_META)) {
      if (key === this.activeSeason) {
        continue;
      }
      const pts = this.profiles[key].curve.map((v, i) => [this._xForIdx(i), this._yForVal(v)]);
      const pathNode = svgEl("path", {
        d: buildSmoothSvgPath(pts),
        fill: "none",
        stroke: meta.color,
        "stroke-width": "1.5",
        "stroke-opacity": "0.52",
        "stroke-dasharray": "920",
        "stroke-dashoffset": prefersReducedMotion() ? "0" : "920",
      });
      this.overlayGroup.appendChild(pathNode);

      if (!prefersReducedMotion()) {
        const delayMs = order * 90;
        const startT = performance.now() + delayMs;
        const durationMs = 680;
        const animateStroke = (now) => {
          const elapsed = now - startT;
          if (elapsed < 0) {
            this.overlayRafs.push(requestAnimationFrame(animateStroke));
            return;
          }
          const t = Math.min(1, elapsed / durationMs);
          const eased = 1 - Math.pow(1 - t, 3);
          pathNode.setAttribute("stroke-dashoffset", (920 * (1 - eased)).toFixed(1));
          if (t < 1) {
            this.overlayRafs.push(requestAnimationFrame(animateStroke));
          }
        };
        this.overlayRafs.push(requestAnimationFrame(animateStroke));
      }
      order += 1;
    }
  }

  _paintMorphFrame() {
    const pts = this.springCoords.values().map((y, idx) => [this._xForIdx(idx), y]);
    this.morphLinePath.setAttribute("d", buildSmoothSvgPath(pts));
    this.morphAreaPath.setAttribute("d", buildAreaSvgPath(pts, this.plotBottom));
    this.barRedFill.setAttribute("width", Math.max(0, this.meterSprings.red.value).toFixed(1));
    this.barCapFill.setAttribute("width", Math.max(0, this.meterSprings.cap.value).toFixed(1));
    this.barRegFill.setAttribute("width", Math.max(0, this.meterSprings.reg.value).toFixed(1));
  }

  update(seasonKey, { snap = false } = {}) {
    this.activeSeason = seasonKey;
    const meta = SEASON_META[seasonKey];
    const prof = this.profiles[seasonKey];

    this.seasonTitle.textContent = meta.kicker;
    this.seasonNote.textContent = meta.note;
    this.windowBadge.textContent = `REPRESENTATIVE ARRIVAL: ${formatUtcDateTime(prof.arrivalUtc)} · TEST 1H MAE ${prof.mae1h.toFixed(2)} GCO2/KWH`;

    this.barRedVal.textContent = `${prof.co2RedPct.toFixed(2)}% [${prof.co2RedCi.ci_low.toFixed(2)}, ${prof.co2RedCi.ci_high.toFixed(2)}]`;
    this.barCapVal.textContent = `${prof.capturePct.toFixed(2)}%`;
    this.barRegVal.textContent = `${prof.p95Regret.toFixed(2)} gCO2/kWh`;

    for (const [k, btn] of Object.entries(this.seasonRows)) {
      const isActive = k === seasonKey;
      btn.classList.toggle("is-active", isActive);
      btn.setAttribute("aria-pressed", isActive ? "true" : "false");
    }

    this._renderOverlayCurves();

    const targetY = this._toSvgYArray(prof.curve);
    const targetRedW = Math.min(METER_W, (prof.co2RedPct / 25) * METER_W);
    const targetCapW = Math.min(METER_W, Math.max(0, (prof.capturePct / 100) * METER_W));
    const targetRegW = Math.min(METER_W, (prof.p95Regret / 40) * METER_W);

    if (snap || prefersReducedMotion()) {
      this.springCoords = new SpringVector(targetY, { stiffness: 170, damping: 22, mass: 1 });
      this.meterSprings.red.snap(targetRedW);
      this.meterSprings.cap.snap(targetCapW);
      this.meterSprings.reg.snap(targetRegW);
      this._paintMorphFrame();
      return;
    }

    this.springCoords.setTargets(targetY);
    this.meterSprings.red.setTarget(targetRedW);
    this.meterSprings.cap.setTarget(targetCapW);
    this.meterSprings.reg.setTarget(targetRegW);

    if (!this.rafId) {
      this.lastTime = performance.now();
      const tick = (now) => {
        const dt = (now - this.lastTime) / 1000;
        this.lastTime = now;
        const m1 = this.springCoords.step(dt);
        const m2 = this.meterSprings.red.step(dt);
        const m3 = this.meterSprings.cap.step(dt);
        const m4 = this.meterSprings.reg.step(dt);
        this._paintMorphFrame();
        if (m1 || m2 || m3 || m4) {
          this.rafId = requestAnimationFrame(tick);
        } else {
          this.rafId = 0;
        }
      };
      this.rafId = requestAnimationFrame(tick);
    }
  }
}
