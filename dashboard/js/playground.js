/**
 * Chapter 02 — Editorial Batch Scheduling Instrument, Live 24h Playback & Scale ROI Calculator.
 * Pure SVG geometry, hardware fader rulers, SpringCrosshair callouts, and safe tokenized code blocks.
 */

import { evaluatePlaygroundScenario } from "./clientScheduler.js";
import {
  clearNode,
  copyTextSafe,
  createEdgeSafeCallout,
  el,
  formatUtcDateTime,
  kineticBtn,
  parseUtcHour,
  positionEdgeSafeCallout,
  renderTokenizedCode,
  svgEl,
} from "./dom.js";
import {
  OdometerDisplay,
  SpringCrosshair,
  SpringValue,
  buildAreaSvgPath,
  buildLinearSvgPath,
  buildSmoothSvgPath,
  prefersReducedMotion,
} from "./spring.js";

const SVG_W = 820;
const SVG_H = 304;
const PAD = { top: 38, right: 20, bottom: 34, left: 48 };

const SCALE_PROFILES = [
  { key: "workstation", label: "1 WORKSTATION", italic: "single machine", mult: 1 },
  { key: "ai-lab", label: "50-GPU AI LAB", italic: "50-node lab", mult: 50 },
  { key: "cluster", label: "1,000-NODE CLUSTER", italic: "fleet scale", mult: 1000 },
];

export class SchedulingPlayground {
  constructor(container, artifacts, onScrubTelemetry) {
    this.container = container;
    this.artifacts = artifacts;
    this.onScrubTelemetry = onScrubTelemetry;

    this.presets = artifacts.simulation.workload_presets;
    this.scenarios = artifacts.simulation.playground_scenarios;
    this.mlAnnualGrams = artifacts.metrics.carbon_roi.total_annual_ml_co2_grams_upper_bound;

    this.activePreset = "etl-batch";
    const initPreset = this.presets[this.activePreset];
    this.durationHours = initPreset ? initPreset.duration_hours : 2;
    this.slackHours = initPreset ? initPreset.slack_hours : 12;
    this.powerWatts = initPreset ? initPreset.power_watts : 250;
    this.activeScenario =
      this.scenarios.find((s) => s.fold === "Q2_Spring" && s.id.includes("high_swing")) ||
      this.scenarios[0];

    this.showBaseline = true;
    this.showOracle = true;
    this.activeSnippetTab = "cron";
    this.currentSnippetRaw = "";
    this.activeScaleKey = "workstation";
    this.isPointerScrubbing = false;

    // 24h Day-Cycle Playback state
    this.isPlaying = false;
    this.playHour = 0;
    this.playRaf = 0;
    this.playLast = 0;

    this.caliperX = new SpringValue(PAD.left, { stiffness: 260, damping: 20, mass: 1 });
    this.caliperW = new SpringValue(64, { stiffness: 260, damping: 20, mass: 1 });
    this.caliperY = new SpringValue(120, { stiffness: 260, damping: 20, mass: 1 });
    this.rafId = 0;
    this.lastTime = 0;

    this.crosshair = new SpringCrosshair({ stiffness: 320, damping: 28 });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden && this.isPlaying) {
        this._stopPlayback();
      }
    });

    this._renderShell();
    this.recompute({ snap: true });
  }

  setSeasonFilter(foldName) {
    const match =
      this.scenarios.find((s) => s.fold === foldName && s.id.includes("high_swing")) ||
      this.scenarios.find((s) => s.fold === foldName);
    if (match) {
      this.activeScenario = match;
      this.recompute();
    }
  }

  loadConfig(durationHours, slackHours) {
    this.activePreset = "custom";
    this.durationHours = durationHours;
    this.slackHours = slackHours;
    this.durationSlider.value = String(durationHours);
    this.slackSlider.value = String(slackHours);
    this.recompute();
  }

  _xForSlot(slot, totalSlots = 56) {
    const plotW = SVG_W - PAD.left - PAD.right;
    return PAD.left + (slot / Math.max(1, totalSlots - 1)) * plotW;
  }

  _yForVal(val, yMax) {
    const plotH = SVG_H - PAD.top - PAD.bottom;
    const ratio = Math.max(0, Math.min(1, val / yMax));
    return PAD.top + plotH * (1 - ratio);
  }

  _createHardwareRuler(tickLabels) {
    const svg = svgEl("svg", {
      class: "hw-ruler-svg",
      viewBox: "0 0 320 26",
      preserveAspectRatio: "none",
      "aria-hidden": "true",
    });

    svg.appendChild(svgEl("rect", { x: "0", y: "10", width: "320", height: "3", fill: "var(--rule-subtle)" }));
    const activeRect = svgEl("rect", { x: "0", y: "10", width: "160", height: "3", fill: "var(--accent-ink)" });
    svg.appendChild(activeRect);

    const n = tickLabels.length;
    for (let i = 0; i < n; i += 1) {
      const frac = i / Math.max(1, n - 1);
      const x = frac * 314 + 3;
      const major = i === 0 || i === n - 1 || i % 2 === 0;
      svg.appendChild(
        svgEl("line", {
          x1: x.toFixed(1),
          x2: x.toFixed(1),
          y1: major ? "2" : "5",
          y2: "10",
          stroke: major ? "var(--ink-secondary)" : "var(--ink-muted)",
          "stroke-width": major ? "1.2" : "1",
        })
      );
      if (tickLabels[i]) {
        const anchor = i === 0 ? "start" : i === n - 1 ? "end" : "middle";
        svg.appendChild(
          svgEl("text", {
            x: x.toFixed(1),
            y: "24",
            fill: "var(--ink-muted)",
            "font-size": "8.5",
            "font-family": "monospace",
            "text-anchor": anchor,
            textContent: tickLabels[i],
          })
        );
      }
    }

    const thumbGroup = svgEl("g", { transform: "translate(156, 0)" });
    thumbGroup.appendChild(
      svgEl("rect", {
        x: "0",
        y: "4",
        width: "10",
        height: "14",
        fill: "var(--ink-primary)",
        stroke: "var(--bg-ground)",
        "stroke-width": "1",
      })
    );
    thumbGroup.appendChild(
      svgEl("line", {
        x1: "5",
        y1: "7",
        x2: "5",
        y2: "15",
        stroke: "var(--bg-ground)",
        "stroke-width": "1.2",
      })
    );
    svg.appendChild(thumbGroup);

    return { svg, activeRect, thumbGroup };
  }

  _setPlayBtnLabel(playing) {
    const front = this.playBtn.querySelector(".k-front");
    const back = this.playBtn.querySelector(".k-back");
    if (front) {
      front.textContent = playing ? "PAUSE 24H" : "PLAY 24H";
    }
    if (back) {
      back.textContent = playing ? "pause sweep" : "day cycle";
    }
    this.playBtn.classList.toggle("is-active", playing);
    this.playBtn.setAttribute("aria-pressed", playing ? "true" : "false");
  }

  _togglePlayback() {
    if (this.isPlaying) {
      this._stopPlayback();
    } else {
      this._startPlayback();
    }
  }

  _startPlayback() {
    if (!this.lastEval || prefersReducedMotion()) {
      return;
    }
    this.isPlaying = true;
    this._setPlayBtnLabel(true);
    this.playHeadLine.setAttribute("visibility", "visible");
    this.playHeadBadge.setAttribute("visibility", "visible");
    this.playLast = performance.now();

    const stepLoop = (now) => {
      if (!this.isPlaying) {
        this.playRaf = 0;
        return;
      }
      const dt = Math.min((now - this.playLast) / 1000, 0.05);
      this.playLast = now;
      this.playHour = (this.playHour + dt * 2.4) % 24;
      this._paintPlaybackAtOffset(this.playHour);
      this.playRaf = requestAnimationFrame(stepLoop);
    };
    this.playRaf = requestAnimationFrame(stepLoop);
  }

  _stopPlayback() {
    this.isPlaying = false;
    if (this.playRaf) {
      cancelAnimationFrame(this.playRaf);
      this.playRaf = 0;
    }
    this._setPlayBtnLabel(false);
    this.playHeadLine.setAttribute("visibility", "hidden");
    this.playHeadBadge.setAttribute("visibility", "hidden");
    this.caliperFill.setAttribute("fill-opacity", "0.14");

    if (this.lastEval && !this.isPointerScrubbing && typeof this.onScrubTelemetry === "function") {
      const baseHour = parseUtcHour(this.activeScenario.arrival_utc);
      const recHour = (baseHour + this.lastEval.delaysHours.lightgbm) % 24;
      this.onScrubTelemetry({
        utcHour: recHour,
        intensityGco2: this.lastEval.realizedIntensity.lightgbm,
        label: `LGBM +${this.lastEval.delaysHours.lightgbm.toFixed(1)}h`,
      });
    }
  }

  _paintPlaybackAtOffset(offsetH) {
    if (!this.lastEval) {
      return;
    }
    const curve = this.lastEval.actualCurve;
    const nPts = curve.length;
    const slotFloat = Math.max(0, Math.min(nPts - 1, offsetH * 2));
    const i0 = Math.floor(slotFloat);
    const i1 = Math.min(nPts - 1, i0 + 1);
    const frac = slotFloat - i0;
    const intensity = curve[i0] + (curve[i1] - curve[i0]) * frac;

    const x = this._xForSlot(slotFloat, nPts);
    const plotBottom = SVG_H - PAD.bottom;

    this.playHeadLine.setAttribute("x1", x.toFixed(1));
    this.playHeadLine.setAttribute("x2", x.toFixed(1));
    this.playHeadLine.setAttribute("y1", String(PAD.top));
    this.playHeadLine.setAttribute("y2", String(plotBottom));

    const bx = Math.max(PAD.left, Math.min(SVG_W - PAD.right - 72, x - 36));
    this.playHeadBadge.setAttribute("transform", `translate(${bx.toFixed(1)}, ${PAD.top - 18})`);

    const baseHour = parseUtcHour(this.activeScenario.arrival_utc);
    const utcHour = (baseHour + offsetH) % 24;
    const hh = Math.floor(utcHour) % 24;
    const mm = Math.round((utcHour - Math.floor(utcHour)) * 60) % 60;
    this.playHeadText.textContent = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")} UTC`;

    // Pulse LightGBM Caliper gently when sweep passes inside the recommended window
    const lgStart = this.lastEval.delaysHours.lightgbm;
    const lgEnd = lgStart + this.durationHours;
    const inSlot = offsetH >= lgStart && offsetH <= lgEnd;
    if (inSlot) {
      const pulse = 0.22 + 0.08 * Math.sin(performance.now() * 0.015);
      this.caliperFill.setAttribute("fill-opacity", pulse.toFixed(2));
    } else {
      this.caliperFill.setAttribute("fill-opacity", "0.14");
    }

    if (typeof this.onScrubTelemetry === "function") {
      this.onScrubTelemetry({
        utcHour,
        intensityGco2: intensity,
        label: inSlot ? `IN WINDOW +${offsetH.toFixed(1)}h` : `PLAY +${offsetH.toFixed(1)}h`,
      });
    }
  }

  _renderShell() {
    clearNode(this.container);
    const frame = el("div", { className: "chapter-frame" });
    frame.appendChild(el("div", { className: "chapter-rule-draw", "aria-hidden": "true" }));

    this.playBtn = kineticBtn("PLAY 24H", {
      italicLabel: "day cycle",
      ariaPressed: false,
      onClick: () => this._togglePlayback(),
    });

    this.baseToggleBtn = kineticBtn("24H NAIVE", {
      italicLabel: "24h naive",
      active: true,
      ariaPressed: true,
      onClick: () => {
        this.showBaseline = !this.showBaseline;
        this.baseToggleBtn.classList.toggle("is-active", this.showBaseline);
        this.baseToggleBtn.setAttribute("aria-pressed", this.showBaseline ? "true" : "false");
        this.recompute();
      },
    });

    this.orcToggleBtn = kineticBtn("ORACLE", {
      italicLabel: "oracle",
      active: true,
      ariaPressed: true,
      onClick: () => {
        this.showOracle = !this.showOracle;
        this.orcToggleBtn.classList.toggle("is-active", this.showOracle);
        this.orcToggleBtn.setAttribute("aria-pressed", this.showOracle ? "true" : "false");
        this.recompute();
      },
    });

    const head = el(
      "div",
      { className: "chapter-header" },
      el("div", { className: "chapter-num", textContent: "02" }),
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "CLIENT-SIDE SLA SCHEDULER" }),
        el(
          "div",
          { className: "chapter-title-clip" },
          el(
            "h2",
            { className: "chapter-title" },
            "Batch ",
            el("em", { textContent: "Scheduling" }),
            " Instrument"
          )
        ),
        el("p", {
          className: "chapter-desc",
          textContent:
            "Play the 24h cycle, scrub the timeline, or tune Duration & SLA Slack to glide the Magnetic Caliper and couple daylight exposure to the Hero arch.",
        })
      ),
      el("div", { className: "control-cluster" }, this.playBtn, this.baseToggleBtn, this.orcToggleBtn)
    );

    const split = el("div", { className: "split-35-65 chapter-body-reveal" });

    // Left 35% Hardware Instrument Panel
    const leftCol = el("div", { className: "col-pad" });

    const presetRow = el("div", { className: "control-cluster" });
    this.presetBtns = {};
    for (const [key, cfg] of Object.entries(this.presets)) {
      const btn = kineticBtn(cfg.label.toUpperCase(), {
        italicLabel: cfg.label,
        ariaPressed: key === this.activePreset,
        onClick: () => {
          this.activePreset = key;
          this.durationHours = cfg.duration_hours;
          this.slackHours = cfg.slack_hours;
          this.powerWatts = cfg.power_watts;
          this.durationSlider.value = String(this.durationHours);
          this.slackSlider.value = String(this.slackHours);
          this.wattsInput.value = String(this.powerWatts);
          this.recompute();
        },
      });
      this.presetBtns[key] = btn;
      presetRow.appendChild(btn);
    }

    const scenarioRow = el("div", { className: "control-cluster" });
    this.scenarioBtns = {};
    for (const sc of this.scenarios) {
      const shortTag = `${sc.fold.split("_")[0]} ${sc.id.includes("high_swing") ? "PEAK" : "TYP"}`;
      const btn = kineticBtn(shortTag, {
        italicLabel: shortTag.toLowerCase(),
        title: `${sc.label} (${sc.arrival_utc})`,
        ariaPressed: sc.id === this.activeScenario.id,
        onClick: () => {
          this.activeScenario = sc;
          this.recompute();
        },
      });
      this.scenarioBtns[sc.id] = btn;
      scenarioRow.appendChild(btn);
    }

    this.durationValLabel = el("span", { className: "hw-slider-val" });
    const durRuler = this._createHardwareRuler(["1h", "2h", "3h", "4h"]);
    this.durationFillRect = durRuler.activeRect;
    this.durationThumbGroup = durRuler.thumbGroup;
    this.durationSlider = el("input", {
      type: "range",
      className: "hw-range",
      min: "1",
      max: "4",
      step: "1",
      value: String(this.durationHours),
      "aria-label": "Job Duration in hours",
      onInput: (ev) => {
        this.activePreset = "custom";
        this.durationHours = Number(ev.target.value);
        this.recompute();
      },
    });

    this.slackValLabel = el("span", { className: "hw-slider-val" });
    const slackRuler = this._createHardwareRuler(["2h", "", "6h", "", "12h", "", "18h", "", "24h"]);
    this.slackFillRect = slackRuler.activeRect;
    this.slackThumbGroup = slackRuler.thumbGroup;
    this.slackSlider = el("input", {
      type: "range",
      className: "hw-range",
      min: "2",
      max: "24",
      step: "1",
      value: String(this.slackHours),
      "aria-label": "SLA Slack window in hours",
      onInput: (ev) => {
        this.activePreset = "custom";
        this.slackHours = Number(ev.target.value);
        this.recompute();
      },
    });

    this.wattsInput = el("input", {
      type: "number",
      className: "hw-number-input",
      min: "10",
      max: "10000",
      step: "10",
      value: String(this.powerWatts),
      "aria-label": "Workload Power Draw in Watts",
      onInput: (ev) => {
        const parsed = Number(ev.target.value);
        if (Number.isFinite(parsed) && parsed > 0) {
          this.activePreset = "custom";
          this.powerWatts = parsed;
          this.recompute();
        }
      },
    });

    leftCol.appendChild(
      el("div", { className: "hw-slider-block" }, el("span", { className: "telemetry-label", textContent: "WORKLOAD PRESETS" }), presetRow)
    );
    leftCol.appendChild(
      el("div", { className: "hw-slider-block" }, el("span", { className: "telemetry-label", textContent: "YEAR-2 ARRIVAL WINDOWS" }), scenarioRow)
    );
    leftCol.appendChild(
      el(
        "div",
        { className: "hw-slider-block" },
        el("div", { className: "hw-slider-head" }, el("span", { className: "telemetry-label", textContent: "DURATION (D)" }), this.durationValLabel),
        durRuler.svg,
        this.durationSlider
      )
    );
    leftCol.appendChild(
      el(
        "div",
        { className: "hw-slider-block" },
        el("div", { className: "hw-slider-head" }, el("span", { className: "telemetry-label", textContent: "SLA SLACK (S)" }), this.slackValLabel),
        slackRuler.svg,
        this.slackSlider
      )
    );
    leftCol.appendChild(
      el(
        "div",
        { className: "hw-slider-block" },
        el(
          "div",
          { className: "hw-slider-head" },
          el("span", { className: "telemetry-label", textContent: "POWER DRAW (W)" }),
          el("span", { className: "muted-copy", textContent: "Daily run scaling" })
        ),
        this.wattsInput
      )
    );

    // Right 65% Interactive SVG Timeline Stage
    const rightCol = el("div", { className: "col-pad-right" });
    this.scenarioLabelEl = el("div", { className: "micro-label" });

    const svgStage = el("div", { className: "svg-stage" });
    this.svg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: `0 0 ${SVG_W} ${SVG_H}`,
      role: "img",
      "aria-label": "Interactive causal carbon scheduling timeline",
    });

    const defs = svgEl("defs");
    const areaGrad = svgEl("linearGradient", { id: "schedAreaGrad", x1: "0", y1: "0", x2: "0", y2: "1" });
    areaGrad.appendChild(svgEl("stop", { offset: "0%", "stop-color": "var(--accent-ink)", "stop-opacity": "0.18" }));
    areaGrad.appendChild(svgEl("stop", { offset: "100%", "stop-color": "var(--accent-ink)", "stop-opacity": "0.01" }));
    defs.appendChild(areaGrad);
    this.svg.appendChild(defs);

    this.gridLayer = svgEl("g");
    this.curveLayer = svgEl("g");
    this.markerLayer = svgEl("g");
    this.caliperLayer = svgEl("g");
    this.playLayer = svgEl("g");
    this.hoverLayer = svgEl("g");

    this.svg.appendChild(this.gridLayer);
    this.svg.appendChild(this.curveLayer);
    this.svg.appendChild(this.markerLayer);
    this.svg.appendChild(this.caliperLayer);
    this.svg.appendChild(this.playLayer);
    this.svg.appendChild(this.hoverLayer);

    // Live 24h Sweep Playhead
    this.playHeadLine = svgEl("line", {
      class: "playhead-line",
      stroke: "var(--accent-ink)",
      "stroke-width": "1.6",
      visibility: "hidden",
    });
    this.playHeadBadge = svgEl("g", { class: "playhead-badge", visibility: "hidden" });
    this.playHeadBadge.appendChild(
      svgEl("rect", {
        width: "72",
        height: "16",
        rx: "2",
        fill: "var(--accent-ink)",
      })
    );
    this.playHeadText = svgEl("text", {
      x: "36",
      y: "11.5",
      fill: "var(--ink-invert-fg)",
      "font-size": "9",
      "font-weight": "700",
      "font-family": "monospace",
      "text-anchor": "middle",
    });
    this.playHeadBadge.appendChild(this.playHeadText);
    this.playLayer.appendChild(this.playHeadLine);
    this.playLayer.appendChild(this.playHeadBadge);

    // Magnetic Caliper Bracket + Live Scenario Delta Readout Badge
    this.deltaCalloutLine = svgEl("line", {
      stroke: "var(--accent-ink)",
      "stroke-width": "1.6",
      "stroke-dasharray": "4 3",
    });
    this.caliperFill = svgEl("rect", {
      fill: "var(--accent-ink)",
      "fill-opacity": "0.14",
      stroke: "var(--accent-ink)",
      "stroke-width": "1.6",
    });
    this.caliperBracketTop = svgEl("path", {
      fill: "none",
      stroke: "var(--ink-primary)",
      "stroke-width": "2.2",
    });
    this.caliperTag = svgEl("text", {
      fill: "var(--ink-primary)",
      "font-size": "10",
      "font-weight": "700",
      "font-family": "monospace",
      "text-anchor": "middle",
      textContent: "LGBM SLOT",
    });

    this.caliperDeltaGroup = svgEl("g");
    this.caliperDeltaGroup.appendChild(
      svgEl("rect", {
        width: "148",
        height: "20",
        rx: "2",
        fill: "var(--bg-inset)",
        stroke: "var(--accent-ink)",
        "stroke-width": "1",
      })
    );
    this.caliperDeltaText = svgEl("text", {
      x: "74",
      y: "13.5",
      fill: "var(--accent-ink)",
      "font-size": "9.5",
      "font-weight": "700",
      "font-family": "monospace",
      "text-anchor": "middle",
    });
    this.caliperDeltaGroup.appendChild(this.caliperDeltaText);

    this.caliperLayer.appendChild(this.deltaCalloutLine);
    this.caliperLayer.appendChild(this.caliperFill);
    this.caliperLayer.appendChild(this.caliperBracketTop);
    this.caliperLayer.appendChild(this.caliperTag);
    this.caliperLayer.appendChild(this.caliperDeltaGroup);

    // Spring-Tracked Crosshair & Dual-Point Auto-Flipping Callout
    this.hoverLine = svgEl("line", {
      stroke: "var(--ink-primary)",
      "stroke-width": "1",
      "stroke-dasharray": "2 3",
      visibility: "hidden",
    });
    this.hoverDotActual = svgEl("circle", {
      r: "4",
      fill: "var(--ink-primary)",
      stroke: "var(--bg-ground)",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    this.hoverDotLgbm = svgEl("circle", {
      r: "3.5",
      fill: "var(--accent-ink)",
      stroke: "var(--bg-ground)",
      "stroke-width": "1.5",
      visibility: "hidden",
    });
    this.hoverLayer.appendChild(this.hoverLine);
    this.hoverLayer.appendChild(this.hoverDotActual);
    this.hoverLayer.appendChild(this.hoverDotLgbm);
    this.hoverCallout = createEdgeSafeCallout(this.hoverLayer, { width: 244, height: 40 });

    this.svg.addEventListener("pointermove", (ev) => this._handleScrub(ev));
    this.svg.addEventListener("pointerleave", () => this._clearScrub());

    svgStage.appendChild(this.svg);
    this.slotSummaryEl = el("div", { className: "muted-copy mono" });

    const legend = el(
      "div",
      { className: "legend-strip" },
      el("span", { className: "legend-key" }, el("span", { className: "key-line" }), "Actual Ground Truth"),
      el("span", { className: "legend-key" }, el("span", { className: "key-line is-accent" }), "LightGBM Forecast (t_0)"),
      el("span", { className: "legend-key" }, el("span", { className: "key-line is-alert" }), "Immediate Slot"),
      el("span", { className: "legend-key" }, el("span", { className: "key-line is-primary" }), "Magnetic Caliper")
    );

    rightCol.appendChild(this.scenarioLabelEl);
    rightCol.appendChild(svgStage);
    rightCol.appendChild(this.slotSummaryEl);
    rightCol.appendChild(legend);

    split.appendChild(leftCol);
    split.appendChild(rightCol);

    // Bottom Impact & Real-World Scale + Carbon ROI Calculator
    this.metricRedEl = el("div", { className: "impact-num is-accent" });
    this.metricCapEl = el("div", { className: "impact-num" });
    this.metricAnnualEl = el("div", { className: "impact-num is-accent" });
    this.metricAnnualUnitEl = el("div", { className: "muted-copy mono" });
    this.metricRoiEl = el("div", { className: "impact-num" });
    this.metricRoiSubEl = el("div", { className: "muted-copy mono" });

    this.odoAnnual = new OdometerDisplay(this.metricAnnualEl, { decimals: 2, suffix: "" });

    const scaleBtnsCluster = el("div", {
      className: "control-cluster",
      role: "tablist",
      "aria-label": "Deployment Scale Switcher",
    });
    this.scaleBtns = {};
    for (const sc of SCALE_PROFILES) {
      const btn = kineticBtn(sc.label, {
        italicLabel: sc.italic,
        role: "tab",
        ariaSelected: sc.key === this.activeScaleKey,
        onClick: () => {
          this.activeScaleKey = sc.key;
          this._updateScaleCalculator();
        },
      });
      this.scaleBtns[sc.key] = btn;
      scaleBtnsCluster.appendChild(btn);
    }

    this.eqCarKmEl = el("span", { className: "spec-val" });
    this.eqPhonesEl = el("span", { className: "spec-val" });
    this.eqTreesEl = el("span", { className: "spec-val" });

    const eqTable = el(
      "div",
      { className: "spec-table" },
      el("div", { className: "spec-row" }, el("span", { className: "spec-key", textContent: "Petrol-Car Distance Avoided (170 g/km)" }), this.eqCarKmEl),
      el("div", { className: "spec-row" }, el("span", { className: "spec-key", textContent: "Smartphone Charges Avoided (EPA 8.22 g)" }), this.eqPhonesEl),
      el("div", { className: "spec-row" }, el("span", { className: "spec-key", textContent: "Mature Tree Absorption Years (21 kg/yr)" }), this.eqTreesEl)
    );

    const scaleBar = el(
      "div",
      { className: "scale-calc-bar chapter-body-reveal" },
      el(
        "div",
        { className: "scale-calc-head" },
        el("div", { className: "micro-label", textContent: "REAL-WORLD SCALE & CARBON ROI CALCULATOR (VS 0.0266 g ANNUAL ML COST)" }),
        scaleBtnsCluster
      ),
      el(
        "div",
        { className: "scale-roi-grid" },
        el("div", { className: "impact-cell" }, el("span", { className: "telemetry-label", textContent: "ANNUAL CO2 AVOIDED" }), this.metricAnnualEl, this.metricAnnualUnitEl),
        el("div", { className: "impact-cell" }, el("span", { className: "telemetry-label", textContent: "CARBON ROI MULTIPLIER" }), this.metricRoiEl, this.metricRoiSubEl),
        el("div", { className: "impact-cell" }, eqTable)
      )
    );

    const snippetBtnsRow = el("div", {
      className: "control-cluster",
      role: "tablist",
      "aria-label": "Schedule Snippet Format",
    });
    this.snippetTabBtns = {};
    for (const [tabKey, label] of [
      ["cron", "CRON"],
      ["schtasks", "SCHTASKS"],
      ["gha", "GH ACTIONS"],
    ]) {
      const btn = kineticBtn(label, {
        italicLabel: label.toLowerCase(),
        role: "tab",
        ariaSelected: tabKey === this.activeSnippetTab,
        onClick: () => {
          this.activeSnippetTab = tabKey;
          this._updateSnippetView();
        },
      });
      this.snippetTabBtns[tabKey] = btn;
      snippetBtnsRow.appendChild(btn);
    }

    this.copyStatusEl = el("span", { className: "sr-only", "aria-live": "polite" });
    this.copyBtn = kineticBtn("COPY", {
      italicLabel: "copied",
      copiedCheck: true,
      ariaLabel: "Copy scheduling snippet",
      onClick: async () => {
        const text = this.currentSnippetRaw || this.snippetCodeEl.textContent || "";
        const ok = await copyTextSafe(text);
        if (ok) {
          this.copyBtn.dataset.copied = "true";
          this.copyBtn.classList.add("is-active");
          this.copyStatusEl.textContent = `${this.activeSnippetTab} schedule copied to clipboard`;
          setTimeout(() => {
            delete this.copyBtn.dataset.copied;
            this.copyBtn.classList.remove("is-active");
          }, 1450);
        }
      },
    });

    this.snippetCodeEl = el("pre", { className: "code-block" });

    const impactStrip = el(
      "div",
      { className: "impact-strip-compact chapter-body-reveal" },
      el("div", { className: "impact-cell" }, el("span", { className: "telemetry-label", textContent: "SCENARIO REDUCTION" }), this.metricRedEl),
      el("div", { className: "impact-cell" }, el("span", { className: "telemetry-label", textContent: "ORACLE CAPTURE" }), this.metricCapEl),
      el(
        "div",
        { className: "impact-cell" },
        el("div", { className: "snippet-bar" }, snippetBtnsRow, this.copyBtn, this.copyStatusEl),
        this.snippetCodeEl
      )
    );

    frame.appendChild(head);
    frame.appendChild(split);
    frame.appendChild(scaleBar);
    frame.appendChild(impactStrip);
    this.container.appendChild(frame);
  }

  _updateScaleCalculator({ snap = false } = {}) {
    if (!this.lastEval) {
      return;
    }
    const profile = SCALE_PROFILES.find((s) => s.key === this.activeScaleKey) || SCALE_PROFILES[0];
    for (const [k, btn] of Object.entries(this.scaleBtns)) {
      const isSelected = k === profile.key;
      btn.classList.toggle("is-active", isSelected);
      btn.setAttribute("aria-selected", isSelected ? "true" : "false");
    }

    const savedGramsYear = Math.max(0, this.lastEval.dailySavedGrams * 365 * profile.mult);
    const savedKgYear = savedGramsYear / 1000;
    const roiMultiple = savedGramsYear / Math.max(1e-6, this.mlAnnualGrams);

    if (savedKgYear >= 1000) {
      const tonnes = savedKgYear / 1000;
      this.odoAnnual.suffix = " t CO2";
      this.odoAnnual.setValue(tonnes, { snap });
      this.metricAnnualUnitEl.textContent = `${savedKgYear.toFixed(0).replace(/\B(?=(\d{3})+(?!\d))/g, ",")} kg/yr across ${profile.mult.toLocaleString("en-US")} unit(s)`;
    } else {
      this.odoAnnual.suffix = " kg CO2";
      this.odoAnnual.setValue(savedKgYear, { snap });
      this.metricAnnualUnitEl.textContent = `${savedGramsYear.toFixed(0).replace(/\B(?=(\d{3})+(?!\d))/g, ",")} g/yr across ${profile.mult.toLocaleString("en-US")} unit(s)`;
    }

    if (roiMultiple >= 1_000_000) {
      this.metricRoiEl.textContent = `${(roiMultiple / 1_000_000).toFixed(2)}M×`;
    } else if (roiMultiple >= 1_000) {
      this.metricRoiEl.textContent = `${(roiMultiple / 1_000).toFixed(1)}K×`;
    } else {
      this.metricRoiEl.textContent = `${roiMultiple.toFixed(0)}×`;
    }
    this.metricRoiSubEl.textContent = `Saved vs ${this.mlAnnualGrams.toFixed(4)} g annual ML compute`;

    const carKm = savedKgYear / 0.17;
    const phoneCharges = savedGramsYear / 8.22;
    const trees = savedKgYear / 21.0;

    this.eqCarKmEl.textContent = `${carKm >= 100 ? carKm.toFixed(0).replace(/\B(?=(\d{3})+(?!\d))/g, ",") : carKm.toFixed(1)} km`;
    this.eqPhonesEl.textContent = `${phoneCharges.toFixed(0).replace(/\B(?=(\d{3})+(?!\d))/g, ",")} charges`;
    this.eqTreesEl.textContent = `${trees >= 10 ? trees.toFixed(1) : trees.toFixed(2)} trees/yr`;
  }

  _updateSnippetView() {
    if (!this.lastEval) {
      return;
    }
    for (const [k, btn] of Object.entries(this.snippetTabBtns)) {
      const isSelected = k === this.activeSnippetTab;
      btn.classList.toggle("is-active", isSelected);
      btn.setAttribute("aria-selected", isSelected ? "true" : "false");
    }
    const raw = this.lastEval.snippets[this.activeSnippetTab];
    this.currentSnippetRaw = raw;
    renderTokenizedCode(this.snippetCodeEl, this.activeSnippetTab, raw);
  }

  _handleScrub(ev) {
    if (!this.lastEval) {
      return;
    }
    if (this.isPlaying) {
      this._stopPlayback();
    }
    this.isPointerScrubbing = true;
    const rect = this.svg.getBoundingClientRect();
    const svgX = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * SVG_W;
    const plotW = SVG_W - PAD.left - PAD.right;
    const plotBottom = SVG_H - PAD.bottom;
    const ratio = Math.max(0, Math.min(1, (svgX - PAD.left) / plotW));
    const idx = Math.round(ratio * (this.lastEval.actualCurve.length - 1));
    const actualVal = this.lastEval.actualCurve[idx];
    const lgbmVal = idx < this.lastEval.lgbmTraj.length ? this.lastEval.lgbmTraj[idx] : null;
    const targetX = this._xForSlot(idx, this.lastEval.actualCurve.length);
    const targetY = this._yForVal(actualVal, this.currentYMax);

    const offsetH = idx * 0.5;
    const imm = this.lastEval.realizedIntensity.immediate;
    const diff = actualVal - imm;
    const lgbmTxt = lgbmVal !== null ? ` · LGBM ${lgbmVal.toFixed(0)}` : "";
    this.hoverCallout.primaryText.textContent = `+${offsetH.toFixed(1)}h · ACT ${actualVal.toFixed(0)}${lgbmTxt} gCO2`;
    this.hoverCallout.secondaryText.textContent = `VS IMMEDIATE: ${diff >= 0 ? "+" : ""}${diff.toFixed(1)} gCO2/kWh`;

    this.crosshair.moveTo(targetX, targetY, (sx, sy) => {
      this.hoverLine.setAttribute("x1", sx.toFixed(1));
      this.hoverLine.setAttribute("x2", sx.toFixed(1));
      this.hoverLine.setAttribute("y1", String(PAD.top));
      this.hoverLine.setAttribute("y2", String(plotBottom));
      this.hoverLine.setAttribute("visibility", "visible");

      this.hoverDotActual.setAttribute("cx", sx.toFixed(1));
      this.hoverDotActual.setAttribute("cy", sy.toFixed(1));
      this.hoverDotActual.setAttribute("visibility", "visible");

      if (lgbmVal !== null) {
        this.hoverDotLgbm.setAttribute("cx", sx.toFixed(1));
        this.hoverDotLgbm.setAttribute("cy", this._yForVal(lgbmVal, this.currentYMax).toFixed(1));
        this.hoverDotLgbm.setAttribute("visibility", "visible");
      } else {
        this.hoverDotLgbm.setAttribute("visibility", "hidden");
      }

      positionEdgeSafeCallout(this.hoverCallout, sx, sy, {
        minX: PAD.left + 4,
        maxX: SVG_W - PAD.right - 4,
        minY: PAD.top,
        maxY: plotBottom - 4,
      });
    });

    const baseHour = parseUtcHour(this.activeScenario.arrival_utc);
    const scrubbedHour = (baseHour + offsetH) % 24;
    if (typeof this.onScrubTelemetry === "function") {
      this.onScrubTelemetry({
        utcHour: scrubbedHour,
        intensityGco2: actualVal,
        label: `SCRUB +${offsetH.toFixed(1)}h`,
      });
    }
  }

  _clearScrub() {
    this.isPointerScrubbing = false;
    this.crosshair.hide(() => {
      this.hoverLine.setAttribute("visibility", "hidden");
      this.hoverDotActual.setAttribute("visibility", "hidden");
      this.hoverDotLgbm.setAttribute("visibility", "hidden");
      this.hoverCallout.group.setAttribute("visibility", "hidden");
    });

    if (this.lastEval && !this.isPlaying && typeof this.onScrubTelemetry === "function") {
      const baseHour = parseUtcHour(this.activeScenario.arrival_utc);
      const recHour = (baseHour + this.lastEval.delaysHours.lightgbm) % 24;
      this.onScrubTelemetry({
        utcHour: recHour,
        intensityGco2: this.lastEval.realizedIntensity.lightgbm,
        label: `LGBM +${this.lastEval.delaysHours.lightgbm.toFixed(1)}h`,
      });
    }
  }

  _paintCaliper() {
    const cx = this.caliperX.value;
    const cw = this.caliperW.value;
    const cy = this.caliperY.value;
    const plotBottom = SVG_H - PAD.bottom;
    const ch = Math.max(16, plotBottom - cy);

    this.caliperFill.setAttribute("x", cx.toFixed(2));
    this.caliperFill.setAttribute("y", cy.toFixed(2));
    this.caliperFill.setAttribute("width", cw.toFixed(2));
    this.caliperFill.setAttribute("height", ch.toFixed(2));

    const topY = Math.max(PAD.top - 12, cy - 10);
    const d = `M${cx.toFixed(2)},${(topY + 6).toFixed(2)} L${cx.toFixed(2)},${topY.toFixed(2)} L${(cx + cw).toFixed(2)},${topY.toFixed(2)} L${(cx + cw).toFixed(2)},${(topY + 6).toFixed(2)}`;
    this.caliperBracketTop.setAttribute("d", d);

    this.caliperTag.setAttribute("x", (cx + cw / 2).toFixed(2));
    this.caliperTag.setAttribute("y", Math.max(11, topY - 5).toFixed(2));

    const badgeW = 148;
    const badgeH = 20;
    const preferRight = cx + cw + 10 + badgeW <= SVG_W - PAD.right;
    const rawBadgeX = preferRight ? cx + cw + 10 : cx - badgeW - 10;
    const clampedBadgeX = Math.max(PAD.left + 4, Math.min(SVG_W - PAD.right - badgeW, rawBadgeX));
    const clampedBadgeY = Math.max(PAD.top + 2, Math.min(plotBottom - badgeH - 4, topY - 4));
    this.caliperDeltaGroup.setAttribute(
      "transform",
      `translate(${clampedBadgeX.toFixed(1)}, ${clampedBadgeY.toFixed(1)})`
    );

    if (this.immAnchorPoint) {
      this.deltaCalloutLine.setAttribute("x1", this.immAnchorPoint[0].toFixed(2));
      this.deltaCalloutLine.setAttribute("y1", this.immAnchorPoint[1].toFixed(2));
      this.deltaCalloutLine.setAttribute("x2", (cx + cw / 2).toFixed(2));
      this.deltaCalloutLine.setAttribute("y2", cy.toFixed(2));
    }
  }

  recompute({ snap = false } = {}) {
    this.durationValLabel.textContent = `${this.durationHours}h (${this.durationHours * 2} SLOTS)`;
    this.slackValLabel.textContent = `${this.slackHours}h (${this.slackHours * 2} SLOTS)`;

    const durFrac = (this.durationHours - 1) / 3;
    const slackFrac = (this.slackHours - 2) / 22;
    this.durationFillRect.setAttribute("width", (durFrac * 314 + 3).toFixed(1));
    this.durationThumbGroup.setAttribute("transform", `translate(${(durFrac * 308 + 1).toFixed(1)}, 0)`);
    this.slackFillRect.setAttribute("width", (slackFrac * 314 + 3).toFixed(1));
    this.slackThumbGroup.setAttribute("transform", `translate(${(slackFrac * 308 + 1).toFixed(1)}, 0)`);

    for (const [k, btn] of Object.entries(this.presetBtns)) {
      const active = k === this.activePreset;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }
    for (const [k, btn] of Object.entries(this.scenarioBtns)) {
      const active = k === this.activeScenario.id;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-pressed", active ? "true" : "false");
    }

    const ev = evaluatePlaygroundScenario(
      this.activeScenario,
      this.durationHours,
      this.slackHours,
      this.powerWatts,
      this.activePreset
    );
    this.lastEval = ev;

    if (!this.isPointerScrubbing && !this.isPlaying && typeof this.onScrubTelemetry === "function") {
      const baseHour = parseUtcHour(this.activeScenario.arrival_utc);
      const recHour = (baseHour + ev.delaysHours.lightgbm) % 24;
      this.onScrubTelemetry({
        utcHour: recHour,
        intensityGco2: ev.realizedIntensity.lightgbm,
        label: `LGBM +${ev.delaysHours.lightgbm.toFixed(1)}h`,
      });
    }

    const deltaG = ev.realizedIntensity.lightgbm - ev.realizedIntensity.immediate;
    const deltaSign = deltaG <= 0 ? "-" : "+";
    this.caliperDeltaText.textContent = `${deltaSign}${Math.abs(deltaG).toFixed(0)} gCO2 · ${deltaSign}${Math.abs(ev.co2ReductionPct).toFixed(1)}%`;

    this.scenarioLabelEl.textContent = `${this.activeScenario.label.toUpperCase()} · ARRIVAL ${formatUtcDateTime(this.activeScenario.arrival_utc)}`;
    this.metricRedEl.textContent = `${ev.co2ReductionPct >= 0 ? "-" : "+"}${Math.abs(ev.co2ReductionPct).toFixed(2)}%`;
    this.metricCapEl.textContent = `${ev.captureRatioPct.toFixed(1)}%`;
    this.slotSummaryEl.textContent =
      `OPTIMAL START: ${ev.snippets.isoStart} (+${ev.delaysHours.lightgbm.toFixed(1)}h) · ` +
      `LGBM ${ev.realizedIntensity.lightgbm.toFixed(1)} vs IMMEDIATE ${ev.realizedIntensity.immediate.toFixed(1)} gCO2/kWh`;

    this._updateScaleCalculator({ snap });
    this._updateSnippetView();

    const nPts = ev.actualCurve.length;
    const maxVal = Math.max(...ev.actualCurve, ...ev.lgbmTraj, 150);
    const yMax = Math.ceil((maxVal + 25) / 50) * 50;
    this.currentYMax = yMax;
    const plotBottom = SVG_H - PAD.bottom;

    clearNode(this.gridLayer);
    clearNode(this.curveLayer);
    clearNode(this.markerLayer);

    const slaEndX = this._xForSlot(Math.min(nPts - 1, ev.slackSlots + ev.durationSlots - 1), nPts);
    this.gridLayer.appendChild(
      svgEl("rect", {
        x: PAD.left,
        y: PAD.top,
        width: Math.max(0, slaEndX - PAD.left),
        height: plotBottom - PAD.top,
        fill: "var(--bg-elevated)",
        "fill-opacity": "0.55",
      })
    );

    for (let g = 0; g <= 4; g += 1) {
      const val = Math.round((yMax / 4) * g);
      const y = this._yForVal(val, yMax);
      this.gridLayer.appendChild(
        svgEl("line", {
          x1: PAD.left,
          y1: y,
          x2: SVG_W - PAD.right,
          y2: y,
          stroke: "var(--rule-subtle)",
          "stroke-dasharray": "2 4",
        })
      );
      this.gridLayer.appendChild(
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

    for (const hMark of [0, 4, 8, 12, 16, 20, 24, 27]) {
      const idx = Math.min(nPts - 1, hMark * 2);
      this.gridLayer.appendChild(
        svgEl("text", {
          x: this._xForSlot(idx, nPts),
          y: SVG_H - 10,
          fill: "var(--ink-muted)",
          "font-size": "10.5",
          "text-anchor": "middle",
          "font-family": "monospace",
          textContent: `+${hMark}h`,
        })
      );
    }

    const actualPts = ev.actualCurve.map((v, i) => [this._xForSlot(i, nPts), this._yForVal(v, yMax)]);
    const lgbmPts = ev.lgbmTraj.map((v, i) => [this._xForSlot(i, nPts), this._yForVal(v, yMax)]);

    this.curveLayer.appendChild(
      svgEl("path", {
        d: buildAreaSvgPath(actualPts, plotBottom),
        fill: "url(#schedAreaGrad)",
      })
    );
    this.curveLayer.appendChild(
      svgEl("path", {
        d: buildSmoothSvgPath(actualPts),
        fill: "none",
        stroke: "var(--ink-secondary)",
        "stroke-width": "2",
      })
    );
    this.curveLayer.appendChild(
      svgEl("path", {
        d: buildLinearSvgPath(lgbmPts),
        fill: "none",
        stroke: "var(--accent-ink)",
        "stroke-width": "2.2",
        "stroke-dasharray": "5 3",
      })
    );

    const immX0 = this._xForSlot(0, nPts);
    const immX1 = this._xForSlot(Math.min(nPts - 1, ev.durationSlots - 1), nPts);
    const immW = Math.max(14, immX1 - immX0);
    const immY = this._yForVal(ev.realizedIntensity.immediate, yMax);
    this.immAnchorPoint = [immX0 + immW / 2, immY];
    this.markerLayer.appendChild(
      svgEl("rect", {
        x: immX0,
        y: immY,
        width: immW,
        height: Math.max(14, plotBottom - immY),
        fill: "var(--alert-ink)",
        "fill-opacity": "0.14",
        stroke: "var(--alert-ink)",
        "stroke-width": "1.5",
      })
    );
    this.markerLayer.appendChild(
      svgEl("text", {
        x: immX0 + immW / 2,
        y: Math.max(12, immY - 7),
        fill: "var(--alert-ink)",
        "font-size": "10",
        "font-family": "monospace",
        "text-anchor": "middle",
        textContent: "IMM",
      })
    );

    if (this.showBaseline) {
      const bx0 = this._xForSlot(ev.slots.baseline, nPts);
      const bx1 = this._xForSlot(Math.min(nPts - 1, ev.slots.baseline + ev.durationSlots - 1), nPts);
      const by = this._yForVal(ev.realizedIntensity.baseline, yMax);
      this.markerLayer.appendChild(
        svgEl("line", {
          x1: bx0,
          x2: Math.max(bx0 + 10, bx1),
          y1: by,
          y2: by,
          stroke: "var(--ink-secondary)",
          "stroke-width": "2.6",
        })
      );
      this.markerLayer.appendChild(
        svgEl("text", {
          x: (bx0 + Math.max(bx0 + 10, bx1)) / 2,
          y: Math.min(plotBottom - 7, by + 13),
          fill: "var(--ink-secondary)",
          "font-size": "10",
          "font-family": "monospace",
          "text-anchor": "middle",
          textContent: "24H",
        })
      );
    }

    if (this.showOracle) {
      const ox0 = this._xForSlot(ev.slots.oracle, nPts);
      const ox1 = this._xForSlot(Math.min(nPts - 1, ev.slots.oracle + ev.durationSlots - 1), nPts);
      const ow = Math.max(14, ox1 - ox0);
      const oy = this._yForVal(ev.realizedIntensity.oracle, yMax);
      this.markerLayer.appendChild(
        svgEl("rect", {
          x: ox0,
          y: oy,
          width: ow,
          height: Math.max(14, plotBottom - oy),
          fill: "none",
          stroke: "var(--ink-primary)",
          "stroke-width": "1.4",
          "stroke-dasharray": "3 3",
        })
      );
    }

    const lx0 = this._xForSlot(ev.slots.lightgbm, nPts);
    const lx1 = this._xForSlot(Math.min(nPts - 1, ev.slots.lightgbm + ev.durationSlots - 1), nPts);
    const lw = Math.max(18, lx1 - lx0);
    const ly = this._yForVal(ev.realizedIntensity.lightgbm, yMax);

    if (snap || prefersReducedMotion()) {
      this.caliperX.snap(lx0);
      this.caliperW.snap(lw);
      this.caliperY.snap(ly);
      this._paintCaliper();
      return;
    }

    this.caliperX.setTarget(lx0);
    this.caliperW.setTarget(lw);
    this.caliperY.setTarget(ly);
    if (!this.rafId) {
      this.lastTime = performance.now();
      const tick = (now) => {
        const dt = (now - this.lastTime) / 1000;
        this.lastTime = now;
        const a = this.caliperX.step(dt);
        const b = this.caliperW.step(dt);
        const c = this.caliperY.step(dt);
        this._paintCaliper();
        if (a || b || c) {
          this.rafId = requestAnimationFrame(tick);
        } else {
          this.rafId = 0;
        }
      };
      this.rafId = requestAnimationFrame(tick);
    }
  }
}
