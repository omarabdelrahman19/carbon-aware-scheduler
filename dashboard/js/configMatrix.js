/**
 * Chapter 03 — Interactive 12-Configuration Performance Matrix (Duration x Slack).
 * Single-hue SVG heatmap, spring-gliding magnetic corner-bracket reticle,
 * policy breakdown with 95% block-bootstrap CIs, and one-click Playground loader.
 */

import { clearNode, el, kineticBtn, svgEl } from "./dom.js";
import { SpringValue, SpringVector, prefersReducedMotion } from "./spring.js";

const DURATIONS = [1, 2, 4];
const SLACKS = [2, 6, 12, 24];

const METRICS = {
  co2_reduction_pct: {
    label: "CO2 SAVED %",
    italic: "co2 saved",
    formatVal: (v) => `-${v.toFixed(2)}%`,
    getFill: () => "var(--accent-ink)",
  },
  capture_ratio_pct: {
    label: "ORACLE CAPTURE %",
    italic: "oracle capture",
    formatVal: (v) => `${v.toFixed(1)}%`,
    getFill: () => "var(--accent-ink)",
  },
  p95_regret_gco2_kwh: {
    label: "P95 REGRET",
    italic: "p95 regret",
    formatVal: (v) => `${v.toFixed(1)} g`,
    getFill: () => "var(--alert-ink)",
  },
  avg_delay_hours: {
    label: "AVG DELAY",
    italic: "avg delay",
    formatVal: (v) => `${v.toFixed(2)}h`,
    getFill: () => "var(--ink-primary)",
  },
};

const SVG_W = 640;
const SVG_H = 310;
const GRID_LEFT = 86;
const GRID_TOP = 38;
const CELL_W = 128;
const CELL_H = 78;
const CELL_GAP = 8;

const SEASON_LABELS = {
  Q1_Winter: "Q1 WINTER",
  Q2_Spring: "Q2 SPRING",
  Q3_Summer: "Q3 SUMMER",
  Q4_Autumn: "Q4 AUTUMN",
};

export class ConfigPerformanceMatrix {
  constructor(container, artifacts, onLoadInPlayground) {
    this.container = container;
    this.artifacts = artifacts;
    this.onLoadInPlayground = onLoadInPlayground;

    this.activeMetric = "co2_reduction_pct";
    this.activeScope = "overall"; // "overall" | "season"
    this.activeSeason = "Q2_Spring";
    this.selectedKey = "d2h_s12h";
    this.hoveredKey = null;

    this.cellOpacitySprings = new SpringVector(new Array(12).fill(0.2), {
      stiffness: 185,
      damping: 22,
      mass: 1,
    });
    const initPos = this._cellXY(this.selectedKey);
    this.reticleX = new SpringValue(initPos.x, { stiffness: 250, damping: 19, mass: 1 });
    this.reticleY = new SpringValue(initPos.y, { stiffness: 250, damping: 19, mass: 1 });

    this.rafId = 0;
    this.lastTime = 0;

    this._renderShell();
    this.update({ snap: true });
  }

  setSeason(foldName) {
    this.activeSeason = foldName;
    if (this.scopeBtns && this.scopeBtns.season) {
      const code = SEASON_LABELS[foldName] || foldName;
      const front = this.scopeBtns.season.querySelector(".k-front");
      const back = this.scopeBtns.season.querySelector(".k-back");
      if (front) {
        front.textContent = code;
      }
      if (back) {
        back.textContent = code.toLowerCase();
      }
    }
    this.update();
  }

  _gridForScope() {
    if (this.activeScope === "season") {
      return this.artifacts.simulation.seasonal_grid[this.activeSeason] || this.artifacts.simulation.overall_grid;
    }
    return this.artifacts.simulation.overall_grid;
  }

  _cellKey(d, s) {
    return `d${d}h_s${s}h`;
  }

  _cellXY(key) {
    const [, dPart, sPart] = key.match(/^d(\d+)h_s(\d+)h$/) || [];
    const r = Math.max(0, DURATIONS.indexOf(Number(dPart)));
    const c = Math.max(0, SLACKS.indexOf(Number(sPart)));
    return {
      x: GRID_LEFT + c * (CELL_W + CELL_GAP),
      y: GRID_TOP + r * (CELL_H + CELL_GAP),
    };
  }

  _renderShell() {
    clearNode(this.container);
    const frame = el("div", { className: "chapter-frame" });
    frame.appendChild(el("div", { className: "chapter-rule-draw", "aria-hidden": "true" }));

    const metricBar = el("div", {
      className: "control-cluster",
      role: "tablist",
      "aria-label": "Matrix Heatmap Metric Switcher",
    });
    this.metricBtns = {};
    for (const [mKey, mCfg] of Object.entries(METRICS)) {
      const btn = kineticBtn(mCfg.label, {
        italicLabel: mCfg.italic,
        role: "tab",
        ariaSelected: mKey === this.activeMetric,
        onClick: () => {
          this.activeMetric = mKey;
          this.update();
        },
      });
      this.metricBtns[mKey] = btn;
      metricBar.appendChild(btn);
    }

    const scopeBar = el("div", {
      className: "control-cluster",
      role: "tablist",
      "aria-label": "Matrix Evaluation Scope",
    });
    this.scopeBtns = {
      overall: kineticBtn("YEAR-2 POOLED", {
        italicLabel: "all 4 quarters",
        role: "tab",
        ariaSelected: this.activeScope === "overall",
        onClick: () => {
          this.activeScope = "overall";
          this.update();
        },
      }),
      season: kineticBtn(SEASON_LABELS[this.activeSeason] || "ACTIVE SEASON", {
        italicLabel: (SEASON_LABELS[this.activeSeason] || "season").toLowerCase(),
        role: "tab",
        ariaSelected: this.activeScope === "season",
        onClick: () => {
          this.activeScope = "season";
          this.update();
        },
      }),
    };
    scopeBar.appendChild(this.scopeBtns.overall);
    scopeBar.appendChild(this.scopeBtns.season);

    const head = el(
      "div",
      { className: "chapter-header" },
      el("div", { className: "chapter-num", textContent: "03" }),
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "12-CONFIGURATION BENCHMARK MATRIX" }),
        el(
          "div",
          { className: "chapter-title-clip" },
          el(
            "h2",
            { className: "chapter-title" },
            "Workload ",
            el("em", { textContent: "Matrix" })
          )
        ),
        el("p", {
          className: "chapter-desc",
          textContent: "Explore all 12 causal simulation configurations (Duration 1h–4h × Slack 2h–24h) and load any cell straight into Chapter 02.",
        })
      ),
      el("div", { className: "control-cluster" }, scopeBar, metricBar)
    );

    const split = el("div", { className: "split-60-40 chapter-body-reveal" });

    // Left: Monochrome SVG Matrix Heatmap + Magnetic Target Reticle
    const leftCol = el("div", { className: "col-pad" });
    const svgStage = el("div", { className: "svg-stage" });
    const svg = svgEl("svg", {
      className: "instrument-svg matrix-svg",
      viewBox: `0 0 ${SVG_W} ${SVG_H}`,
      role: "img",
      "aria-label": "Interactive 12-configuration carbon scheduling heatmap matrix",
    });

    for (let c = 0; c < SLACKS.length; c += 1) {
      const cx = GRID_LEFT + c * (CELL_W + CELL_GAP) + CELL_W / 2;
      svg.appendChild(
        svgEl("text", {
          x: cx.toFixed(1),
          y: "20",
          fill: "var(--ink-secondary)",
          "font-size": "10",
          "font-weight": "700",
          "font-family": "sans-serif",
          "letter-spacing": "0.14em",
          "text-anchor": "middle",
          textContent: `SLACK ${SLACKS[c]}H`,
        })
      );
    }

    for (let r = 0; r < DURATIONS.length; r += 1) {
      const ry = GRID_TOP + r * (CELL_H + CELL_GAP) + CELL_H / 2 + 4;
      svg.appendChild(
        svgEl("text", {
          x: String(GRID_LEFT - 14),
          y: ry.toFixed(1),
          fill: "var(--ink-secondary)",
          "font-size": "10",
          "font-weight": "700",
          "font-family": "sans-serif",
          "letter-spacing": "0.14em",
          "text-anchor": "end",
          textContent: `${DURATIONS[r]}H JOB`,
        })
      );
    }

    this.cells = [];
    for (let r = 0; r < DURATIONS.length; r += 1) {
      for (let c = 0; c < SLACKS.length; c += 1) {
        const d = DURATIONS[r];
        const s = SLACKS[c];
        const key = this._cellKey(d, s);
        const { x, y } = this._cellXY(key);

        const g = svgEl("g", {
          class: "matrix-cell",
          transform: `translate(${x}, ${y})`,
          role: "button",
          tabindex: "0",
          "aria-label": `${d} hour duration, ${s} hour slack configuration`,
        });

        const fillRect = svgEl("rect", {
          width: String(CELL_W),
          height: String(CELL_H),
          fill: "var(--accent-ink)",
          "fill-opacity": "0.14",
        });
        const borderRect = svgEl("rect", {
          class: "matrix-cell-border",
          width: String(CELL_W),
          height: String(CELL_H),
          fill: "none",
          stroke: "var(--rule-subtle)",
          "stroke-width": "1",
        });
        const primaryTxt = svgEl("text", {
          x: "12",
          y: "35",
          fill: "var(--ink-primary)",
          "font-size": "19",
          "font-weight": "700",
          "font-family": "monospace",
        });
        const subTxt = svgEl("text", {
          x: "12",
          y: "55",
          fill: "var(--ink-secondary)",
          "font-size": "9.5",
          "font-family": "monospace",
        });
        const tagTxt = svgEl("text", {
          x: String(CELL_W - 10),
          y: "18",
          fill: "var(--ink-muted)",
          "font-size": "8.5",
          "font-family": "monospace",
          "text-anchor": "end",
          textContent: `D${d}·S${s}`,
        });

        g.appendChild(fillRect);
        g.appendChild(borderRect);
        g.appendChild(tagTxt);
        g.appendChild(primaryTxt);
        g.appendChild(subTxt);

        const preview = () => {
          this.hoveredKey = key;
          this._moveReticle(key);
          this._renderBreakdown(key);
        };
        const lock = () => {
          this.selectedKey = key;
          this.hoveredKey = null;
          this._moveReticle(key);
          this._renderBreakdown(key);
          this._syncSelectedStates();
        };

        g.addEventListener("pointerenter", preview);
        g.addEventListener("focus", preview);
        g.addEventListener("click", lock);
        g.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter" || ev.key === " ") {
            ev.preventDefault();
            lock();
          }
        });

        svg.appendChild(g);
        this.cells.push({
          key,
          d,
          s,
          index: this.cells.length,
          group: g,
          fillRect,
          borderRect,
          primaryTxt,
          subTxt,
        });
      }
    }

    svg.addEventListener("pointerleave", () => {
      this.hoveredKey = null;
      this._moveReticle(this.selectedKey);
      this._renderBreakdown(this.selectedKey);
    });

    // Spring-gliding Magnetic Target Reticle (4 architectural corner brackets)
    this.reticleGroup = svgEl("g", { class: "matrix-reticle", "pointer-events": "none" });
    const L = 12;
    const reticlePaths = [
      `M 0 ${L} L 0 0 L ${L} 0`,
      `M ${CELL_W - L} 0 L ${CELL_W} 0 L ${CELL_W} ${L}`,
      `M 0 ${CELL_H - L} L 0 ${CELL_H} L ${L} ${CELL_H}`,
      `M ${CELL_W - L} ${CELL_H} L ${CELL_W} ${CELL_H} L ${CELL_W} ${CELL_H - L}`,
    ];
    for (const dStr of reticlePaths) {
      this.reticleGroup.appendChild(
        svgEl("path", {
          d: dStr,
          fill: "none",
          stroke: "var(--ink-primary)",
          "stroke-width": "2.2",
          "stroke-linecap": "square",
        })
      );
    }
    svg.appendChild(this.reticleGroup);

    svgStage.appendChild(svg);
    leftCol.appendChild(svgStage);

    // Right: Live Configuration Breakdown Panel + Load in Playground Trigger
    const rightCol = el("div", { className: "col-pad-right matrix-breakdown-col" });
    this.bdTitle = el("div", { className: "micro-label" });
    this.bdHeadline = el("div", { className: "matrix-breakdown-headline" });
    this.bdBarsSvg = svgEl("svg", {
      class: "instrument-svg",
      viewBox: "0 0 360 112",
      role: "img",
      "aria-label": "LightGBM vs Baseline vs Oracle carbon savings comparison",
    });
    this.bdTable = el("div", { className: "spec-table" });

    this.loadBtn = kineticBtn("LOAD IN PLAYGROUND", {
      italicLabel: "simulate live",
      showArrow: true,
      onClick: () => {
        const activeKey = this.hoveredKey || this.selectedKey;
        const cfg = this._gridForScope()[activeKey];
        if (cfg && typeof this.onLoadInPlayground === "function") {
          this.onLoadInPlayground(cfg.duration_hours, cfg.slack_hours);
        }
      },
    });

    rightCol.appendChild(this.bdTitle);
    rightCol.appendChild(this.bdHeadline);
    rightCol.appendChild(el("div", { className: "svg-stage" }, this.bdBarsSvg));
    rightCol.appendChild(this.bdTable);
    rightCol.appendChild(el("div", { className: "matrix-load-row" }, this.loadBtn));

    split.appendChild(leftCol);
    split.appendChild(rightCol);
    frame.appendChild(head);
    frame.appendChild(split);
    this.container.appendChild(frame);
  }

  _syncSelectedStates() {
    for (const c of this.cells) {
      const isSelected = c.key === this.selectedKey;
      c.borderRect.setAttribute("stroke", isSelected ? "var(--accent-ink)" : "var(--rule-subtle)");
      c.borderRect.setAttribute("stroke-width", isSelected ? "1.4" : "1");
    }
  }

  _moveReticle(key, { snap = false } = {}) {
    const { x, y } = this._cellXY(key);
    if (snap || prefersReducedMotion()) {
      this.reticleX.snap(x);
      this.reticleY.snap(y);
      this.reticleGroup.setAttribute("transform", `translate(${x.toFixed(1)}, ${y.toFixed(1)})`);
      return;
    }
    this.reticleX.setTarget(x);
    this.reticleY.setTarget(y);
    this._ensureRaf();
  }

  _paintFrame() {
    const opacities = this.cellOpacitySprings.values();
    for (let i = 0; i < this.cells.length; i += 1) {
      this.cells[i].fillRect.setAttribute("fill-opacity", Math.max(0.05, opacities[i]).toFixed(3));
    }
    this.reticleGroup.setAttribute(
      "transform",
      `translate(${this.reticleX.value.toFixed(1)}, ${this.reticleY.value.toFixed(1)})`
    );
  }

  _ensureRaf() {
    if (this.rafId || prefersReducedMotion()) {
      return;
    }
    this.lastTime = performance.now();
    const tick = (now) => {
      const dt = (now - this.lastTime) / 1000;
      this.lastTime = now;
      const m1 = this.cellOpacitySprings.step(dt);
      const m2 = this.reticleX.step(dt);
      const m3 = this.reticleY.step(dt);
      this._paintFrame();
      if (m1 || m2 || m3) {
        this.rafId = requestAnimationFrame(tick);
      } else {
        this.rafId = 0;
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _renderBreakdown(key) {
    const grid = this._gridForScope();
    const cfg = grid[key];
    if (!cfg) {
      return;
    }
    const p = cfg.policies;
    const lg = p.lightgbm_forecast;
    const bs = p.baseline_forecast;
    const oc = p.oracle;
    const scopeName =
      this.activeScope === "season"
        ? SEASON_LABELS[this.activeSeason] || this.activeSeason
        : "YEAR-2 POOLED";

    this.bdTitle.textContent = `${scopeName} · ${cfg.duration_hours}H JOB · ${cfg.slack_hours}H SLACK (n = ${lg.n_jobs.toLocaleString("en-US")})`;
    this.bdHeadline.textContent = `-${lg.co2_reduction_pct.value.toFixed(2)}% CO2 Saved`;

    clearNode(this.bdBarsSvg);
    const maxRed = Math.max(oc.co2_reduction_pct.value, 1);
    const barRows = [
      ["LIGHTGBM", lg.co2_reduction_pct.value, "var(--accent-ink)"],
      ["24H BASELINE", bs.co2_reduction_pct.value, "var(--alert-ink)"],
      ["ORACLE UPPER", oc.co2_reduction_pct.value, "var(--ink-secondary)"],
    ];
    barRows.forEach(([label, val, color], idx) => {
      const y = 16 + idx * 34;
      const maxW = 195;
      const barW = Math.max(3, (Math.max(0, val) / maxRed) * maxW);
      this.bdBarsSvg.appendChild(
        svgEl("text", {
          x: "2",
          y: String(y + 9),
          fill: "var(--ink-secondary)",
          "font-size": "9.5",
          "font-family": "monospace",
          textContent: label,
        })
      );
      this.bdBarsSvg.appendChild(
        svgEl("rect", {
          x: "98",
          y: String(y),
          width: String(maxW),
          height: "10",
          fill: "var(--rule-subtle)",
        })
      );
      this.bdBarsSvg.appendChild(
        svgEl("rect", {
          x: "98",
          y: String(y),
          width: barW.toFixed(1),
          height: "10",
          fill: color,
        })
      );
      this.bdBarsSvg.appendChild(
        svgEl("text", {
          x: "356",
          y: String(y + 9),
          fill: "var(--ink-primary)",
          "font-size": "10",
          "font-weight": "700",
          "font-family": "monospace",
          "text-anchor": "end",
          textContent: `-${val.toFixed(2)}%`,
        })
      );
    });

    clearNode(this.bdTable);
    const rows = [
      [
        "CO2 Reduction (95% CI)",
        `-${lg.co2_reduction_pct.value.toFixed(2)}% [-${lg.co2_reduction_pct.ci_low.toFixed(2)}, -${lg.co2_reduction_pct.ci_high.toFixed(2)}]`,
      ],
      [
        "Oracle Capture Ratio",
        `${lg.capture_ratio_pct.value.toFixed(2)}% (Base ${bs.capture_ratio_pct.value.toFixed(2)}%)`,
      ],
      [
        "P95 Regret vs Immediate",
        `${lg.p95_regret_gco2_kwh.value.toFixed(1)} vs ${bs.p95_regret_gco2_kwh.value.toFixed(1)} gCO2`,
      ],
      [
        "Jobs Worse Than Immediate",
        `${lg.pct_jobs_worse_than_immediate.value.toFixed(2)}% (Base ${bs.pct_jobs_worse_than_immediate.value.toFixed(2)}%)`,
      ],
      [
        "Mean Delay / SLA Met",
        `${lg.avg_delay_hours.value.toFixed(2)}h · ${lg.sla_compliance_pct.value.toFixed(1)}%`,
      ],
    ];
    for (const [k, v] of rows) {
      this.bdTable.appendChild(
        el(
          "div",
          { className: "spec-row" },
          el("span", { className: "spec-key", textContent: k }),
          el("span", { className: "spec-val", textContent: v })
        )
      );
    }
  }

  update({ snap = false } = {}) {
    for (const [k, btn] of Object.entries(this.metricBtns)) {
      const active = k === this.activeMetric;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const [k, btn] of Object.entries(this.scopeBtns)) {
      const active = k === this.activeScope;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }

    const grid = this._gridForScope();
    const mCfg = METRICS[this.activeMetric];
    const values = this.cells.map((c) => grid[c.key].policies.lightgbm_forecast[this.activeMetric].value);
    const minVal = Math.min(...values);
    const maxVal = Math.max(...values);
    const span = Math.max(1e-6, maxVal - minVal);
    const fillToken = mCfg.getFill();

    const targetOpacities = this.cells.map((c, idx) => {
      const lg = grid[c.key].policies.lightgbm_forecast;
      const stat = lg[this.activeMetric];
      c.fillRect.setAttribute("fill", fillToken);
      c.primaryTxt.textContent = mCfg.formatVal(stat.value);
      c.subTxt.textContent = `95% [${stat.ci_low.toFixed(1)}, ${stat.ci_high.toFixed(1)}]`;
      const norm = (values[idx] - minVal) / span;
      return 0.08 + norm * 0.38;
    });

    this._syncSelectedStates();
    const activeCellKey = this.hoveredKey || this.selectedKey;
    this._renderBreakdown(activeCellKey);

    if (snap || prefersReducedMotion()) {
      this.cellOpacitySprings = new SpringVector(targetOpacities, { stiffness: 185, damping: 22 });
      this._moveReticle(activeCellKey, { snap: true });
      this._paintFrame();
      return;
    }

    this.cellOpacitySprings.setTargets(targetOpacities);
    this._moveReticle(activeCellKey);
    this._ensureRaf();
  }
}
