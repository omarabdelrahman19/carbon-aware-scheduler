/**
 * ISSUE 01 — Sculptural Semicircular Arch + Living Orbital Telemetry + Docked Sundial Hero.
 * Photos remain 100% upright inside the fixed upper half-dome arch; rotation lives solely
 * in the docked 360-degree Rotary Compass Dial with magnetic detent snapping.
 */

import { ARTIFACTS } from "./artifacts.js";
import { ConfigPerformanceMatrix } from "./configMatrix.js";
import { clearNode, el, kineticBtn, svgEl } from "./dom.js";
import { ForecastInspector } from "./forecastInspector.js";
import { IntegrityDrawer } from "./integrityDrawer.js";
import { SchedulingPlayground } from "./playground.js";
import { SeasonalCanvasEngine } from "./seasonalCanvas.js";
import { SEASON_META, SeasonalMorphStage } from "./seasonalMorphStage.js";
import { OdometerDisplay, SpringValue, prefersReducedMotion } from "./spring.js";

const SEASON_ORDER = ["Q1_Winter", "Q2_Spring", "Q3_Summer", "Q4_Autumn"];
const CARDINAL_ANGLES = [0, 90, 180, 270];

function _angularDist(degA, degB) {
  return Math.abs(((((degA - degB) % 360) + 540) % 360) - 180);
}

class ControlRoomApp {
  constructor() {
    this.activeSeason = "Q2_Spring";
    this.wipePhase = "a";

    // Rotary 360° Compass Dial needle spring with critically-damped overshoot
    this.dialSpring = new SpringValue(SEASON_META[this.activeSeason].compassAngle, {
      stiffness: 165,
      damping: 15,
      mass: 1,
    });
    this.dialRaf = 0;
    this.dialLast = 0;
    this.dialTicks = [];
    this.dialDetents = [];
    this.breathRaf = 0;

    // Living orbital sun/time marker riding outer semicircular arch perimeter
    this.orbitalHourSpring = new SpringValue(12.0, { stiffness: 120, damping: 20, mass: 1 });
    this.orbitalRaf = 0;
    this.orbitalLast = 0;

    this.canvasEngine = new SeasonalCanvasEngine(
      document.getElementById("seasonal-canvas"),
      document.getElementById("portal-frame")
    );
    this.canvasEngine.start();

    this._initMasthead();
    this._buildArchRimSvg();
    this._initHeroGallery();
    this._initScrollAndChapterObservers();

    this.morphStage = new SeasonalMorphStage(
      document.getElementById("seasonal-morph-section"),
      ARTIFACTS,
      (seasonKey) => this.setSeason(seasonKey)
    );

    this.playground = new SchedulingPlayground(
      document.getElementById("playground-section"),
      ARTIFACTS,
      (telemetry) => this._handleScrubTelemetry(telemetry)
    );

    this.configMatrix = new ConfigPerformanceMatrix(
      document.getElementById("matrix-section"),
      ARTIFACTS,
      (durationHours, slackHours) => this.loadConfigInPlayground(durationHours, slackHours)
    );

    this.inspector = new ForecastInspector(
      document.getElementById("inspector-section"),
      ARTIFACTS
    );

    this.drawer = new IntegrityDrawer(
      document.getElementById("integrity-drawer"),
      document.getElementById("drawer-backdrop"),
      ARTIFACTS
    );

    this.setSeason(this.activeSeason, { snap: true });
    this._paintOrbitalMarker(12.0);
    this._startDialBreathing();

    requestAnimationFrame(() => {
      this.canvasEngine.resize();
      this._updateScrollProgress();
    });

    window.addEventListener("resize", () => {
      this.canvasEngine.resize();
      this._updateScrollProgress();
    });

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        if (this.breathRaf) {
          cancelAnimationFrame(this.breathRaf);
          this.breathRaf = 0;
        }
      } else {
        this._startDialBreathing();
      }
    });

    window.addEventListener("keydown", (ev) => {
      if (ev.altKey || ev.ctrlKey || ev.metaKey || (this.drawer && this.drawer.isOpen)) {
        return;
      }
      const tag = document.activeElement ? document.activeElement.tagName : "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") {
        return;
      }
      if (ev.key === "ArrowRight") {
        ev.preventDefault();
        this.stepSeason(1);
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        this.stepSeason(-1);
      } else if (ev.key === "1" || ev.key === "2" || ev.key === "3" || ev.key === "4") {
        ev.preventDefault();
        this.setSeason(SEASON_ORDER[Number(ev.key) - 1]);
      }
    });
  }

  stepSeason(delta) {
    const curIdx = SEASON_ORDER.indexOf(this.activeSeason);
    const nextIdx = (curIdx + delta + SEASON_ORDER.length) % SEASON_ORDER.length;
    this.setSeason(SEASON_ORDER[nextIdx], { direction: delta > 0 ? 1 : -1 });
  }

  loadConfigInPlayground(durationHours, slackHours) {
    this.playground.loadConfig(durationHours, slackHours);
    const targetEl = document.getElementById("playground-section");
    if (targetEl && typeof targetEl.scrollIntoView === "function") {
      targetEl.scrollIntoView({
        behavior: prefersReducedMotion() ? "auto" : "smooth",
        block: "start",
      });
    }
  }

  _initMasthead() {
    this.mastheadSeasonEl = document.getElementById("masthead-season-code");
    this.scrollProgressRect = document.getElementById("scroll-progress-rect");
    this.railLinks = Array.from(document.querySelectorAll(".chapter-rail-link"));

    const specMount = document.getElementById("spec-btn-mount");
    if (specMount) {
      clearNode(specMount);
      this.methodBtn = kineticBtn("METHODOLOGY", {
        italicLabel: "provenance",
        showArrow: true,
        ariaLabel: "Open Methodology and Provenance Sheet",
        onClick: () => this.drawer.open(this.methodBtn),
      });
      specMount.appendChild(this.methodBtn);
    }
  }

  _updateScrollProgress() {
    if (!this.scrollProgressRect) {
      return;
    }
    const maxScroll = Math.max(1, document.documentElement.scrollHeight - window.innerHeight);
    const frac = Math.max(0, Math.min(1, window.scrollY / maxScroll));
    this.scrollProgressRect.setAttribute("width", (frac * 1000).toFixed(2));
  }

  _initScrollAndChapterObservers() {
    window.addEventListener("scroll", () => this._updateScrollProgress(), { passive: true });

    const bands = Array.from(document.querySelectorAll(".chapter-band"));
    if (prefersReducedMotion() || typeof IntersectionObserver === "undefined") {
      for (const band of bands) {
        band.dataset.revealed = "true";
      }
    } else {
      const revealObserver = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (entry.isIntersecting) {
              entry.target.dataset.revealed = "true";
              revealObserver.unobserve(entry.target);
            }
          }
        },
        { threshold: 0.08 }
      );
      for (const band of bands) {
        revealObserver.observe(band);
      }
    }

    const sectionIds = [
      "hero-section",
      "seasonal-morph-section",
      "playground-section",
      "matrix-section",
      "inspector-section",
    ];
    if (typeof IntersectionObserver !== "undefined" && this.railLinks.length) {
      const navObserver = new IntersectionObserver(
        (entries) => {
          let bestId = null;
          let bestRatio = 0;
          for (const entry of entries) {
            if (entry.isIntersecting && entry.intersectionRatio >= bestRatio) {
              bestRatio = entry.intersectionRatio;
              bestId = entry.target.id;
            }
          }
          if (!bestId) {
            return;
          }
          for (const link of this.railLinks) {
            const isMatch = link.dataset.chapter === bestId;
            link.dataset.active = isMatch ? "true" : "false";
            if (isMatch) {
              link.setAttribute("aria-current", "location");
            } else {
              link.removeAttribute("aria-current");
            }
          }
        },
        { rootMargin: "-20% 0px -55% 0px", threshold: [0.05, 0.25, 0.5] }
      );
      for (const id of sectionIds) {
        const elNode = document.getElementById(id);
        if (elNode) {
          navObserver.observe(elNode);
        }
      }
    }
  }

  _buildArchRimSvg() {
    const svg = document.getElementById("arch-rim-svg");
    if (!svg) {
      return;
    }
    clearNode(svg);

    const cx = 340;
    const cy = 340;
    const outerR = 339;
    const innerR = 331;

    // 1px outer architectural semicircle rim & flat horizon baseline
    svg.appendChild(
      svgEl("path", {
        d: `M 1 ${cy} A ${outerR} ${outerR} 0 0 1 679 ${cy}`,
        fill: "none",
        stroke: "var(--rule-strong)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl("line", {
        x1: "0",
        y1: "339.5",
        x2: "680",
        y2: "339.5",
        stroke: "var(--rule-strong)",
        "stroke-width": "1",
      })
    );

    // Calibrated degree ticks along the upper 180-degree arc (every 5°)
    for (let deg = 0; deg <= 180; deg += 5) {
      const rad = Math.PI + (deg * Math.PI) / 180;
      const isCardinal = deg % 45 === 0;
      const isMajor = deg % 15 === 0;
      const rIn = isCardinal ? innerR - 6 : isMajor ? innerR - 2 : innerR + 3;
      svg.appendChild(
        svgEl("line", {
          x1: (cx + Math.cos(rad) * rIn).toFixed(2),
          y1: (cy + Math.sin(rad) * rIn).toFixed(2),
          x2: (cx + Math.cos(rad) * outerR).toFixed(2),
          y2: (cy + Math.sin(rad) * outerR).toFixed(2),
          stroke: isCardinal ? "var(--accent-ink)" : isMajor ? "var(--ink-muted)" : "var(--rule-strong)",
          "stroke-width": isCardinal ? "1.3" : "0.9",
        })
      );
    }

    // Living Orbital Sun/Time Indicator riding outer semicircular arch perimeter
    this.orbitalGroup = svgEl("g", { id: "arch-orbital-marker" });
    this.orbitalTickLine = svgEl("line", {
      stroke: "var(--accent-ink)",
      "stroke-width": "1.6",
    });
    this.orbitalHalo = svgEl("circle", {
      r: "5",
      fill: "var(--bg-ground)",
      stroke: "var(--accent-ink)",
      "stroke-width": "1.4",
    });
    this.orbitalCore = svgEl("circle", {
      r: "2.1",
      fill: "var(--ink-primary)",
    });
    this.orbitalLabel = svgEl("text", {
      fill: "var(--accent-ink)",
      "font-size": "9",
      "font-weight": "700",
      "font-family": "monospace",
      "text-anchor": "middle",
    });

    this.orbitalGroup.appendChild(this.orbitalTickLine);
    this.orbitalGroup.appendChild(this.orbitalHalo);
    this.orbitalGroup.appendChild(this.orbitalCore);
    this.orbitalGroup.appendChild(this.orbitalLabel);
    svg.appendChild(this.orbitalGroup);
  }

  _paintOrbitalMarker(utcHour) {
    if (!this.orbitalHalo) {
      return;
    }
    const clampedH = Math.max(0, Math.min(24, utcHour));
    // 00:00 UTC -> 180° (left horizon), 12:00 UTC -> 270° (zenith), 24:00 UTC -> 360° (right horizon)
    const rad = Math.PI + (clampedH / 24) * Math.PI;
    const cx = 340;
    const cy = 340;
    const outerR = 339;
    const ix = cx + Math.cos(rad) * (outerR - 9);
    const iy = cy + Math.sin(rad) * (outerR - 9);
    const ox = cx + Math.cos(rad) * outerR;
    const oy = cy + Math.sin(rad) * outerR;
    const lx = cx + Math.cos(rad) * (outerR + 16);
    const ly = cy + Math.sin(rad) * (outerR + 16);

    this.orbitalTickLine.setAttribute("x1", ix.toFixed(1));
    this.orbitalTickLine.setAttribute("y1", iy.toFixed(1));
    this.orbitalTickLine.setAttribute("x2", ox.toFixed(1));
    this.orbitalTickLine.setAttribute("y2", oy.toFixed(1));
    this.orbitalHalo.setAttribute("cx", ox.toFixed(1));
    this.orbitalHalo.setAttribute("cy", oy.toFixed(1));
    this.orbitalCore.setAttribute("cx", ox.toFixed(1));
    this.orbitalCore.setAttribute("cy", oy.toFixed(1));
    this.orbitalLabel.setAttribute("x", lx.toFixed(1));
    this.orbitalLabel.setAttribute("y", Math.max(-2, ly + 3).toFixed(1));

    const hh = Math.floor(clampedH) % 24;
    const mm = Math.round((clampedH - Math.floor(clampedH)) * 60) % 60;
    this.orbitalLabel.textContent = `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}`;
  }

  _buildEdgeArrowButton(direction) {
    const isPrev = direction === -1;
    const pathD = isPrev
      ? "M42 9 L4 9 M11 2 L4 9 L11 16"
      : "M2 9 L40 9 M33 2 L40 9 L33 16";

    const makeArrowSvg = (cls) => {
      const s = svgEl("svg", {
        class: `edge-arrow-svg ${cls}`,
        viewBox: "0 0 44 18",
        fill: "none",
        stroke: "currentColor",
        "stroke-width": "1.4",
      });
      s.appendChild(svgEl("path", { d: pathD, "stroke-linecap": "square" }));
      return s;
    };

    const frontLabel = el("span", { className: "edge-face edge-front" });
    const backLabel = el("em", { className: "edge-face edge-back" });

    const btn = el(
      "button",
      {
        type: "button",
        className: `edge-arrow-btn ${isPrev ? "is-prev" : "is-next"}`,
        "aria-label": isPrev ? "Previous Season" : "Next Season",
        onClick: () => this.stepSeason(direction),
      },
      el("span", { className: "edge-dir-meta", textContent: isPrev ? "PREV" : "NEXT" }),
      el(
        "span",
        { className: "edge-arrow-clip", "aria-hidden": "true" },
        makeArrowSvg("ea-out"),
        makeArrowSvg("ea-in")
      ),
      el("span", { className: "edge-label-slot" }, frontLabel, backLabel)
    );

    return { btn, frontLabel, backLabel };
  }

  _buildRotaryChronometerDial() {
    const svg = svgEl("svg", {
      class: "rotary-dial-svg",
      viewBox: "0 0 160 160",
      role: "group",
      "aria-label": "Rotary 360-degree Season Compass Dial (click or drag)",
    });

    svg.appendChild(
      svgEl("circle", {
        cx: "80",
        cy: "80",
        r: "68",
        fill: "var(--bg-ground)",
        "fill-opacity": "0.94",
        stroke: "var(--rule-strong)",
        "stroke-width": "1",
      })
    );
    svg.appendChild(
      svgEl("circle", {
        cx: "80",
        cy: "80",
        r: "41",
        fill: "none",
        stroke: "var(--rule-subtle)",
        "stroke-width": "1",
      })
    );

    this.dialTicks = [];
    for (let i = 0; i < 36; i += 1) {
      const clockDeg = i * 10;
      const rad = ((clockDeg - 90) * Math.PI) / 180;
      const isCardinal = i % 9 === 0;
      const r0 = isCardinal ? 54 : 61;
      const r1 = 68;
      const tickEl = svgEl("line", {
        x1: (80 + Math.cos(rad) * r0).toFixed(2),
        y1: (80 + Math.sin(rad) * r0).toFixed(2),
        x2: (80 + Math.cos(rad) * r1).toFixed(2),
        y2: (80 + Math.sin(rad) * r1).toFixed(2),
        stroke: isCardinal ? "var(--ink-secondary)" : "var(--ink-muted)",
        "stroke-opacity": isCardinal ? "0.85" : "0.45",
        "stroke-width": isCardinal ? "1.4" : "0.9",
      });
      this.dialTicks.push({ el: tickEl, deg: clockDeg, isCardinal });
      svg.appendChild(tickEl);
    }

    this.dialDetents = [];
    for (const cDeg of CARDINAL_ANGLES) {
      const rad = ((cDeg - 90) * Math.PI) / 180;
      const mx = 80 + Math.cos(rad) * 48;
      const my = 80 + Math.sin(rad) * 48;
      const detEl = svgEl("circle", {
        cx: mx.toFixed(2),
        cy: my.toFixed(2),
        r: "2.2",
        fill: "var(--rule-strong)",
      });
      this.dialDetents.push({ el: detEl, deg: cDeg });
      svg.appendChild(detEl);
    }

    this.dialNeedleGroup = svgEl("g", { transform: "rotate(90 80 80)" });
    this.dialNeedleGroup.appendChild(
      svgEl("line", {
        x1: "80",
        y1: "88",
        x2: "80",
        y2: "24",
        stroke: "var(--accent-ink)",
        "stroke-width": "2.2",
        "stroke-linecap": "square",
      })
    );
    this.dialNeedleGroup.appendChild(
      svgEl("circle", {
        cx: "80",
        cy: "24",
        r: "3.4",
        fill: "var(--accent-ink)",
      })
    );
    this.dialNeedleGroup.appendChild(
      svgEl("circle", {
        cx: "80",
        cy: "80",
        r: "4.5",
        fill: "var(--ink-primary)",
      })
    );
    svg.appendChild(this.dialNeedleGroup);

    const placements = [
      ["Q1_Winter", "WIN", 80, 9],
      ["Q2_Spring", "SPR", 153, 83],
      ["Q3_Summer", "SUM", 80, 157],
      ["Q4_Autumn", "AUT", 7, 83],
    ];
    this.dialLabels = {};
    for (const [key, code, tx, ty] of placements) {
      const labelEl = svgEl("text", {
        class: "dial-label",
        x: String(tx),
        y: String(ty),
        "text-anchor": "middle",
        textContent: code,
      });
      labelEl.addEventListener("click", (ev) => {
        ev.stopPropagation();
        this.setSeason(key);
      });
      this.dialLabels[key] = labelEl;
      svg.appendChild(labelEl);
    }

    let isDragging = false;
    const pointerToDeg = (ev) => {
      const rect = svg.getBoundingClientRect();
      const sx = ((ev.clientX - rect.left) / Math.max(1, rect.width)) * 160 - 80;
      const sy = ((ev.clientY - rect.top) / Math.max(1, rect.height)) * 160 - 80;
      if (Math.hypot(sx, sy) < 9) {
        return null;
      }
      return ((Math.atan2(sx, -sy) * 180) / Math.PI + 360) % 360;
    };

    const pickQuadrantFromDeg = (deg, { magneticPull = false } = {}) => {
      if (deg === null) {
        return;
      }
      const qIdx = Math.round(deg / 90) % 4;
      const detentDeg = CARDINAL_ANGLES[qIdx];
      const distToDetent = _angularDist(deg, detentDeg);

      if (magneticPull && !prefersReducedMotion()) {
        const displayDeg = distToDetent <= 14 ? detentDeg : deg;
        this._paintDialNeedle(displayDeg);
      }

      const targetKey = SEASON_ORDER[qIdx];
      if (targetKey !== this.activeSeason && (!magneticPull || distToDetent <= 34)) {
        const curIdx = SEASON_ORDER.indexOf(this.activeSeason);
        const stepDiff = (qIdx - curIdx + 4) % 4;
        const dir = stepDiff === 3 ? -1 : 1;
        this.setSeason(targetKey, { direction: dir });
      }
    };

    svg.addEventListener("pointerdown", (ev) => {
      isDragging = true;
      svg.classList.add("is-dragging");
      svg.setPointerCapture(ev.pointerId);
      pickQuadrantFromDeg(pointerToDeg(ev), { magneticPull: false });
    });
    svg.addEventListener("pointermove", (ev) => {
      if (isDragging) {
        pickQuadrantFromDeg(pointerToDeg(ev), { magneticPull: true });
      }
    });
    const endDrag = () => {
      if (!isDragging) {
        return;
      }
      isDragging = false;
      svg.classList.remove("is-dragging");
      this._rotateChronometerDial(SEASON_META[this.activeSeason].compassAngle);
    };
    svg.addEventListener("pointerup", endDrag);
    svg.addEventListener("pointercancel", endDrag);

    return svg;
  }

  _paintDialNeedle(angleDeg) {
    this.dialNeedleGroup.setAttribute("transform", `rotate(${angleDeg.toFixed(2)} 80 80)`);

    for (const t of this.dialTicks) {
      const dist = _angularDist(angleDeg, t.deg);
      const near = dist <= 24;
      if (near) {
        const ratio = 1 - dist / 24;
        t.el.setAttribute("stroke", "var(--accent-ink)");
        t.el.setAttribute("stroke-opacity", (0.5 + ratio * 0.5).toFixed(2));
        t.el.setAttribute("stroke-width", t.isCardinal ? "2" : "1.4");
      } else {
        t.el.setAttribute("stroke", t.isCardinal ? "var(--ink-secondary)" : "var(--ink-muted)");
        t.el.setAttribute("stroke-opacity", t.isCardinal ? "0.85" : "0.42");
        t.el.setAttribute("stroke-width", t.isCardinal ? "1.4" : "0.9");
      }
    }

    for (const det of this.dialDetents) {
      const locked = _angularDist(angleDeg, det.deg) <= 8;
      det.el.setAttribute("fill", locked ? "var(--accent-ink)" : "var(--rule-strong)");
      det.el.setAttribute("r", locked ? "3" : "2.1");
    }
  }

  _startDialBreathing() {
    if (this.breathRaf || document.hidden || prefersReducedMotion()) {
      return;
    }
    const pulse = (now) => {
      if (document.hidden || prefersReducedMotion()) {
        this.breathRaf = 0;
        return;
      }
      if (this.dialSpring.settled && this.dialDetents.length) {
        const activeDeg = SEASON_META[this.activeSeason].compassAngle;
        const wave = 0.5 + 0.5 * Math.sin(now * 0.0022);
        for (const det of this.dialDetents) {
          if (_angularDist(activeDeg, det.deg) <= 8) {
            det.el.setAttribute("r", (2.5 + 0.7 * wave).toFixed(2));
            det.el.setAttribute("fill-opacity", (0.72 + 0.28 * wave).toFixed(2));
          } else {
            det.el.setAttribute("fill-opacity", "0.65");
          }
        }
      }
      this.breathRaf = requestAnimationFrame(pulse);
    };
    this.breathRaf = requestAnimationFrame(pulse);
  }

  _initHeroGallery() {
    const topMount = document.getElementById("hero-top-mount");
    const prevMount = document.getElementById("prev-arrow-mount");
    const nextMount = document.getElementById("next-arrow-mount");
    const dockMount = document.getElementById("hero-dock-mount");
    const stripMount = document.getElementById("hero-strip-mount");

    clearNode(topMount);
    clearNode(prevMount);
    clearNode(nextMount);
    clearNode(dockMount);
    clearNode(stripMount);

    // Tier 1: Quiet index stamp + Oversized Display Serif Season Title
    this.heroKickerEl = el("div", { className: "micro-label" });
    this.heroTitleEl = el("h1", { className: "hero-display-serif", dataset: { wipe: "a" } });
    topMount.appendChild(this.heroKickerEl);
    topMount.appendChild(el("div", { className: "hero-headline-clip" }, this.heroTitleEl));

    // Tier 2: Completely transparent Left & Right Screen-Edge Arrows
    const prevArrow = this._buildEdgeArrowButton(-1);
    const nextArrow = this._buildEdgeArrowButton(1);
    this.prevFrontEl = prevArrow.frontLabel;
    this.prevBackEl = prevArrow.backLabel;
    this.nextFrontEl = nextArrow.frontLabel;
    this.nextBackEl = nextArrow.backLabel;
    prevMount.appendChild(prevArrow.btn);
    nextMount.appendChild(nextArrow.btn);

    // Tier 3: Dock Astride Horizon Baseline — Narrative Deck + Centered 360° Sundial Compass + Sky Readout
    const roi = ARTIFACTS.metrics.carbon_roi;
    const slack24 = ARTIFACTS.simulation.overall_grid.d2h_s24h.policies;

    this.heroDeckEl = el("p", { className: "hero-editorial-deck" });
    const dialSvg = this._buildRotaryChronometerDial();

    this.readoutClockEl = el("span", { textContent: "12:00 UTC" });
    this.readoutIntensityEl = el("span", { textContent: "-- gCO2/kWh" });
    this.readoutModeEl = el("span", { textContent: "LGBM SLOT" });

    dockMount.appendChild(this.heroDeckEl);
    dockMount.appendChild(
      el(
        "div",
        { className: "rotary-dial-wrap" },
        dialSvg,
        el("span", { className: "dial-hint", textContent: "DRAG OR PRESS ← → · 1–4" })
      )
    );
    dockMount.appendChild(
      el(
        "div",
        { className: "sky-readout-strip" },
        el("div", { className: "readout-row" }, el("span", { className: "readout-key", textContent: "SKY / CLOCK" }), this.readoutClockEl),
        el("div", { className: "readout-row" }, el("span", { className: "readout-key", textContent: "INTENSITY" }), this.readoutIntensityEl),
        el("div", { className: "readout-row" }, el("span", { className: "readout-key", textContent: "COUPLING" }), this.readoutModeEl),
        el(
          "div",
          { className: "readout-row" },
          el("span", { className: "readout-key", textContent: "24H P95 CUT" }),
          el("span", {
            textContent: `${slack24.baseline_forecast.p95_regret_gco2_kwh.value.toFixed(0)} → ${slack24.lightgbm_forecast.p95_regret_gco2_kwh.value.toFixed(0)}`,
          })
        )
      )
    );

    // Tier 4: Calibrated 4-Column Bottom Telemetry Ribbon (pure climate/ML copy)
    const y2Flagship = ARTIFACTS.simulation.overall_grid.d2h_s12h.policies.lightgbm_forecast;

    const kpi1Val = el("div", { className: "telemetry-num is-accent" });
    const kpi2Val = el("div", { className: "telemetry-num" });
    const kpi3Val = el("div", { className: "telemetry-num" });
    const kpi4Val = el("div", { className: "telemetry-num" });

    this.odoSaved = new OdometerDisplay(kpi1Val, { decimals: 2, suffix: "%" });
    this.odoCapture = new OdometerDisplay(kpi2Val, { decimals: 2, suffix: "%" });
    this.odoRegret = new OdometerDisplay(kpi3Val, { decimals: 1, prefix: "59 → ", suffix: "" });
    this.odoRoi = new OdometerDisplay(kpi4Val, { decimals: 4, suffix: " g" });

    this.seasonSavedSpan = el("span", { className: "telemetry-season-val" });
    this.odoSeasonSaved = new OdometerDisplay(this.seasonSavedSpan, { decimals: 2, suffix: "%" });
    this.kpi1Cap = el("div", { className: "telemetry-season-pill" });
    this.kpi2Cap = el("div", { className: "telemetry-season-pill" });
    this.kpi3Cap = el("div", { className: "telemetry-season-pill" });
    this.kpi4Cap = el("div", {
      className: "telemetry-caption",
      textContent: `${roi.total_train_seconds.toFixed(2)}s train (20 seasonal models · 65W CPU bound)`,
    });

    stripMount.appendChild(
      el(
        "div",
        { id: "hero-telemetry-strip", className: "telemetry-strip" },
        el(
          "div",
          { className: "telemetry-cell" },
          el("div", { className: "telemetry-label", textContent: "CO2 REDUCED (YEAR-2 2H / 12H)" }),
          kpi1Val,
          this.kpi1Cap
        ),
        el(
          "div",
          { className: "telemetry-cell" },
          el("div", { className: "telemetry-label", textContent: "ORACLE CAPTURE RATIO" }),
          kpi2Val,
          this.kpi2Cap
        ),
        el(
          "div",
          { className: "telemetry-cell" },
          el("div", { className: "telemetry-label", textContent: "P95 TAIL REGRET CUT (24H)" }),
          kpi3Val,
          this.kpi3Cap
        ),
        el(
          "div",
          { className: "telemetry-cell" },
          el("div", { className: "telemetry-label", textContent: "ANNUAL ML CO2 OVERHEAD" }),
          kpi4Val,
          this.kpi4Cap
        )
      )
    );

    this.odoSaved.setValue(y2Flagship.co2_reduction_pct.value, { snap: true });
    this.odoCapture.setValue(y2Flagship.capture_ratio_pct.value, { snap: true });
    this.odoRegret.setValue(slack24.lightgbm_forecast.p95_regret_gco2_kwh.value, { snap: true });
    this.odoRoi.setValue(roi.total_annual_ml_co2_grams_upper_bound, { snap: true });
  }

  _handleScrubTelemetry({ utcHour, intensityGco2, label }) {
    const h = Math.floor(utcHour) % 24;
    const m = Math.round((utcHour - Math.floor(utcHour)) * 60) % 60;
    this.readoutClockEl.textContent = `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")} UTC`;
    this.readoutIntensityEl.textContent = `${intensityGco2.toFixed(1)} gCO2/kWh`;
    this.readoutModeEl.textContent = label || "LIVE COUPLED";
    this.canvasEngine.setTelemetryState({ utcHour, intensityGco2 });

    if (prefersReducedMotion()) {
      this.orbitalHourSpring.snap(utcHour);
      this._paintOrbitalMarker(utcHour);
      return;
    }
    this.orbitalHourSpring.setTarget(utcHour);
    if (!this.orbitalRaf) {
      this.orbitalLast = performance.now();
      const tick = (now) => {
        const dt = (now - this.orbitalLast) / 1000;
        this.orbitalLast = now;
        const moving = this.orbitalHourSpring.step(dt);
        this._paintOrbitalMarker(this.orbitalHourSpring.value);
        if (moving) {
          this.orbitalRaf = requestAnimationFrame(tick);
        } else {
          this.orbitalRaf = 0;
        }
      };
      this.orbitalRaf = requestAnimationFrame(tick);
    }
  }

  _rotateChronometerDial(targetDeg, { snap = false, direction = null } = {}) {
    for (const [k, labelEl] of Object.entries(this.dialLabels)) {
      labelEl.setAttribute("class", k === this.activeSeason ? "dial-label is-active" : "dial-label");
    }

    const curMod = ((this.dialSpring.value % 360) + 360) % 360;
    let deltaDeg = ((((targetDeg - curMod) % 360) + 540) % 360) - 180;
    if (direction === 1) {
      deltaDeg = (targetDeg - curMod + 360) % 360;
      if (deltaDeg === 0 && !snap) {
        deltaDeg = 360;
      }
    } else if (direction === -1) {
      const ccw = (curMod - targetDeg + 360) % 360;
      deltaDeg = -ccw;
      if (deltaDeg === 0 && !snap) {
        deltaDeg = -360;
      }
    }
    const continuousTarget = this.dialSpring.value + deltaDeg;

    if (snap || prefersReducedMotion()) {
      this.dialSpring.snap(targetDeg);
      this._paintDialNeedle(this.dialSpring.value);
      return;
    }
    this.dialSpring.setTarget(continuousTarget);
    if (!this.dialRaf) {
      this.dialLast = performance.now();
      const tick = (now) => {
        const dt = (now - this.dialLast) / 1000;
        this.dialLast = now;
        const moving = this.dialSpring.step(dt);
        this._paintDialNeedle(this.dialSpring.value);
        if (moving) {
          this.dialRaf = requestAnimationFrame(tick);
        } else {
          this.dialRaf = 0;
        }
      };
      this.dialRaf = requestAnimationFrame(tick);
    }
  }

  _updateEdgePreviews() {
    const idx = SEASON_ORDER.indexOf(this.activeSeason);
    const prevKey = SEASON_ORDER[(idx - 1 + 4) % 4];
    const nextKey = SEASON_ORDER[(idx + 1) % 4];
    const prevMeta = SEASON_META[prevKey];
    const nextMeta = SEASON_META[nextKey];

    this.prevFrontEl.textContent = prevMeta.shortCode;
    this.prevBackEl.textContent = prevMeta.serifItalic;
    this.nextFrontEl.textContent = nextMeta.shortCode;
    this.nextBackEl.textContent = nextMeta.serifItalic;
  }

  setSeason(seasonKey, { snap = false, direction = null } = {}) {
    if (!SEASON_META[seasonKey]) {
      return;
    }
    const oldIdx = SEASON_ORDER.indexOf(this.activeSeason);
    const newIdx = SEASON_ORDER.indexOf(seasonKey);
    const resolvedDir =
      direction === 1 || direction === -1
        ? direction
        : (newIdx - oldIdx + 4) % 4 === 3
        ? -1
        : 1;

    this.activeSeason = seasonKey;
    document.body.dataset.season = seasonKey;

    const meta = SEASON_META[seasonKey];
    const seasonFlagship =
      ARTIFACTS.simulation.seasonal_grid[seasonKey].d2h_s12h.policies.lightgbm_forecast;

    if (this.mastheadSeasonEl) {
      this.mastheadSeasonEl.textContent = `${meta.indexLabel} · ${meta.serifItalic.toUpperCase()}`;
    }

    this.heroKickerEl.textContent = meta.kicker;
    clearNode(this.heroTitleEl);
    this.heroTitleEl.appendChild(document.createTextNode(meta.serifPrefix));
    this.heroTitleEl.appendChild(el("em", { textContent: meta.serifItalic }));
    this.wipePhase = this.wipePhase === "a" ? "b" : "a";
    this.heroTitleEl.dataset.wipe = this.wipePhase;
    this.heroDeckEl.textContent = meta.note;

    this.odoSeasonSaved.setValue(seasonFlagship.co2_reduction_pct.value, { snap });
    clearNode(this.kpi1Cap);
    this.kpi1Cap.appendChild(document.createTextNode(`${meta.shortCode}: `));
    this.kpi1Cap.appendChild(this.seasonSavedSpan);
    this.kpi1Cap.appendChild(
      document.createTextNode(
        ` [${seasonFlagship.co2_reduction_pct.ci_low.toFixed(1)}, ${seasonFlagship.co2_reduction_pct.ci_high.toFixed(1)}]`
      )
    );

    this.kpi2Cap.textContent = `${meta.shortCode}: ${seasonFlagship.capture_ratio_pct.value.toFixed(2)}% of Oracle`;
    this.kpi3Cap.textContent = `${meta.shortCode} 12h: ${seasonFlagship.p95_regret_gco2_kwh.value.toFixed(2)} gCO2 (${seasonFlagship.pct_jobs_worse_than_immediate.value.toFixed(1)}% worse)`;

    this._updateEdgePreviews();
    this._rotateChronometerDial(meta.compassAngle, { snap, direction: resolvedDir });
    this.canvasEngine.setSeason(seasonKey, resolvedDir);
    this.morphStage.update(seasonKey, { snap });
    this.playground.setSeasonFilter(seasonKey);
    this.configMatrix.setSeason(seasonKey);
    this.inspector.setSeason(seasonKey);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  new ControlRoomApp();
});
