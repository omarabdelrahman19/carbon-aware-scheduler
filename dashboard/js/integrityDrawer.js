/**
 * Matte Slide-Over Editorial Methodology & Provenance Sheet.
 * Pure climate telemetry, dataset completeness, purged causal protocol, and model Carbon ROI.
 */

import { clearNode, el, kineticBtn } from "./dom.js";

export class IntegrityDrawer {
  constructor(drawerEl, backdropEl, artifacts) {
    this.drawerEl = drawerEl;
    this.backdropEl = backdropEl;
    this.artifacts = artifacts;
    this.isOpen = false;
    this.lastTriggerEl = null;

    this._render();
    this.backdropEl.addEventListener("click", () => this.close());
    window.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && this.isOpen) {
        this.close();
      }
    });
  }

  open(triggerEl = null) {
    this.lastTriggerEl = triggerEl || document.activeElement;
    this.isOpen = true;
    this.backdropEl.hidden = false;
    this.drawerEl.hidden = false;
    requestAnimationFrame(() => {
      this.backdropEl.classList.add("is-open");
      this.drawerEl.classList.add("is-open");
      if (this.closeBtn && typeof this.closeBtn.focus === "function") {
        this.closeBtn.focus();
      }
    });
  }

  close() {
    this.isOpen = false;
    this.backdropEl.classList.remove("is-open");
    this.drawerEl.classList.remove("is-open");
    const restoreTarget = this.lastTriggerEl;
    setTimeout(() => {
      if (!this.isOpen) {
        this.backdropEl.hidden = true;
        this.drawerEl.hidden = true;
        if (restoreTarget && typeof restoreTarget.focus === "function" && document.contains(restoreTarget)) {
          restoreTarget.focus();
        }
      }
    }, 280);
  }

  _render() {
    clearNode(this.drawerEl);
    const meta = this.artifacts.metadata;
    const gap = meta.gap_audit;
    const roi = this.artifacts.metrics.carbon_roi;
    const completenessPct = ((gap.observed_actual_count / gap.total_expected_slots) * 100).toFixed(2);

    this.closeBtn = kineticBtn("CLOSE [ESC]", {
      italicLabel: "dismiss",
      ariaLabel: "Close Methodology and Provenance Sheet",
      onClick: () => this.close(),
    });

    this.drawerEl.appendChild(
      el(
        "div",
        { className: "sheet-head" },
        el(
          "div",
          {},
          el("div", { className: "micro-label", textContent: "RESEARCH PROVENANCE" }),
          el(
            "h2",
            { id: "drawer-title", className: "chapter-title" },
            "Methodology & ",
            el("em", { textContent: "Provenance" })
          )
        ),
        this.closeBtn
      )
    );

    this.drawerEl.appendChild(
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "24-MONTH PURGED EXPANDING-WINDOW VALIDATION" }),
        el(
          "div",
          { className: "split-diagram" },
          el("div", { className: "split-cell", textContent: "Y1 TRAIN (10M)" }),
          el("div", { className: "split-cell is-val", textContent: "VAL" }),
          el("div", { className: "split-cell is-test", textContent: "Q1" }),
          el("div", { className: "split-cell is-test", textContent: "Q2" }),
          el("div", { className: "split-cell is-test", textContent: "Q3" }),
          el("div", { className: "split-cell is-test", textContent: "Q4" })
        ),
        el("p", {
          className: "muted-copy",
          textContent: `Fixed UTC window: ${meta.dataset_window.start_utc} → ${meta.dataset_window.end_utc} (${meta.dataset_window.chunk_count} half-month windows, ${meta.dataset_window.processed_row_count.toLocaleString("en-US")} slots).`,
        })
      )
    );

    this.drawerEl.appendChild(
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "UK NATIONAL GRID ESO DATASET COMPLETENESS" }),
        el(
          "div",
          { className: "spec-table" },
          this._specRow("Observed Half-Hour Actuals", `${gap.observed_actual_count.toLocaleString("en-US")} / ${gap.total_expected_slots.toLocaleString("en-US")} (${completenessPct}%)`),
          this._specRow("Missing Ground-Truth Actuals", `${gap.missing_actual_count} slots (${gap.missing_actual_pct.toFixed(4)}%)`),
          this._specRow("Validation & Year-2 Test Missing", "0 slots (100.0% complete)"),
          this._specRow("Single Contiguous Gap (Y1 Train)", `${gap.longest_gaps[0].start_utc} → ${gap.longest_gaps[0].end_utc} (${gap.max_gap_hours}h)`)
        )
      )
    );

    this.drawerEl.appendChild(
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "STRICT CAUSAL FORECASTING PROTOCOL" }),
        el(
          "div",
          { className: "spec-table" },
          this._specRow("Horizon Target Purging", "target_ts < next_split_start (zero look-ahead)"),
          this._specRow("Ground-Truth Target Purity", "Raw intensity.actual only (zero imputation)"),
          this._specRow("Exogenous ESO Forecast", "Excluded from model inputs (external benchmark)"),
          this._specRow("Causal Job Execution", "Scheduler reads only t_0 forecast trajectories")
        )
      )
    );

    this.drawerEl.appendChild(
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "MODEL CARBON ROI OVERHEAD" }),
        el(
          "div",
          { className: "spec-table" },
          this._specRow("20 Seasonal Models Train Time", `${roi.total_train_seconds.toFixed(2)} s (${roi.mean_model_train_seconds.toFixed(3)} s/model)`),
          this._specRow("Median Single-Sample Latency", `${roi.median_single_sample_inference_ms.toFixed(4)} ms`),
          this._specRow("Annual Model CO2 Upper Bound", `${roi.total_annual_ml_co2_grams_upper_bound.toFixed(4)} gCO2/yr`)
        ),
        el("p", { className: "muted-copy", textContent: roi.methodology_note })
      )
    );

    this.drawerEl.appendChild(
      el(
        "div",
        {},
        el("div", { className: "micro-label", textContent: "SCIENTIFIC SCOPE & LIMITATIONS" }),
        el(
          "div",
          { className: "spec-table" },
          this._specRow("Grid Geography", "Great Britain transmission system (National Grid ESO)"),
          this._specRow("Emissions Accounting", "Grid-average gCO2/kWh rather than marginal dispatch"),
          this._specRow("24h History Saturation", "Lag-only inputs saturate near 24h without external NWP weather")
        ),
        el("div", { className: "micro-label", textContent: "PROCESSED DATASET SHA-256 DIGEST" }),
        el("div", { className: "sha-box", textContent: meta.processed_parquet_sha256 })
      )
    );
  }

  _specRow(label, value) {
    return el(
      "div",
      { className: "spec-row" },
      el("span", { className: "spec-key", textContent: label }),
      el("span", { className: "spec-val", textContent: value })
    );
  }
}
