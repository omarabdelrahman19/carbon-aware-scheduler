/**
 * 100% Client-Side Causal SLA Scheduling Simulator.
 * Mirrors research_core/simulation/scheduler.py piecewise-linear interpolation and earliest-argmin tie-breaking.
 */

export const ANCHOR_STEPS = [0, 2, 6, 12, 24, 48];

export function buildPiecewiseLinearTrajectory(anchors, totalSteps) {
  if (!Array.isArray(anchors) || anchors.length !== ANCHOR_STEPS.length) {
    throw new Error("Expected 6 forecast anchors [0h, 1h, 3h, 6h, 12h, 24h]");
  }
  const out = new Array(totalSteps);
  for (let step = 0; step < totalSteps; step += 1) {
    if (step <= ANCHOR_STEPS[0]) {
      out[step] = anchors[0];
    } else if (step >= ANCHOR_STEPS[ANCHOR_STEPS.length - 1]) {
      out[step] = anchors[anchors.length - 1];
    } else {
      let seg = 0;
      for (let i = 0; i < ANCHOR_STEPS.length - 1; i += 1) {
        if (step >= ANCHOR_STEPS[i] && step <= ANCHOR_STEPS[i + 1]) {
          seg = i;
          break;
        }
      }
      const x0 = ANCHOR_STEPS[seg];
      const x1 = ANCHOR_STEPS[seg + 1];
      const frac = (step - x0) / (x1 - x0);
      out[step] = anchors[seg] + frac * (anchors[seg + 1] - anchors[seg]);
    }
  }
  return out;
}

export function selectOptimalSlot(trajectory, durationSlots, slackSlots) {
  let bestSlot = 0;
  let bestSum = Infinity;
  for (let delta = 0; delta <= slackSlots; delta += 1) {
    let sum = 0;
    for (let k = 0; k < durationSlots; k += 1) {
      sum += trajectory[delta + k];
    }
    if (sum < bestSum) {
      bestSum = sum;
      bestSlot = delta;
    }
  }
  return bestSlot;
}

export function windowMean(series, startSlot, durationSlots) {
  let sum = 0;
  for (let k = 0; k < durationSlots; k += 1) {
    sum += series[startSlot + k];
  }
  return sum / durationSlots;
}

export function buildSnippets(arrivalUtc, delayHours, presetKey) {
  const baseMs = Date.parse(arrivalUtc.replace("Z", ":00Z"));
  const startDate = new Date(baseMs + delayHours * 3600 * 1000);
  const mm = startDate.getUTCMinutes();
  const hh = startDate.getUTCHours();
  const day = startDate.getUTCDate();
  const mon = startDate.getUTCMonth() + 1;
  const yr = startDate.getUTCFullYear();

  const pad = (n) => String(n).padStart(2, "0");
  const cron = `${mm} ${hh} ${day} ${mon} *`;
  const isoStart = `${yr}-${pad(mon)}-${pad(day)}T${pad(hh)}:${pad(mm)}Z`;

  return {
    isoStart,
    cron: `${cron} /opt/workloads/run_${presetKey}.sh  # UTC`,
    schtasks: `schtasks /Create /SC ONCE /TN "carbon-advisor-${presetKey}" /TR "run_${presetKey}.bat" /ST ${pad(hh)}:${pad(mm)} /SD ${pad(mon)}/${pad(day)}/${yr}`,
    gha: `on:\n  schedule:\n    - cron: '${cron}'  # UTC`,
  };
}

export function evaluatePlaygroundScenario(scenario, durationHours, slackHours, powerWatts, presetKey = "custom") {
  const durationSlots = durationHours * 2;
  const slackSlots = slackHours * 2;
  const totalSteps = slackSlots + durationSlots;
  const actualCurve = scenario.actual_curve.slice(0, 56);

  const lgbmTraj = buildPiecewiseLinearTrajectory(scenario.lgbm_anchors, totalSteps);
  const baseTraj = buildPiecewiseLinearTrajectory(scenario.baseline_anchors, totalSteps);

  const immSlot = 0;
  const baseSlot = selectOptimalSlot(baseTraj, durationSlots, slackSlots);
  const lgbmSlot = selectOptimalSlot(lgbmTraj, durationSlots, slackSlots);
  const orcSlot = selectOptimalSlot(actualCurve, durationSlots, slackSlots);

  const immIntensity = windowMean(actualCurve, immSlot, durationSlots);
  const baseIntensity = windowMean(actualCurve, baseSlot, durationSlots);
  const lgbmIntensity = windowMean(actualCurve, lgbmSlot, durationSlots);
  const orcIntensity = windowMean(actualCurve, orcSlot, durationSlots);

  const co2ReductionPct = immIntensity > 0 ? ((immIntensity - lgbmIntensity) / immIntensity) * 100 : 0;
  const oracleMaxPct = immIntensity > 0 ? ((immIntensity - orcIntensity) / immIntensity) * 100 : 0;
  const oracleGap = immIntensity - orcIntensity;
  const captureRatioPct = oracleGap > 1e-6 ? ((immIntensity - lgbmIntensity) / oracleGap) * 100 : 100;

  const energyKwh = (powerWatts / 1000) * durationHours;
  const dailySavedGrams = (immIntensity - lgbmIntensity) * energyKwh;
  const annualSavedKg = (dailySavedGrams * 365) / 1000;
  // ~170 gCO2/km average European passenger petrol car
  const carKmAvoided = annualSavedKg / 0.17;

  return {
    durationHours,
    slackHours,
    durationSlots,
    slackSlots,
    totalSteps,
    actualCurve,
    lgbmTraj,
    baseTraj,
    slots: {
      immediate: immSlot,
      baseline: baseSlot,
      lightgbm: lgbmSlot,
      oracle: orcSlot,
    },
    delaysHours: {
      immediate: 0,
      baseline: baseSlot * 0.5,
      lightgbm: lgbmSlot * 0.5,
      oracle: orcSlot * 0.5,
    },
    realizedIntensity: {
      immediate: immIntensity,
      baseline: baseIntensity,
      lightgbm: lgbmIntensity,
      oracle: orcIntensity,
    },
    co2ReductionPct,
    oracleMaxPct,
    captureRatioPct,
    energyKwh,
    dailySavedGrams,
    annualSavedKg,
    carKmAvoided,
    snippets: buildSnippets(scenario.arrival_utc, lgbmSlot * 0.5, presetKey),
  };
}
