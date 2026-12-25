/**
 * Damped harmonic spring physics integrator, HSL interpolation, SVG path builders, and SpringCrosshair.
 */

export function prefersReducedMotion() {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

export function lerp(a, b, t) {
  return a + (b - a) * t;
}

export function clamp(val, min, max) {
  return Math.max(min, Math.min(max, val));
}

export function lerpAngle(degA, degB, t) {
  const diff = ((((degB - degA) % 360) + 540) % 360) - 180;
  return (degA + diff * t + 360) % 360;
}

export function hslCss(h, s, l, alpha = 1) {
  return `hsla(${h.toFixed(1)}, ${s.toFixed(1)}%, ${l.toFixed(1)}%, ${alpha})`;
}

export class SpringValue {
  constructor(initial = 0, { stiffness = 240, damping = 24, mass = 1 } = {}) {
    this.value = initial;
    this.target = initial;
    this.velocity = 0;
    this.stiffness = stiffness;
    this.damping = damping;
    this.mass = mass;
    this.settled = true;
  }

  setTarget(nextTarget) {
    if (prefersReducedMotion()) {
      this.value = nextTarget;
      this.target = nextTarget;
      this.velocity = 0;
      this.settled = true;
      return;
    }
    if (Math.abs(nextTarget - this.target) > 1e-6 || !this.settled) {
      this.target = nextTarget;
      this.settled = false;
    }
  }

  snap(val) {
    this.value = val;
    this.target = val;
    this.velocity = 0;
    this.settled = true;
  }

  step(dtSeconds) {
    if (this.settled) {
      return false;
    }
    const dt = Math.min(dtSeconds, 0.032);
    const displacement = this.value - this.target;
    const springForce = -this.stiffness * displacement;
    const dampingForce = -this.damping * this.velocity;
    const accel = (springForce + dampingForce) / this.mass;
    this.velocity += accel * dt;
    this.value += this.velocity * dt;

    if (Math.abs(this.value - this.target) < 0.0005 && Math.abs(this.velocity) < 0.002) {
      this.value = this.target;
      this.velocity = 0;
      this.settled = true;
    }
    return true;
  }
}

export class SpringVector {
  constructor(initialArray, opts = {}) {
    this.springs = initialArray.map((v) => new SpringValue(v, opts));
  }

  setTargets(nextArray) {
    if (nextArray.length !== this.springs.length) {
      this.springs = nextArray.map(
        (v, idx) =>
          this.springs[idx] ??
          new SpringValue(v, { stiffness: 210, damping: 24, mass: 1 })
      );
    }
    for (let i = 0; i < nextArray.length; i += 1) {
      this.springs[i].setTarget(nextArray[i]);
    }
  }

  step(dtSeconds) {
    let active = false;
    for (const s of this.springs) {
      if (s.step(dtSeconds)) {
        active = true;
      }
    }
    return active;
  }

  values() {
    return this.springs.map((s) => s.value);
  }
}

/**
 * Reusable spring-damped SVG crosshair & callout tracker for velvety weighted pointer tracking.
 */
export class SpringCrosshair {
  constructor({ stiffness = 320, damping = 28 } = {}) {
    this.x = new SpringValue(0, { stiffness, damping, mass: 1 });
    this.y = new SpringValue(0, { stiffness, damping, mass: 1 });
    this.rafId = 0;
    this.lastTime = 0;
    this.visible = false;
  }

  moveTo(targetX, targetY, onFrame) {
    if (!this.visible || prefersReducedMotion()) {
      this.visible = true;
      this.x.snap(targetX);
      this.y.snap(targetY);
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      onFrame(this.x.value, this.y.value);
      return;
    }

    this.x.setTarget(targetX);
    this.y.setTarget(targetY);
    this._onFrame = onFrame;

    if (!this.rafId) {
      this.lastTime = performance.now();
      const tick = (now) => {
        const dt = Math.min((now - this.lastTime) / 1000, 0.032);
        this.lastTime = now;
        const m1 = this.x.step(dt);
        const m2 = this.y.step(dt);
        if (this.visible && typeof this._onFrame === "function") {
          this._onFrame(this.x.value, this.y.value);
        }
        if ((m1 || m2) && this.visible) {
          this.rafId = requestAnimationFrame(tick);
        } else {
          this.rafId = 0;
        }
      };
      this.rafId = requestAnimationFrame(tick);
    }
  }

  hide(onHide) {
    this.visible = false;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    if (typeof onHide === "function") {
      onHide();
    }
  }
}

export class OdometerDisplay {
  constructor(element, { decimals = 2, suffix = "", prefix = "" } = {}) {
    this.element = element;
    this.decimals = decimals;
    this.suffix = suffix;
    this.prefix = prefix;
    this.spring = new SpringValue(0, { stiffness: 170, damping: 22, mass: 1 });
    this.rafId = 0;
    this.lastTime = 0;
  }

  setValue(nextVal, { snap = false } = {}) {
    if (snap || prefersReducedMotion()) {
      this.spring.snap(nextVal);
      this.render();
      return;
    }
    this.spring.setTarget(nextVal);
    if (!this.rafId) {
      this.lastTime = performance.now();
      const tick = (now) => {
        const dt = (now - this.lastTime) / 1000;
        this.lastTime = now;
        const moving = this.spring.step(dt);
        this.render();
        if (moving) {
          this.rafId = requestAnimationFrame(tick);
        } else {
          this.rafId = 0;
        }
      };
      this.rafId = requestAnimationFrame(tick);
    }
  }

  render() {
    this.element.textContent = `${this.prefix}${this.spring.value.toFixed(this.decimals)}${this.suffix}`;
  }
}

export function syncSvgUnderlineRect(trackEl, bgSvg, rectEl, targetBtn, springX, springW, { snap = false } = {}) {
  if (!trackEl || !bgSvg || !rectEl || !targetBtn) {
    return false;
  }
  const tw = Math.max(1, trackEl.clientWidth);
  bgSvg.setAttribute("viewBox", `0 0 ${tw} 2`);
  rectEl.setAttribute("y", "0");
  rectEl.setAttribute("height", "2");

  const targetX = targetBtn.offsetLeft + 8;
  const targetW = Math.max(12, targetBtn.offsetWidth - 16);
  if (snap || prefersReducedMotion()) {
    springX.snap(targetX);
    springW.snap(targetW);
    rectEl.setAttribute("x", springX.value.toFixed(2));
    rectEl.setAttribute("width", targetW.toFixed(2));
    return false;
  }
  springX.setTarget(targetX);
  springW.setTarget(targetW);
  return true;
}

export function buildLinearSvgPath(points) {
  if (!points.length) {
    return "";
  }
  return points
    .map((pt, idx) => `${idx === 0 ? "M" : "L"}${pt[0].toFixed(2)},${pt[1].toFixed(2)}`)
    .join(" ");
}

export function buildSmoothSvgPath(points) {
  if (points.length < 2) {
    return buildLinearSvgPath(points);
  }
  let d = `M${points[0][0].toFixed(2)},${points[0][1].toFixed(2)}`;
  for (let i = 0; i < points.length - 1; i += 1) {
    const p0 = points[Math.max(0, i - 1)];
    const p1 = points[i];
    const p2 = points[i + 1];
    const p3 = points[Math.min(points.length - 1, i + 2)];
    const cp1x = p1[0] + (p2[0] - p0[0]) / 6;
    const cp1y = p1[1] + (p2[1] - p0[1]) / 6;
    const cp2x = p2[0] - (p3[0] - p1[0]) / 6;
    const cp2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${cp1x.toFixed(2)},${cp1y.toFixed(2)} ${cp2x.toFixed(2)},${cp2y.toFixed(2)} ${p2[0].toFixed(2)},${p2[1].toFixed(2)}`;
  }
  return d;
}

export function buildAreaSvgPath(points, baselineY) {
  if (!points.length) {
    return "";
  }
  const line = buildSmoothSvgPath(points);
  const last = points[points.length - 1];
  const first = points[0];
  return `${line} L${last[0].toFixed(2)},${baselineY.toFixed(2)} L${first[0].toFixed(2)},${baselineY.toFixed(2)} Z`;
}

export function buildBandSvgPath(upperPts, lowerPts) {
  if (!upperPts.length || upperPts.length !== lowerPts.length) {
    return "";
  }
  const topPath = buildLinearSvgPath(upperPts);
  const revLower = [...lowerPts]
    .reverse()
    .map((pt) => `L${pt[0].toFixed(2)},${pt[1].toFixed(2)}`)
    .join(" ");
  return `${topPath} ${revLower} Z`;
}
