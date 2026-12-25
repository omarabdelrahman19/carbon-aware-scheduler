/**
 * Upright Semicircular Arch Canvas Engine.
 * Displays local single-hue photographs 100% upright & level at all times inside an upper
 * half-dome arch, with directional optical shutter wipe, crossfade, lens-breath zoom,
 * level pointer parallax, 35mm film grain, and live time-of-day exposure coupling.
 */

import { SpringValue, clamp, hslCss, lerp, lerpAngle, prefersReducedMotion } from "./spring.js";

const SEASON_ORDER = ["Q1_Winter", "Q2_Spring", "Q3_Summer", "Q4_Autumn"];

const SEASON_THEMES = {
  Q1_Winter: {
    src: "./assets/seasons/winter.jpeg",
    hue: 208,
    sat: 34,
    tintAlpha: 0.14,
    windSpeed: 1.5,
    windSlant: 0.04,
    mistAlpha: 0.03,
    glintAlpha: 0.06,
    squallAlpha: 0.04,
  },
  Q2_Spring: {
    src: "./assets/seasons/spring.jpeg",
    hue: 152,
    sat: 30,
    tintAlpha: 0.13,
    windSpeed: 0.9,
    windSlant: 0.02,
    mistAlpha: 0.14,
    glintAlpha: 0.08,
    squallAlpha: 0.02,
  },
  Q3_Summer: {
    src: "./assets/seasons/summer.jpeg",
    hue: 30,
    sat: 38,
    tintAlpha: 0.14,
    windSpeed: 0.65,
    windSlant: 0.01,
    mistAlpha: 0.03,
    glintAlpha: 0.2,
    squallAlpha: 0.02,
  },
  Q4_Autumn: {
    src: "./assets/seasons/autumn.jpeg",
    hue: 14,
    sat: 36,
    tintAlpha: 0.16,
    windSpeed: 1.35,
    windSlant: 0.05,
    mistAlpha: 0.06,
    glintAlpha: 0.06,
    squallAlpha: 0.14,
  },
};

export class SeasonalCanvasEngine {
  constructor(canvas, heroElement) {
    this.canvas = canvas;
    this.heroElement = heroElement;
    this.ctx = canvas.getContext("2d");
    this.width = 0;
    this.height = 0;
    this.dpr = 1;
    this.rafId = 0;
    this.lastTime = 0;
    this.simTime = 0;

    this.activeSeason = "Q2_Spring";
    this.outgoingSeason = "Q2_Spring";
    this.transitionProgress = 1;
    this.wipeDirection = 1;
    this.isTransitioning = false;

    const init = SEASON_THEMES[this.activeSeason];
    this.curHue = init.hue;
    this.curSat = init.sat;
    this.curWindSpeed = init.windSpeed;
    this.curWindSlant = init.windSlant;
    this.curMist = init.mistAlpha;
    this.curGlint = init.glintAlpha;
    this.curSquall = init.squallAlpha;

    // Preload local upright seasonal photographs
    this.images = {};
    for (const [key, cfg] of Object.entries(SEASON_THEMES)) {
      const img = new Image();
      const entry = { img, loaded: false, failed: false };
      img.addEventListener("load", () => {
        entry.loaded = true;
        if (prefersReducedMotion()) {
          this.drawFrame(0.016);
        }
      });
      img.addEventListener("error", () => {
        entry.failed = true;
      });
      img.src = cfg.src;
      this.images[key] = entry;
    }

    this.grainPattern = this._buildGrainPattern();
    this.streaks = this._createStreaks(34);

    // Damped level pointer parallax & telemetry coupling springs
    this.parallaxX = new SpringValue(0, { stiffness: 85, damping: 18 });
    this.parallaxY = new SpringValue(0, { stiffness: 85, damping: 18 });
    this.utcHourSpring = new SpringValue(12.0, { stiffness: 120, damping: 20 });
    this.intensitySpring = new SpringValue(120.0, { stiffness: 120, damping: 20 });

    // Lens-breath zoom spring (settles cleanly 1.045 -> 1.00)
    this.lensZoomSpring = new SpringValue(1.0, { stiffness: 115, damping: 18, mass: 1 });

    this._onResize = () => this.resize();
    this._onVisibility = () => {
      if (document.hidden) {
        this.stop();
      } else if (!prefersReducedMotion()) {
        this.start();
      }
    };

    window.addEventListener("resize", this._onResize);
    document.addEventListener("visibilitychange", this._onVisibility);
    if (this.heroElement) {
      this.heroElement.addEventListener("pointermove", (ev) => {
        const rect = this.heroElement.getBoundingClientRect();
        const nx = ((ev.clientX - rect.left) / Math.max(1, rect.width) - 0.5) * 2;
        const ny = ((ev.clientY - rect.top) / Math.max(1, rect.height) - 0.5) * 2;
        this.parallaxX.setTarget(nx * 14);
        this.parallaxY.setTarget(ny * 7);
      });
      this.heroElement.addEventListener("pointerleave", () => {
        this.parallaxX.setTarget(0);
        this.parallaxY.setTarget(0);
      });
    }
    this.resize();
  }

  _buildGrainPattern() {
    const tile = document.createElement("canvas");
    tile.width = 128;
    tile.height = 128;
    const tCtx = tile.getContext("2d");
    if (!tCtx) {
      return null;
    }
    const imgData = tCtx.createImageData(128, 128);
    const data = imgData.data;
    for (let i = 0; i < data.length; i += 4) {
      const v = Math.floor(Math.random() * 255);
      data[i] = v;
      data[i + 1] = v;
      data[i + 2] = v;
      data[i + 3] = 14;
    }
    tCtx.putImageData(imgData, 0, 0);
    return this.ctx ? this.ctx.createPattern(tile, "repeat") : null;
  }

  _createStreaks(count) {
    const out = [];
    for (let i = 0; i < count; i += 1) {
      out.push({
        x: Math.random(),
        y: 0.12 + Math.random() * 0.78,
        len: 0.03 + Math.random() * 0.055,
        speedMul: 0.65 + Math.random() * 0.75,
        alpha: 0.05 + Math.random() * 0.11,
      });
    }
    return out;
  }

  setSeason(seasonKey, explicitDirection = null) {
    if (!SEASON_THEMES[seasonKey] || seasonKey === this.activeSeason) {
      return;
    }
    if (explicitDirection === 1 || explicitDirection === -1) {
      this.wipeDirection = explicitDirection;
    } else {
      const oldIdx = SEASON_ORDER.indexOf(this.activeSeason);
      const newIdx = SEASON_ORDER.indexOf(seasonKey);
      const diff = (newIdx - oldIdx + 4) % 4;
      this.wipeDirection = diff === 3 ? -1 : 1;
    }

    this.outgoingSeason = this.activeSeason;
    this.activeSeason = seasonKey;

    if (prefersReducedMotion()) {
      const t = SEASON_THEMES[seasonKey];
      this.curHue = t.hue;
      this.curSat = t.sat;
      this.curWindSpeed = t.windSpeed;
      this.curWindSlant = t.windSlant;
      this.curMist = t.mistAlpha;
      this.curGlint = t.glintAlpha;
      this.curSquall = t.squallAlpha;
      this.transitionProgress = 1;
      this.isTransitioning = false;
      this.lensZoomSpring.snap(1.0);
      this.drawFrame(0.016);
      return;
    }

    this.transitionProgress = 0;
    this.isTransitioning = true;
    this.lensZoomSpring.snap(1.045);
    this.lensZoomSpring.setTarget(1.0);
  }

  setTelemetryState({ utcHour, intensityGco2 }) {
    if (typeof utcHour === "number" && Number.isFinite(utcHour)) {
      this.utcHourSpring.setTarget(clamp(utcHour, 0, 24));
    }
    if (typeof intensityGco2 === "number" && Number.isFinite(intensityGco2)) {
      this.intensitySpring.setTarget(clamp(intensityGco2, 10, 450));
    }
    if (prefersReducedMotion()) {
      this.drawFrame(0.016);
    }
  }

  resize() {
    if (!this.canvas) {
      return;
    }
    const rect = (this.canvas.parentElement || this.canvas).getBoundingClientRect();
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(1, rect.width || 640);
    this.height = Math.max(1, rect.height || 320);
    this.canvas.width = Math.max(1, Math.floor(this.width * this.dpr));
    this.canvas.height = Math.max(1, Math.floor(this.height * this.dpr));
    if (prefersReducedMotion()) {
      this.drawFrame(0.016);
    }
  }

  start() {
    if (this.rafId || document.hidden) {
      return;
    }
    if (prefersReducedMotion()) {
      this.drawFrame(0.016);
      return;
    }
    this.lastTime = performance.now();
    const tick = (now) => {
      const dt = clamp((now - this.lastTime) / 1000, 0.001, 0.04);
      this.lastTime = now;
      this.drawFrame(dt);
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  }

  stop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
  }

  _drawFallbackHorizon(ctx, seasonKey, zoom, offsetX, offsetY, alpha) {
    const theme = SEASON_THEMES[seasonKey];
    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(this.width / 2 + offsetX, this.height / 2 + offsetY);
    ctx.scale(zoom, zoom);
    ctx.translate(-this.width / 2, -this.height / 2);

    const grad = ctx.createLinearGradient(0, 0, 0, this.height);
    grad.addColorStop(0, hslCss(theme.hue, theme.sat, 13, 1));
    grad.addColorStop(0.66, hslCss(theme.hue, theme.sat + 6, 28, 1));
    grad.addColorStop(1, hslCss(theme.hue, theme.sat, 8, 1));
    ctx.fillStyle = grad;
    ctx.fillRect(-20, -20, this.width + 40, this.height + 40);
    ctx.restore();
  }

  _drawUprightCoverPhoto(ctx, seasonKey, zoom, offsetX, offsetY, alpha) {
    const entry = this.images[seasonKey];
    if (!entry || !entry.loaded || !entry.img.naturalWidth) {
      this._drawFallbackHorizon(ctx, seasonKey, zoom, offsetX, offsetY, alpha);
      return;
    }
    const img = entry.img;
    const iw = img.naturalWidth;
    const ih = img.naturalHeight;
    const scaleCover = Math.max(this.width / iw, this.height / ih);
    const drawW = iw * scaleCover;
    const drawH = ih * scaleCover;

    ctx.save();
    ctx.globalAlpha = alpha;
    ctx.translate(this.width / 2 + offsetX, this.height / 2 + offsetY);
    ctx.scale(zoom, zoom);
    ctx.drawImage(img, -drawW / 2, -drawH / 2, drawW, drawH);
    ctx.restore();
  }

  drawFrame(dt) {
    if (!this.ctx || !this.width || !this.height) {
      return;
    }
    const ctx = this.ctx;
    const target = SEASON_THEMES[this.activeSeason];

    const blend = 1 - Math.exp(-dt * 4.5);
    this.curHue = lerpAngle(this.curHue, target.hue, blend);
    this.curSat = lerp(this.curSat, target.sat, blend);
    this.curWindSpeed = lerp(this.curWindSpeed, target.windSpeed, blend);
    this.curWindSlant = lerp(this.curWindSlant, target.windSlant, blend);
    this.curMist = lerp(this.curMist, target.mistAlpha, blend);
    this.curGlint = lerp(this.curGlint, target.glintAlpha, blend);
    this.curSquall = lerp(this.curSquall, target.squallAlpha, blend);

    this.parallaxX.step(dt);
    this.parallaxY.step(dt);
    this.utcHourSpring.step(dt);
    this.intensitySpring.step(dt);
    this.lensZoomSpring.step(dt);

    if (this.isTransitioning) {
      this.transitionProgress = Math.min(1, this.transitionProgress + dt / 0.75);
      if (this.transitionProgress >= 1 && this.lensZoomSpring.settled) {
        this.isTransitioning = false;
      }
    }

    const utcHour = this.utcHourSpring.value;
    const intensity = this.intensitySpring.value;
    const cleanliness = clamp((280 - intensity) / 240, 0.2, 1.35);
    this.simTime += dt * this.curWindSpeed * (0.65 + cleanliness * 0.65);

    const px = -this.parallaxX.value;
    const py = -this.parallaxY.value;

    ctx.save();
    ctx.scale(this.dpr, this.dpr);
    ctx.clearRect(0, 0, this.width, this.height);

    // Clip strictly to the upper semicircular architectural dome (horizon 100% level)
    const archCx = this.width / 2;
    const archCy = this.height;
    const archRadius = Math.min(this.width / 2, this.height);
    ctx.beginPath();
    ctx.arc(archCx, archCy, archRadius, Math.PI, 0, false);
    ctx.closePath();
    ctx.clip();

    const baseZoom = 1.035;
    if (this.isTransitioning && this.transitionProgress < 1) {
      const p = this.transitionProgress;
      const eased = 1 - Math.pow(1 - p, 3);
      const dir = this.wipeDirection;

      // Outgoing upright landscape gently settles & fades
      this._drawUprightCoverPhoto(
        ctx,
        this.outgoingSeason,
        baseZoom + 0.015 * eased,
        px - dir * 16 * eased,
        py,
        1 - 0.35 * eased
      );

      // Directional Optical Shutter Wipe (strictly upright, zero rotation)
      const bladeX = dir === 1 ? this.width * eased : this.width * (1 - eased);
      const inZoom = baseZoom * this.lensZoomSpring.value;
      const inShiftX = px + dir * 16 * (1 - eased);

      ctx.save();
      ctx.beginPath();
      if (dir === 1) {
        ctx.rect(0, 0, bladeX, this.height);
      } else {
        ctx.rect(bladeX, 0, this.width - bladeX, this.height);
      }
      ctx.clip();
      this._drawUprightCoverPhoto(ctx, this.activeSeason, inZoom, inShiftX, py, 1);
      ctx.restore();

      // Silky full-frame crossfade veil across transition tail
      this._drawUprightCoverPhoto(
        ctx,
        this.activeSeason,
        inZoom,
        inShiftX,
        py,
        Math.pow(eased, 1.8) * 0.45
      );

      // Crisp 1px optical shutter edge hairline
      const edgeAlpha = Math.sin(Math.PI * p) * 0.45;
      if (edgeAlpha > 0.02) {
        ctx.beginPath();
        ctx.moveTo(bladeX, 0);
        ctx.lineTo(bladeX, this.height);
        ctx.strokeStyle = hslCss(this.curHue, 24, 88, edgeAlpha);
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    } else {
      const breathZoom = baseZoom * this.lensZoomSpring.value + 0.008 * Math.sin(this.simTime * 0.3);
      this._drawUprightCoverPhoto(ctx, this.activeSeason, breathZoom, px, py, 1);
    }

    // Live Time-of-Day Exposure Coupling from Chapter 02
    const dayPhase = Math.max(0, Math.sin(((utcHour - 5.5) / 15) * Math.PI));
    const isDay = utcHour >= 5.5 && utcHour <= 20.5;
    const nightDarken = isDay ? (1 - dayPhase) * 0.22 : 0.38;

    if (nightDarken > 0.02) {
      ctx.fillStyle = hslCss(this.curHue, this.curSat, 6, nightDarken);
      ctx.fillRect(0, 0, this.width, this.height);
    }

    // Single-hue tonal wash
    ctx.fillStyle = hslCss(this.curHue, this.curSat, 18, target.tintAlpha);
    ctx.fillRect(0, 0, this.width, this.height);

    // Subtle Solar Glint Arc synced with UTC hour
    const arcT = isDay ? (utcHour - 5.5) / 15.0 : 0.5;
    const sunX = this.width * (0.18 + clamp(arcT, 0, 1) * 0.64);
    const sunY = this.height * (0.58 - Math.sin(clamp(arcT, 0, 1) * Math.PI) * 0.32);
    const glintStrength =
      this.curGlint * (isDay ? 0.5 + 0.6 * dayPhase : 0.2) * (0.65 + 0.35 * cleanliness);

    if (glintStrength > 0.02) {
      const glintGrad = ctx.createRadialGradient(sunX, sunY, 6, sunX, sunY, this.width * 0.42);
      glintGrad.addColorStop(0, hslCss(this.curHue, this.curSat + 18, 74, glintStrength));
      glintGrad.addColorStop(1, hslCss(this.curHue, this.curSat, 20, 0));
      ctx.fillStyle = glintGrad;
      ctx.fillRect(0, 0, this.width, this.height);
    }

    // Spring Mist / Autumn Squall Atmosphere
    if (this.curMist > 0.04) {
      const mistShift = Math.sin(this.simTime * 0.35) * 12;
      const mistGrad = ctx.createLinearGradient(0, this.height * 0.5 + mistShift, 0, this.height * 0.92);
      mistGrad.addColorStop(0, hslCss(this.curHue, this.curSat, 72, 0));
      mistGrad.addColorStop(0.5, hslCss(this.curHue, this.curSat, 72, this.curMist));
      mistGrad.addColorStop(1, hslCss(this.curHue, this.curSat, 72, 0));
      ctx.fillStyle = mistGrad;
      ctx.fillRect(0, 0, this.width, this.height);
    }

    if (this.curSquall > 0.04) {
      const squallX = ((this.simTime * 0.028) % 1) * this.width;
      const squallGrad = ctx.createLinearGradient(squallX - 200, 0, squallX + 200, this.height * 0.8);
      squallGrad.addColorStop(0, hslCss(this.curHue, this.curSat, 12, 0));
      squallGrad.addColorStop(0.5, hslCss(this.curHue, this.curSat, 12, this.curSquall));
      squallGrad.addColorStop(1, hslCss(this.curHue, this.curSat, 12, 0));
      ctx.fillStyle = squallGrad;
      ctx.fillRect(0, 0, this.width, this.height);
    }

    // Subtle level laminar wind streaks
    for (const st of this.streaks) {
      st.x =
        (st.x + dt * 0.04 * st.speedMul * this.curWindSpeed * (0.65 + 0.4 * cleanliness)) % 1.15;
      const sx = (st.x - 0.08) * this.width;
      const sy = st.y * this.height;
      const slen = st.len * this.width * (0.5 + this.curWindSpeed * 0.4);
      const dy = slen * this.curWindSlant * 0.14;

      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(sx + slen, sy + dy);
      ctx.strokeStyle = hslCss(this.curHue, this.curSat + 8, 82, st.alpha);
      ctx.lineWidth = 1;
      ctx.stroke();
    }

    // 35mm Monochrome Editorial Film Grain
    if (this.grainPattern) {
      ctx.fillStyle = this.grainPattern;
      ctx.fillRect(0, 0, this.width, this.height);
    }

    ctx.restore();
  }
}
