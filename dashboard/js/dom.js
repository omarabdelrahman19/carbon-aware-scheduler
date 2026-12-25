/**
 * Safe DOM & SVG creation utilities using createElement, createElementNS, textContent, and replaceChildren.
 */

export const SVG_NS = "http://www.w3.org/2000/svg";

export function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) {
      continue;
    }
    if (key === "className") {
      node.className = String(value);
    } else if (key === "textContent") {
      node.textContent = String(value);
    } else if (key.startsWith("on") && typeof value === "function") {
      node.addEventListener(key.slice(2).toLowerCase(), value);
    } else if (key === "dataset" && typeof value === "object") {
      for (const [dk, dv] of Object.entries(value)) {
        node.dataset[dk] = String(dv);
      }
    } else if (value === true) {
      node.setAttribute(key, "");
    } else {
      node.setAttribute(key, String(value));
    }
  }
  appendChildren(node, children);
  return node;
}

export function svgEl(tag, attrs = {}, ...children) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === null || value === undefined || value === false) {
      continue;
    }
    if (key === "textContent") {
      node.textContent = String(value);
    } else {
      node.setAttribute(key, String(value));
    }
  }
  appendChildren(node, children);
  return node;
}

function appendChildren(parent, children) {
  for (const child of children) {
    if (child === null || child === undefined || child === false) {
      continue;
    }
    if (Array.isArray(child)) {
      appendChildren(parent, child);
    } else if (child instanceof Node) {
      parent.appendChild(child);
    } else {
      parent.appendChild(document.createTextNode(String(child)));
    }
  }
}

export function clearNode(node) {
  node.replaceChildren();
}

export function formatUtcDateTime(isoStr) {
  if (!isoStr || typeof isoStr !== "string") {
    return "";
  }
  return isoStr.replace("T", " ").replace("Z", " UTC");
}

export function parseUtcHour(isoStr) {
  if (!isoStr || typeof isoStr !== "string") {
    return 12;
  }
  const tIdx = isoStr.indexOf("T");
  if (tIdx === -1) {
    return 12;
  }
  const hh = Number(isoStr.slice(tIdx + 1, tIdx + 3));
  const mm = Number(isoStr.slice(tIdx + 4, tIdx + 6));
  if (!Number.isFinite(hh) || !Number.isFinite(mm)) {
    return 12;
  }
  return hh + mm / 60;
}

function _buildDiagArrowSvg(cls) {
  const s = svgEl("svg", {
    class: cls,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": "2",
  });
  s.appendChild(svgEl("path", { d: "M6 18 L18 6 M9 6 L18 6 L18 15", "stroke-linecap": "square" }));
  return s;
}

function _buildCheckSvg() {
  const s = svgEl("svg", {
    class: "k-check-svg",
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": "2.4",
  });
  s.appendChild(
    svgEl("path", {
      class: "copy-check-path",
      d: "M5 13 L10 18 L19 7",
      "stroke-linecap": "square",
      "stroke-linejoin": "miter",
    })
  );
  return s;
}

/**
 * Kinetic Slot-Roll Ink-Wipe Button with italic serif flip, optional dual SVG arrow,
 * and optional SVG stroke-draw checkmark slot.
 */
export function kineticBtn(
  label,
  {
    italicLabel,
    showArrow = false,
    copiedCheck = false,
    active = false,
    className = "",
    title = null,
    ariaPressed = null,
    ariaLabel = null,
    role = null,
    ariaSelected = null,
    onClick,
  } = {}
) {
  const backText = italicLabel || label.toLowerCase();
  const children = [
    el(
      "span",
      { className: "k-slot" },
      el("span", { className: "k-face k-front", textContent: label }),
      el("em", { className: "k-face k-back", textContent: backText })
    ),
  ];

  if (copiedCheck) {
    children.push(
      el(
        "span",
        { className: "k-arrow-slot", "aria-hidden": "true" },
        _buildDiagArrowSvg("k-arrow k-arrow-out"),
        _buildCheckSvg()
      )
    );
  } else if (showArrow) {
    children.push(
      el(
        "span",
        { className: "k-arrow-slot", "aria-hidden": "true" },
        _buildDiagArrowSvg("k-arrow k-arrow-out"),
        _buildDiagArrowSvg("k-arrow k-arrow-in")
      )
    );
  }

  const cls = `k-btn ${copiedCheck ? "has-check" : ""} ${active ? "is-active" : ""} ${className}`.trim();
  const attrs = {
    type: "button",
    className: cls,
    title,
    "aria-label": ariaLabel,
    role,
    onClick,
  };
  if (ariaPressed !== null) {
    attrs["aria-pressed"] = ariaPressed ? "true" : "false";
  }
  if (ariaSelected !== null) {
    attrs["aria-selected"] = ariaSelected ? "true" : "false";
  }
  return el("button", attrs, ...children);
}

export function createSvgUnderlineIndicator(trackEl) {
  const bgSvg = svgEl("svg", {
    class: "ed-underline-svg",
    "aria-hidden": "true",
    preserveAspectRatio: "none",
  });
  const rect = svgEl("rect", {
    class: "ed-underline-rect",
    x: "0",
    y: "0",
    width: "64",
    height: "2",
  });
  bgSvg.appendChild(rect);
  trackEl.appendChild(bgSvg);
  return { bgSvg, rect };
}

/**
 * Edge-safe SVG-native floating telemetry callout group positioned strictly via SVG transform.
 */
export function createEdgeSafeCallout(svg, { width = 228, height = 40 } = {}) {
  const group = svgEl("g", { class: "svg-callout", visibility: "hidden" });
  const bgRect = svgEl("rect", {
    width: String(width),
    height: String(height),
    rx: "2",
    fill: "var(--bg-surface)",
    stroke: "var(--rule-strong)",
    "stroke-width": "1",
  });
  const accentRect = svgEl("rect", {
    x: "0",
    y: "0",
    width: "2.5",
    height: String(height),
    fill: "var(--accent-ink)",
  });
  const primaryText = svgEl("text", {
    class: "svg-callout-primary",
    x: "10",
    y: "16",
    fill: "var(--ink-primary)",
    "font-size": "10",
    "font-weight": "700",
    "font-family": "monospace",
  });
  const secondaryText = svgEl("text", {
    class: "svg-callout-secondary",
    x: "10",
    y: "31",
    fill: "var(--ink-secondary)",
    "font-size": "9.5",
    "font-family": "monospace",
  });
  group.appendChild(bgRect);
  group.appendChild(accentRect);
  group.appendChild(primaryText);
  group.appendChild(secondaryText);
  svg.appendChild(group);
  return { group, bgRect, accentRect, primaryText, secondaryText, width, height };
}

export function positionEdgeSafeCallout(
  callout,
  anchorX,
  anchorY,
  { minX = 0, maxX = 800, minY = 0, maxY = 260, gap = 12 } = {}
) {
  const fitsRight = anchorX + gap + callout.width <= maxX;
  const rawX = fitsRight ? anchorX + gap : anchorX - callout.width - gap;
  const clampedX = Math.max(minX, Math.min(maxX - callout.width, rawX));
  const rawY = anchorY - callout.height / 2;
  const clampedY = Math.max(minY, Math.min(maxY - callout.height, rawY));
  callout.group.setAttribute("transform", `translate(${clampedX.toFixed(1)}, ${clampedY.toFixed(1)})`);
  callout.group.setAttribute("visibility", "visible");
}

function _tok(cls, text) {
  return el("span", { className: cls, textContent: text });
}

/**
 * Safely render syntax-tinted code tokens using DOM span nodes (zero HTML string parsing).
 */
export function renderTokenizedCode(preEl, tabKey, rawCode) {
  clearNode(preEl);
  const lines = String(rawCode || "").split("\n");

  lines.forEach((line, lineIdx) => {
    if (lineIdx > 0) {
      preEl.appendChild(document.createTextNode("\n"));
    }

    if (tabKey === "cron") {
      const commentIdx = line.indexOf("#");
      const mainPart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
      const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";
      const match = mainPart.match(/^(\S+\s+\S+\s+\S+\s+\S+\s+\S+)(\s+)(.*)$/);
      if (match) {
        preEl.appendChild(_tok("tok-num", match[1]));
        preEl.appendChild(document.createTextNode(match[2]));
        preEl.appendChild(_tok("tok-cmd", match[3]));
      } else {
        preEl.appendChild(document.createTextNode(mainPart));
      }
      if (commentPart) {
        preEl.appendChild(_tok("tok-comment", commentPart));
      }
      return;
    }

    if (tabKey === "schtasks") {
      const tokens = line.split(/(\s+)/);
      for (const tok of tokens) {
        if (!tok || /^\s+$/.test(tok)) {
          preEl.appendChild(document.createTextNode(tok));
        } else if (tok === "schtasks") {
          preEl.appendChild(_tok("tok-kw", tok));
        } else if (tok.startsWith("/")) {
          preEl.appendChild(_tok("tok-flag", tok));
        } else if (tok.startsWith('"') && tok.endsWith('"')) {
          preEl.appendChild(_tok("tok-str", tok));
        } else if (/^[\d/:]+$/.test(tok)) {
          preEl.appendChild(_tok("tok-num", tok));
        } else {
          preEl.appendChild(_tok("tok-cmd", tok));
        }
      }
      return;
    }

    if (tabKey === "gha") {
      const commentIdx = line.indexOf("#");
      const mainPart = commentIdx >= 0 ? line.slice(0, commentIdx) : line;
      const commentPart = commentIdx >= 0 ? line.slice(commentIdx) : "";
      const keyMatch = mainPart.match(/^(\s*)(-\s+)?([a-zA-Z_]+:)(.*)$/);
      if (keyMatch) {
        if (keyMatch[1]) {
          preEl.appendChild(document.createTextNode(keyMatch[1]));
        }
        if (keyMatch[2]) {
          preEl.appendChild(_tok("tok-punct", keyMatch[2]));
        }
        preEl.appendChild(_tok("tok-kw", keyMatch[3]));
        const rest = keyMatch[4];
        const sqMatch = rest.match(/^(\s*)('[^']*')(.*)$/);
        if (sqMatch) {
          preEl.appendChild(document.createTextNode(sqMatch[1]));
          preEl.appendChild(_tok("tok-str", sqMatch[2]));
          if (sqMatch[3]) {
            preEl.appendChild(document.createTextNode(sqMatch[3]));
          }
        } else {
          preEl.appendChild(document.createTextNode(rest));
        }
      } else {
        preEl.appendChild(document.createTextNode(mainPart));
      }
      if (commentPart) {
        preEl.appendChild(_tok("tok-comment", commentPart));
      }
      return;
    }

    preEl.appendChild(document.createTextNode(line));
  });
}

export async function copyTextSafe(text) {
  if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fallback below
    }
  }
  const textarea = el("textarea", { readonly: true, value: text });
  textarea.value = text;
  textarea.className = "sr-copy-fallback";
  document.body.appendChild(textarea);
  textarea.select();
  let ok = false;
  try {
    ok = document.execCommand("copy");
  } catch {
    ok = false;
  }
  textarea.remove();
  return ok;
}
