// Interactive view of feature effects (bamboo_forest.inspection).
//
// Self-contained: no library, no network. `renderEffects(host, data)` draws
// into a shadow root of `host` from the payload built by
// `bamboo_forest._widget` (numeric arrays are base64 little-endian float32,
// NaN where a value is missing). Everything is drawn as SVG strings.

// biome-ignore lint/correctness/noUnusedVariables: called by the page embedding this script
function renderEffects(host, data) {
  const COLORS = {
    light: {
      surface: "#ffffff",
      panel: "#fafafa",
      text: "#191919",
      muted: "#666666",
      grid: "#e6e6e6",
      axis: "#9e9e9e",
      ice: "#9e9e9e",
      band: "rgba(144, 202, 249, 0.55)",
      pd: "#1565c0",
      ale: "#d81b60",
      cond: "#ef6c00",
      target: "#191919",
      hist: "#bdbdbd",
      accent: "#1565c0",
    },
    dark: {
      surface: "#1e1e1e",
      panel: "#252526",
      text: "#efefef",
      muted: "#9c9c9c",
      grid: "#383838",
      axis: "#6b6b6b",
      ice: "#8a8a8a",
      band: "rgba(79, 149, 234, 0.28)",
      pd: "#4f95ea",
      ale: "#ec5f95",
      cond: "#e67a2c",
      target: "#e0e0e0",
      hist: "#5a5a5a",
      accent: "#4f95ea",
    },
  };
  const MAX_PANELS = 48;
  const MAX_LABEL = 14;

  // ---- data -------------------------------------------------------------
  function decode(s) {
    if (s === null || s === undefined) return null;
    const bin = atob(s);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    return new Float32Array(bytes.buffer);
  }
  const meta = data.meta;
  const k = meta.outputs.length;
  const features = data.features.map((f, index) => {
    const out = f.outputs.map((o) => ({
      pd: decode(o.pd),
      ale: decode(o.ale),
      lo: decode(o.lo),
      hi: decode(o.hi),
      clo: decode(o.clo),
      chi: decode(o.chi),
      mp: decode(o.mp),
      mt: decode(o.mt),
      ice: decode(o.ice),
      missing: o.missing,
      importance: o.importance,
      range: o.range,
      spread: o.spread,
    }));
    return {
      index,
      name: f.name,
      lower: f.name.toLowerCase(),
      kind: f.kind,
      grid: decode(f.grid),
      labels: f.labels,
      counts: decode(f.counts),
      hist: f.hist ? { edges: decode(f.hist.edges), counts: decode(f.hist.counts) } : null,
      missingCount: f.missing_count,
      missingShare: f.missing_share,
      out,
    };
  });

  // ---- state ------------------------------------------------------------
  const init = data.options;
  const state = {
    query: "",
    sort: "importance",
    selected: new Set(init.selected),
    output: init.output, // an index or "all"
    show: { ice: true, band: true, pd: true, ale: true, cond: true, target: meta.has_target },
    centered: init.centered,
    shared: true,
    nIce: Math.min(init.n_ice, meta.n_ice),
    cols: "auto",
    dark: detectDark(),
  };

  function detectDark() {
    // Documentation themes (pydata-sphinx-theme, Furo...) mark <html>.
    const page = document.documentElement.getAttribute("data-theme");
    if (page === "dark" || page === "light") return page === "dark";
    const b = document.body;
    if (b) {
      const jp = b.getAttribute("data-jp-theme-light");
      if (jp === "false") return true;
      if (jp === "true") return false;
      if (b.classList.contains("vscode-dark") || b.classList.contains("vscode-high-contrast")) {
        return true;
      }
      if (b.classList.contains("vscode-light")) return false;
    }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ?? false;
  }

  function outputs() {
    return state.output === "all" ? meta.all_outputs : [state.output];
  }
  function single() {
    return state.output !== "all";
  }
  function score(f, key) {
    return outputs().reduce((s, o) => s + f.out[o][key], 0);
  }

  // ---- formatting and scales --------------------------------------------
  function fmt(v) {
    if (v === null || v === undefined || Number.isNaN(v)) return "–";
    const a = Math.abs(v);
    if (a < 1e-12) return "0"; // rounding noise of float sums
    if (a >= 1e6 || a < 1e-3) return v.toExponential(2);
    return Number(v.toPrecision(4)).toString();
  }
  function shortLabel(s) {
    if (s.length <= MAX_LABEL) return s;
    const head = Math.floor((MAX_LABEL - 1) / 2);
    return `${s.slice(0, head)}…${s.slice(s.length - (MAX_LABEL - 1 - head))}`;
  }
  function esc(s) {
    return String(s).replace(
      /[&<>"']/g,
      (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
    );
  }
  function niceTicks(lo, hi, count) {
    if (!(hi > lo)) return [lo];
    const raw = (hi - lo) / count;
    const p = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) ?? 10 * p;
    const out = [];
    for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
      out.push(Math.abs(t) < step * 1e-9 ? 0 : t);
    }
    return out;
  }
  function extent(values, into) {
    for (const v of values) {
      if (v !== null && Number.isFinite(v)) {
        into[0] = Math.min(into[0], v);
        into[1] = Math.max(into[1], v);
      }
    }
    return into;
  }

  // Curves of one feature and output, centred if asked.
  function series(f, o) {
    const s = f.out[o];
    const g = f.grid.length;
    const c = state.centered;
    const shift = (arr) => (c && arr ? Array.from(arr, (v) => v - arr[0]) : arr);
    const lines = [];
    const n = Math.min(state.nIce, s.ice ? s.ice.length / g : 0);
    for (let r = 0; r < n; r++) {
      const line = s.ice.subarray(r * g, (r + 1) * g);
      lines.push(c ? Array.from(line, (v) => v - line[0]) : line);
    }
    return {
      pd: shift(s.pd),
      ale: shift(s.ale),
      lo: c ? s.clo : s.lo,
      hi: c ? s.chi : s.hi,
      mp: c ? null : s.mp,
      mt: c ? null : s.mt,
      lines,
      missing: s.missing ? (c ? s.missing.centered : s.missing.plain) : null,
    };
  }

  function yDomain(fs) {
    const into = [Infinity, -Infinity];
    for (const f of fs) {
      for (const o of outputs()) {
        const s = series(f, o);
        if (state.show.pd || !single()) extent(s.pd, into);
        if (!single()) continue;
        if (state.show.band) {
          extent(s.lo, into);
          extent(s.hi, into);
        }
        if (state.show.ale && s.ale) extent(s.ale, into);
        if (state.show.cond && s.mp) extent(s.mp, into);
        if (state.show.target && s.mt) extent(s.mt, into);
        if (state.show.ice) for (const line of s.lines) extent(line, into);
        if (s.missing && f.missingCount > 0) {
          extent(
            [s.missing.lo, s.missing.hi, s.missing.mean, s.missing.pred, s.missing.target],
            into,
          );
        }
      }
    }
    if (!Number.isFinite(into[0])) return [0, 1];
    const pad = (into[1] - into[0]) * 0.05 || Math.abs(into[0]) * 0.05 || 1;
    return [into[0] - pad, into[1] + pad];
  }

  // Categories, and numerical columns with one grid value, are drawn as points.
  const pointwise = (f) => f.kind === "categorical" || f.grid.length === 1;

  // ---- one panel ----------------------------------------------------------
  function panel(f, width, domain) {
    const C = COLORS[state.dark ? "dark" : "light"];
    const cat = pointwise(f);
    const g = f.grid.length;
    const hasMissing = f.missingCount > 0;
    const m = { left: 46, right: hasMissing ? 52 : 10, top: 6 };
    const h = 190;
    const hh = 52;
    let labelSpace = 24;
    const pw = Math.max(80, width - m.left - m.right);
    const xs = cat
      ? (i) => m.left + ((i + 0.5) * pw) / g
      : (() => {
          const lo = f.grid[0];
          const span = f.grid[g - 1] - lo || 1;
          return (i) => m.left + ((f.grid[i] - lo) / span) * pw;
        })();
    const xv = cat
      ? null
      : (v) => m.left + ((v - f.grid[0]) / (f.grid[g - 1] - f.grid[0] || 1)) * pw;
    const [y0, y1] = domain;
    const y = (v) => m.top + (1 - (v - y0) / (y1 - y0 || 1)) * h;
    const parts = [];
    const path = (arr) => {
      let d = "";
      let pen = false;
      for (let i = 0; i < g; i++) {
        const v = arr[i];
        if (v === null || !Number.isFinite(v)) {
          pen = false;
          continue;
        }
        d += `${pen ? "L" : "M"}${xs(i).toFixed(1)},${y(v).toFixed(1)}`;
        pen = true;
      }
      return d;
    };
    // Grid lines and y axis.
    for (const t of niceTicks(y0, y1, 5)) {
      const ty = y(t).toFixed(1);
      parts.push(
        `<line x1="${m.left}" x2="${m.left + pw}" y1="${ty}" y2="${ty}" stroke="${C.grid}"/>`,
        `<text x="${m.left - 5}" y="${ty}" dy="0.32em" text-anchor="end" class="tick">${fmt(t)}</text>`,
      );
    }
    if (state.centered) {
      parts.push(
        `<line x1="${m.left}" x2="${m.left + pw}" y1="${y(0)}" y2="${y(0)}" stroke="${C.axis}"/>`,
      );
    }
    const outs = outputs();
    if (single()) {
      const s = series(f, outs[0]);
      if (state.show.band) {
        if (cat) {
          for (let i = 0; i < g; i++) {
            parts.push(
              `<line x1="${xs(i)}" x2="${xs(i)}" y1="${y(s.lo[i])}" y2="${y(s.hi[i])}" stroke="${C.band}" stroke-width="${Math.min(14, (pw / g) * 0.5)}"/>`,
            );
          }
        } else {
          let d = "";
          for (let i = 0; i < g; i++) d += `${i ? "L" : "M"}${xs(i)},${y(s.hi[i])}`;
          for (let i = g - 1; i >= 0; i--) d += `L${xs(i)},${y(s.lo[i])}`;
          parts.push(`<path d="${d}Z" fill="${C.band}"/>`);
        }
      }
      if (state.show.ice && !cat) {
        for (const line of s.lines) {
          parts.push(
            `<path d="${path(line)}" fill="none" stroke="${C.ice}" stroke-width="0.7" opacity="0.35"/>`,
          );
        }
      }
      if (state.show.ale && s.ale && !cat) {
        parts.push(
          `<path d="${path(s.ale)}" fill="none" stroke="${C.ale}" stroke-width="1.8" stroke-dasharray="7 3 2 3"/>`,
        );
      }
      if (state.show.pd) {
        if (cat) {
          for (let i = 0; i < g; i++) {
            const cx = xs(i);
            const cy = y(s.pd[i]);
            parts.push(
              `<path d="M${cx},${cy - 6}L${cx + 6},${cy}L${cx},${cy + 6}L${cx - 6},${cy}Z" fill="${C.pd}"/>`,
            );
          }
        } else {
          parts.push(`<path d="${path(s.pd)}" fill="none" stroke="${C.pd}" stroke-width="2.6"/>`);
        }
      }
      if (state.show.cond && s.mp) {
        if (cat) {
          for (let i = 0; i < g; i++) {
            if (!Number.isFinite(s.mp[i])) continue;
            const w = Math.min(10, (pw / g) * 0.4);
            parts.push(
              `<line x1="${xs(i) - w}" x2="${xs(i) + w}" y1="${y(s.mp[i])}" y2="${y(s.mp[i])}" stroke="${C.cond}" stroke-width="2.4"/>`,
            );
          }
        } else {
          parts.push(
            `<path d="${path(s.mp)}" fill="none" stroke="${C.cond}" stroke-width="1.6" stroke-dasharray="5 3"/>`,
          );
        }
      }
      if (state.show.target && s.mt) {
        for (let i = 0; i < g; i++) {
          if (!Number.isFinite(s.mt[i])) continue;
          parts.push(
            `<circle cx="${xs(i)}" cy="${y(s.mt[i])}" r="2.8" fill="${C.target}" stroke="${C.surface}" stroke-width="0.8"/>`,
          );
        }
      }
      if (hasMissing && s.missing) {
        const cx = m.left + pw + 28;
        const mm = s.missing;
        parts.push(
          `<rect x="${m.left + pw + 8}" y="${m.top}" width="40" height="${h}" fill="none" stroke="${C.grid}"/>`,
        );
        if (state.show.band) {
          parts.push(
            `<line x1="${cx}" x2="${cx}" y1="${y(mm.lo)}" y2="${y(mm.hi)}" stroke="${C.band}" stroke-width="10"/>`,
          );
        }
        if (state.show.pd) {
          const cy = y(mm.mean);
          parts.push(
            `<path d="M${cx},${cy - 6}L${cx + 6},${cy}L${cx},${cy + 6}L${cx - 6},${cy}Z" fill="${C.pd}"/>`,
          );
        }
        if (state.show.cond && mm.pred !== null && !state.centered) {
          parts.push(
            `<line x1="${cx - 9}" x2="${cx + 9}" y1="${y(mm.pred)}" y2="${y(mm.pred)}" stroke="${C.cond}" stroke-width="2.4"/>`,
          );
        }
        if (state.show.target && mm.target !== null && !state.centered) {
          parts.push(`<circle cx="${cx}" cy="${y(mm.target)}" r="2.8" fill="${C.target}"/>`);
        }
      }
    } else {
      outs.forEach((o, c) => {
        const s = series(f, o);
        const color = meta.output_colors[c % meta.output_colors.length];
        if (cat) {
          for (let i = 0; i < g; i++) {
            parts.push(`<circle cx="${xs(i)}" cy="${y(s.pd[i])}" r="4" fill="${color}"/>`);
          }
        }
        parts.push(`<path d="${path(s.pd)}" fill="none" stroke="${color}" stroke-width="2"/>`);
        if (hasMissing && s.missing) {
          parts.push(
            `<circle cx="${m.left + pw + 28}" cy="${y(s.missing.mean)}" r="4" fill="${color}"/>`,
          );
        }
      });
    }
    parts.push(
      `<rect x="${m.left}" y="${m.top}" width="${pw}" height="${h}" fill="none" stroke="${C.axis}"/>`,
      `<line class="guide" x1="0" x2="0" y1="${m.top}" y2="${m.top + h}" stroke="${C.muted}" stroke-dasharray="2 2" visibility="hidden"/>`,
      `<rect class="hover" x="${m.left}" y="${m.top}" width="${pw}" height="${h}" fill="transparent"/>`,
    );
    if (hasMissing) {
      parts.push(
        `<text x="${m.left + pw + 28}" y="${m.top + h + 14}" text-anchor="middle" class="tick">missing</text>`,
        `<text x="${m.left + pw + 28}" y="${m.top + h + 27}" text-anchor="middle" class="tick">${(100 * f.missingShare).toFixed(0)}%</text>`,
      );
    }

    // Histogram below, sharing the x axis.
    const top = m.top + h + 8;
    const hp = [];
    let peak = 0;
    if (cat) {
      for (let i = 0; i < g; i++) peak = Math.max(peak, f.counts[i]);
      const bw = Math.max(1, (pw / g) * 0.7);
      for (let i = 0; i < g; i++) {
        const bh = (f.counts[i] / (peak || 1)) * hh;
        hp.push(
          `<rect x="${xs(i) - bw / 2}" y="${top + hh - bh}" width="${bw}" height="${bh}" fill="${C.hist}"><title>${esc(f.labels[i])}: ${f.counts[i]} rows</title></rect>`,
        );
      }
      const step = Math.max(1, Math.ceil((g * 13) / pw));
      const rotate = g > 4 || f.labels.some((s) => s.length > 8);
      for (let i = 0; i < g; i += step) {
        const tx = xs(i);
        const ty = top + hh + 12;
        hp.push(
          `<text class="tick" x="${tx}" y="${ty}" text-anchor="${rotate ? "end" : "middle"}"${rotate ? ` transform="rotate(-50 ${tx} ${ty})"` : ""}><title>${esc(f.labels[i])}</title>${esc(shortLabel(f.labels[i]))}</text>`,
        );
      }
      if (rotate) {
        const longest = Math.max(...f.labels.map((s) => shortLabel(s).length));
        labelSpace = 14 + longest * 5.2;
      }
    } else if (f.hist) {
      const e = f.hist.edges;
      const c = f.hist.counts;
      for (const v of c) peak = Math.max(peak, v);
      for (let i = 0; i < c.length; i++) {
        const bh = (c[i] / (peak || 1)) * hh;
        const x0 = xv(e[i]);
        const x1 = xv(e[i + 1]);
        hp.push(
          `<rect x="${x0 + 0.5}" y="${top + hh - bh}" width="${Math.max(0.5, x1 - x0 - 1)}" height="${bh}" fill="${C.hist}"/>`,
        );
      }
      for (const t of niceTicks(f.grid[0], f.grid[g - 1], Math.max(2, Math.floor(pw / 70)))) {
        hp.push(
          `<text class="tick" x="${xv(t)}" y="${top + hh + 13}" text-anchor="middle">${fmt(t)}</text>`,
        );
      }
    }
    hp.push(
      `<text class="tick" x="${m.left - 5}" y="${top + hh}" text-anchor="end">0</text>`,
      `<text class="tick" x="${m.left - 5}" y="${top + 8}" text-anchor="end">${fmt(peak)}</text>`,
      `<line x1="${m.left}" x2="${m.left + pw}" y1="${top + hh}" y2="${top + hh}" stroke="${C.axis}"/>`,
    );
    const total = top + hh + labelSpace;
    const s0 = single() ? f.out[outs[0]] : null;
    const stats = s0
      ? `range ${fmt(s0.range)} · ICE spread ${fmt(s0.spread)}`
      : `${f.kind === "categorical" ? "categorical" : "numerical"}`;
    return `<div class="panel" data-feature="${f.index}">
  <div class="ptitle"><b title="${esc(f.name)}">${esc(f.name)}</b><span>${stats}</span></div>
  <svg width="${width}" height="${total}" viewBox="0 0 ${width} ${total}">${parts.join("")}${hp.join("")}</svg>
</div>`;
  }

  // ---- tooltip ------------------------------------------------------------
  function tooltip(f, i) {
    const rows = [];
    const label = f.kind === "categorical" ? f.labels[i] : fmt(f.grid[i]);
    rows.push(`<b>${esc(f.name)} = ${esc(label)}</b>`);
    if (single()) {
      const s = series(f, outputs()[0]);
      const add = (on, name, v, color) => {
        if (on && v !== null && v !== undefined && Number.isFinite(v)) {
          rows.push(`<span class="sw" style="background:${color}"></span>${name} ${fmt(v)}`);
        }
      };
      const C = COLORS[state.dark ? "dark" : "light"];
      add(state.show.pd, "partial dependence", s.pd[i], C.pd);
      add(state.show.ale && s.ale, "ALE", s.ale?.[i], C.ale);
      add(state.show.cond && s.mp, "mean prediction", s.mp?.[i], C.cond);
      add(state.show.target && s.mt, "mean target", s.mt?.[i], C.target);
      if (state.show.band) rows.push(`ICE middle 80%: ${fmt(s.lo[i])} – ${fmt(s.hi[i])}`);
    } else {
      outputs().forEach((o, c) => {
        const color = meta.output_colors[c % meta.output_colors.length];
        rows.push(
          `<span class="sw" style="background:${color}"></span>${esc(meta.outputs[o])} ${fmt(series(f, o).pd[i])}`,
        );
      });
    }
    rows.push(`<span class="muted">${f.counts[i]} rows nearest this value</span>`);
    return rows.join("<br>");
  }

  // ---- layout -------------------------------------------------------------
  const root = host.attachShadow ? host.attachShadow({ mode: "open" }) : host;
  host.textContent = "";
  root.innerHTML = `<style>${css()}</style>
<div class="bf">
  <header>
    <div><div class="title"></div><div class="subtitle"></div></div>
    <button class="theme" title="Light or dark colours">◐</button>
  </header>
  <div class="body">
    <aside>
      <input class="search" type="search" placeholder="Search ${features.length} features" aria-label="Search features">
      <select class="sort" aria-label="Sort features">
        <option value="importance">Sort by importance</option>
        <option value="spread">Sort by ICE spread (interactions)</option>
        <option value="name">Sort by name</option>
      </select>
      <div class="row">
        <button class="top" title="Select the first 9 features of the list">Top 9</button>
        <button class="matches" title="Select the features matching the search">All shown</button>
        <button class="clear" title="Clear the selection">Clear</button>
      </div>
      <div class="count muted"></div>
      <ul class="list"></ul>
    </aside>
    <main>
      <div class="toolbar"></div>
      <div class="panels"></div>
    </main>
  </div>
  <div class="tip" hidden></div>
</div>`;
  const $ = (sel) => root.querySelector(sel);
  $(".title").textContent = meta.title;
  $(".subtitle").textContent = meta.subtitle;
  const bf = $(".bf");
  if (init.height) bf.style.height = init.height;

  function ordered() {
    const list = features.slice();
    if (state.sort === "name") list.sort((a, b) => a.name.localeCompare(b.name));
    else {
      const key = state.sort;
      list.sort((a, b) => score(b, key) - score(a, key) || a.index - b.index);
    }
    return list;
  }
  function visible() {
    const terms = state.query.toLowerCase().split(/\s+/).filter(Boolean);
    return ordered().filter((f) => terms.every((t) => f.lower.includes(t)));
  }

  function drawList() {
    const shown = visible();
    const peak = Math.max(...features.map((f) => score(f, "importance")), 1e-12);
    const terms = state.query.toLowerCase().split(/\s+/).filter(Boolean);
    const mark = (name) => {
      if (!terms.length) return esc(name);
      const re = new RegExp(
        `(${terms.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|")})`,
        "gi",
      );
      // Split the raw name (matches at odd positions), then escape each part.
      return name
        .split(re)
        .map((part, j) => (j % 2 ? `<mark>${esc(part)}</mark>` : esc(part)))
        .join("");
    };
    $(".list").innerHTML = shown
      .map((f) => {
        const w = (100 * score(f, "importance")) / peak;
        const on = state.selected.has(f.index);
        return `<li data-feature="${f.index}" class="${on ? "on" : ""}" title="${esc(f.name)}">
  <input type="checkbox" ${on ? "checked" : ""} tabindex="-1">
  <span class="name">${mark(f.name)}</span>
  <span class="badge">${f.kind === "categorical" ? "cat" : "num"}${f.missingCount ? " · NA" : ""}</span>
  <span class="bar"><i style="width:${w.toFixed(1)}%"></i></span>
</li>`;
      })
      .join("");
    $(".count").textContent =
      `${state.selected.size} selected · ${shown.length} of ${features.length} shown`;
  }

  function swatch(kind) {
    const C = COLORS[state.dark ? "dark" : "light"];
    const line = (color, extra) =>
      `<svg width="22" height="10"><line x1="1" x2="21" y1="5" y2="5" stroke="${color}" ${extra}/></svg>`;
    return {
      ice: line(C.ice, 'stroke-width="1.2"'),
      band: `<svg width="22" height="10"><rect x="1" y="1" width="20" height="8" fill="${C.band}"/></svg>`,
      pd: line(C.pd, 'stroke-width="3"'),
      ale: line(C.ale, 'stroke-width="2" stroke-dasharray="7 3 2 3"'),
      cond: line(C.cond, 'stroke-width="2" stroke-dasharray="5 3"'),
      target: `<svg width="22" height="10"><circle cx="11" cy="5" r="3" fill="${C.target}"/></svg>`,
    }[kind];
  }

  function drawToolbar() {
    const names = {
      ice: "ICE curves",
      band: "middle 80% of ICE",
      pd: "partial dependence",
      ale: "accumulated local effects",
      cond: "mean prediction",
      target: "mean target",
    };
    const tips = {
      ice: "The prediction of individual rows as the feature varies",
      band: "Where the middle 80% of all ICE curves lie: wide means interactions",
      pd: "The mean of the ICE curves",
      ale: "Effect measured only near the data; parts from partial dependence where the model extrapolates",
      cond: "Mean prediction of the rows whose value is near (in categories: equal to) each value",
      target: "Mean target of those rows (when y was given)",
    };
    const off = (key) =>
      !single()
        ? key !== "pd"
        : (state.centered && (key === "cond" || key === "target")) ||
          (key === "target" && !meta.has_target);
    let html = "";
    if (k > 1) {
      const opts = meta.outputs
        .map(
          (name, o) =>
            `<option value="${o}" ${state.output === o ? "selected" : ""}>${esc(name)}</option>`,
        )
        .join("");
      html += `<label class="ctl">${esc(meta.output_kind)}
  <select class="output">${meta.can_all ? `<option value="all" ${state.output === "all" ? "selected" : ""}>${esc(meta.all_label)}</option>` : ""}${opts}</select></label>`;
    }
    html += `<div class="legend">${Object.keys(names)
      .map(
        (key) =>
          `<label class="toggle ${off(key) ? "disabled" : ""}" title="${esc(tips[key])}">
  <input type="checkbox" data-show="${key}" ${state.show[key] ? "checked" : ""} ${off(key) ? "disabled" : ""}>${swatch(key)}${names[key]}</label>`,
      )
      .join("")}</div>`;
    if (!single()) {
      html += `<div class="legend">${outputs()
        .map(
          (o, c) =>
            `<span class="chip"><span class="sw" style="background:${meta.output_colors[c % meta.output_colors.length]}"></span>${esc(meta.outputs[o])}</span>`,
        )
        .join("")}</div>`;
    }
    html += `<div class="opts">
  <label class="ctl" title="Start every curve at zero at the first grid value (c-ICE): compare shapes"><input type="checkbox" class="centered" ${state.centered ? "checked" : ""}>centred</label>
  <label class="ctl" title="One vertical scale for every panel, so effect sizes compare"><input type="checkbox" class="shared" ${state.shared ? "checked" : ""}>shared y</label>
  <label class="ctl" title="Number of ICE curves drawn">ICE lines <input type="range" class="nice" min="0" max="${meta.n_ice}" value="${state.nIce}"><span class="nval">${state.nIce}</span></label>
  <label class="ctl">columns <select class="cols">${["auto", "1", "2", "3", "4"]
    .map((c) => `<option ${state.cols === c ? "selected" : ""}>${c}</option>`)
    .join("")}</select></label>
  <span class="muted">y axis: ${esc(single() ? meta.output_labels[state.output] : meta.label)}${state.centered ? " (change from the first grid value)" : ""}</span>
</div>`;
    $(".toolbar").innerHTML = html;
  }

  function drawPanels() {
    const box = $(".panels");
    const chosen = ordered().filter((f) => state.selected.has(f.index));
    if (!chosen.length) {
      box.innerHTML = `<div class="empty muted">Select features in the list on the left (search to find them).</div>`;
      return;
    }
    const width = box.clientWidth - 8 || 800;
    let cols = state.cols === "auto" ? Math.max(1, Math.floor(width / 380)) : Number(state.cols);
    cols = Math.min(cols, chosen.length);
    const pw = Math.floor(width / cols) - 10;
    const drawn = chosen.slice(0, MAX_PANELS);
    const shared = state.shared ? yDomain(drawn) : null;
    box.style.gridTemplateColumns = `repeat(${cols}, ${pw}px)`;
    box.innerHTML =
      drawn.map((f) => panel(f, pw, shared ?? yDomain([f]))).join("") +
      (chosen.length > drawn.length
        ? `<div class="empty muted">${chosen.length - drawn.length} more selected; showing the first ${MAX_PANELS}.</div>`
        : "");
  }

  function redraw() {
    bf.classList.toggle("dark", state.dark);
    drawList();
    drawToolbar();
    drawPanels();
  }

  // ---- events -------------------------------------------------------------
  $(".search").addEventListener("input", (ev) => {
    state.query = ev.target.value;
    drawList();
  });
  $(".sort").addEventListener("change", (ev) => {
    state.sort = ev.target.value;
    drawList();
    drawPanels();
  });
  $(".top").addEventListener("click", () => {
    state.selected = new Set(
      visible()
        .slice(0, 9)
        .map((f) => f.index),
    );
    drawList();
    drawPanels();
  });
  $(".matches").addEventListener("click", () => {
    for (const f of visible()) state.selected.add(f.index);
    drawList();
    drawPanels();
  });
  $(".clear").addEventListener("click", () => {
    state.selected.clear();
    drawList();
    drawPanels();
  });
  let themeChosen = false;
  $(".theme").addEventListener("click", () => {
    themeChosen = true;
    state.dark = !state.dark;
    redraw();
  });
  // Follow the page's theme (set late, or switched by the reader) until the
  // reader picks one with the button.
  if (typeof MutationObserver !== "undefined") {
    const observers = [];
    const follow = () => {
      if (!bf.isConnected) {
        // The output was cleared or replaced: stop watching the page.
        for (const o of observers) o.disconnect();
        return;
      }
      const dark = detectDark();
      if (!themeChosen && dark !== state.dark) {
        state.dark = dark;
        redraw();
      }
    };
    const watch = {
      attributes: true,
      attributeFilter: ["data-theme", "class", "data-jp-theme-light"],
    };
    for (const node of [document.documentElement, document.body]) {
      if (!node) continue;
      const o = new MutationObserver(follow);
      o.observe(node, watch);
      observers.push(o);
    }
  }
  $(".list").addEventListener("click", (ev) => {
    const li = ev.target.closest("li");
    if (!li) return;
    const i = Number(li.dataset.feature);
    if (state.selected.has(i)) state.selected.delete(i);
    else state.selected.add(i);
    drawList();
    drawPanels();
  });
  $(".toolbar").addEventListener("change", (ev) => {
    const t = ev.target;
    if (t.dataset.show) state.show[t.dataset.show] = t.checked;
    else if (t.classList.contains("output")) {
      state.output = t.value === "all" ? "all" : Number(t.value);
    } else if (t.classList.contains("centered")) state.centered = t.checked;
    else if (t.classList.contains("shared")) state.shared = t.checked;
    else if (t.classList.contains("cols")) state.cols = t.value;
    else return;
    redraw();
  });
  $(".toolbar").addEventListener("input", (ev) => {
    if (!ev.target.classList.contains("nice")) return;
    state.nIce = Number(ev.target.value);
    $(".nval").textContent = String(state.nIce);
    drawPanels();
  });
  const tip = $(".tip");
  $(".panels").addEventListener("mousemove", (ev) => {
    const hover = ev.target.closest?.(".hover");
    if (!hover) {
      tip.hidden = true;
      return;
    }
    const div = hover.closest(".panel");
    const f = features[Number(div.dataset.feature)];
    const svg = hover.ownerSVGElement;
    const r = hover.getBoundingClientRect();
    const left = Number(hover.getAttribute("x"));
    const pw = Number(hover.getAttribute("width"));
    const fx = (ev.clientX - r.left) / r.width;
    const g = f.grid.length;
    let i;
    if (pointwise(f)) i = Math.min(g - 1, Math.max(0, Math.floor(fx * g)));
    else {
      const v = f.grid[0] + fx * (f.grid[g - 1] - f.grid[0]);
      i = 0;
      for (let j = 1; j < g; j++) if (Math.abs(f.grid[j] - v) < Math.abs(f.grid[i] - v)) i = j;
    }
    const gx = pointwise(f)
      ? left + ((i + 0.5) * pw) / g
      : left + ((f.grid[i] - f.grid[0]) / (f.grid[g - 1] - f.grid[0] || 1)) * pw;
    const guide = svg.querySelector(".guide");
    guide.setAttribute("x1", gx);
    guide.setAttribute("x2", gx);
    guide.setAttribute("visibility", "visible");
    tip.innerHTML = tooltip(f, i);
    tip.hidden = false;
    const box = bf.getBoundingClientRect();
    const x = ev.clientX - box.left + 14;
    const yy = ev.clientY - box.top + 14;
    tip.style.left = `${Math.min(x, box.width - tip.offsetWidth - 8)}px`;
    tip.style.top = `${Math.min(yy, box.height - tip.offsetHeight - 8)}px`;
  });
  $(".panels").addEventListener("mouseleave", () => {
    tip.hidden = true;
  });
  $(".panels").addEventListener("mouseout", (ev) => {
    if (ev.target.classList?.contains("hover")) {
      const guide = ev.target.ownerSVGElement.querySelector(".guide");
      guide.setAttribute("visibility", "hidden");
    }
  });
  // Narrow hosts (documentation pages, side panels): the list goes on top.
  const narrow = () => bf.classList.toggle("narrow", bf.clientWidth > 0 && bf.clientWidth < 760);
  narrow();
  if (typeof ResizeObserver !== "undefined") {
    new ResizeObserver(narrow).observe(bf);
    let last = 0;
    new ResizeObserver(() => {
      const w = $(".panels").clientWidth;
      if (Math.abs(w - last) > 4) {
        last = w;
        drawPanels();
      }
    }).observe($(".panels"));
  }
  redraw();

  function css() {
    const L = COLORS.light;
    const D = COLORS.dark;
    return `
:host { all: initial; display: block; }
.bf { --surface:${L.surface}; --panel:${L.panel}; --text:${L.text}; --muted:${L.muted};
  --grid:${L.grid}; --accent:${L.accent};
  font: 13px/1.4 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; color: var(--text);
  background: var(--surface); border: 1px solid var(--grid); border-radius: 8px;
  height: 680px; display: flex; flex-direction: column; position: relative; overflow: hidden;
  color-scheme: light; }
.bf.dark { --surface:${D.surface}; --panel:${D.panel}; --text:${D.text}; --muted:${D.muted};
  --grid:${D.grid}; --accent:${D.accent}; color-scheme: dark; }
header { display: flex; justify-content: space-between; align-items: flex-start;
  padding: 10px 14px 8px; border-bottom: 1px solid var(--grid); }
.title { font-weight: 600; font-size: 15px; }
.subtitle, .muted { color: var(--muted); }
.subtitle { font-size: 12px; }
button, select, input[type=search] { font: inherit; color: var(--text); background: var(--panel);
  border: 1px solid var(--grid); border-radius: 5px; padding: 3px 7px; }
button { cursor: pointer; }
button:hover { border-color: var(--accent); }
.body { flex: 1; display: flex; min-height: 0; }
aside { width: 250px; flex: none; display: flex; flex-direction: column; gap: 6px;
  padding: 10px; border-right: 1px solid var(--grid); min-height: 0; }
.search { width: 100%; box-sizing: border-box; padding: 5px 8px; }
.row { display: flex; gap: 4px; flex-wrap: wrap; }
.row button { flex: 1; }
.sort { width: 100%; }
.count { font-size: 12px; }
.list { list-style: none; margin: 0; padding: 0; overflow-y: auto; flex: 1; }
.list li { display: grid; grid-template-columns: 16px 1fr auto; grid-template-rows: auto 3px;
  column-gap: 6px; align-items: center; padding: 4px 4px 3px; border-radius: 4px; cursor: pointer; }
.list li:hover { background: var(--panel); }
.list li.on { background: color-mix(in srgb, var(--accent) 12%, transparent); }
.list li input { margin: 0; pointer-events: none; }
.name { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.badge { font-size: 10px; color: var(--muted); border: 1px solid var(--grid); border-radius: 3px;
  padding: 0 4px; }
.bar { grid-column: 2 / 4; height: 3px; background: var(--grid); border-radius: 2px; }
.bar i { display: block; height: 100%; background: var(--accent); border-radius: 2px; }
mark { background: color-mix(in srgb, #f2a600 40%, transparent); color: inherit; }
main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
.toolbar { display: flex; flex-direction: column; gap: 6px; padding: 8px 12px;
  border-bottom: 1px solid var(--grid); }
.legend, .opts { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: center; }
.toggle, .ctl { display: inline-flex; align-items: center; gap: 4px; cursor: pointer;
  white-space: nowrap; }
.toggle.disabled { opacity: 0.4; cursor: default; }
.toggle svg { flex: none; }
.chip { display: inline-flex; align-items: center; gap: 4px; }
.sw { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px;
  vertical-align: -1px; }
.nice { width: 90px; }
.panels { flex: 1; overflow: auto; padding: 8px; display: grid; gap: 10px; align-content: start; }
.panel { background: var(--surface); }
.ptitle { display: flex; justify-content: space-between; gap: 8px; padding: 0 4px 2px 46px;
  align-items: baseline; }
.ptitle b { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.ptitle span { color: var(--muted); font-size: 11px; white-space: nowrap; }
svg text.tick { font-size: 10.5px; fill: var(--muted); }
.empty { padding: 30px; text-align: center; grid-column: 1 / -1; }
.bf.narrow .body { flex-direction: column; }
.bf.narrow aside { width: auto; border-right: none; border-bottom: 1px solid var(--grid);
  max-height: 170px; }
.bf.narrow main { min-height: 0; }
.tip { position: absolute; pointer-events: none; background: var(--surface); color: var(--text);
  border: 1px solid var(--grid); border-radius: 6px; padding: 6px 9px; font-size: 12px;
  box-shadow: 0 2px 10px rgba(0,0,0,0.18); max-width: 320px; z-index: 5; }
`;
  }
}
