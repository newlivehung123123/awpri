/* Benchmark calculator.

   The earlier version of this page applied fixed multipliers to a country's
   normalised scores. A governance framework cut a variable to half its value
   and a policy carried a "feasibility" rating, and none of those numbers came
   from any source. Those multipliers have been removed.

   This version takes the raw value that some other country in the panel
   recorded in the report year, gives that value to the selected country,
   renormalises the whole year the way the pipeline does, and reports the
   result. Renormalising is the part that matters. Because the 0-1 scale is set
   by the lowest and highest values in the panel, moving one country can move
   every other country, and a calculator that edits a normalised score in place
   conceals the sample dependence a reader needs to see. Every spillover is
   counted and reported.

   Nothing on this page is a causal estimate. The page performs arithmetic on
   what the index would read if one country's inputs were replaced with the
   inputs of another country. */
(async function () {
  const [meta, panel, scen] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
    fetch("/data/scenarios.json").then(r => r.json()),
  ]);

  const YEAR = meta.latest_year;
  const L_VARS = meta.layer_vars;                 // {L1:[...], L2:[...], L3:[...]}
  const COLS = Object.keys(meta.vars);
  const INVERT = new Set(scen.invert);            // inverted after normalisation
  const ISO2 = meta.iso2;                         // iso3 -> iso2
  const ISO3 = Object.fromEntries(Object.entries(ISO2).map(([a, b]) => [b, a]));
  const CODES = meta.countries.map(c => c.iso2);

  const inkRGB = () => getComputedStyle(document.documentElement)
    .getPropertyValue("--ink-rgb").trim();
  const f3 = v => v.toFixed(3);
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const nameOf = i2 => (meta.countries.find(c => c.iso2 === i2) || {}).name || i2;

  /* ── the index, rebuilt from raw values ─────────────────────────
     Min-max within the year, then the assembly-time inversions, then the
     layer means and their mean. The same four steps as panel_assemble.py. */
  function score(raw) {
    const norm = {};
    COLS.forEach(col => {
      let lo = Infinity, hi = -Infinity;
      CODES.forEach(i2 => {
        const v = raw[i2][col];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      });
      const span = hi - lo;
      norm[col] = {};
      CODES.forEach(i2 => {
        let v = span === 0 ? 0.5 : (raw[i2][col] - lo) / span;
        if (INVERT.has(col)) v = 1 - v;
        norm[col][i2] = v;
      });
    });
    const out = {};
    CODES.forEach(i2 => {
      const L = {};
      ["L1", "L2", "L3"].forEach(k => {
        L[k] = mean(L_VARS[k].map(col => norm[col][i2]));
      });
      out[i2] = { ...L, A: mean([L.L1, L.L2, L.L3]), v: {} };
      COLS.forEach(col => { out[i2].v[col] = norm[col][i2]; });
    });
    return out;
  }

  const baseRaw = JSON.parse(JSON.stringify(scen.raw));
  const base = score(baseRaw);

  /* Agreement check against the published panel. If the arithmetic here has
     drifted from the arithmetic that built the site, the page says so. The
     page does not quietly show different numbers. */
  let worstGap = 0;
  CODES.forEach(i2 => {
    worstGap = Math.max(worstGap, Math.abs(base[i2].A - panel[ISO3[i2]][YEAR].A));
  });
  const DRIFT = worstGap > 5e-4;

  /* How unusual a move is, against every within-country change observed in
     the panel. scen.move_grid[col] is those changes downsampled to a
     percentile grid, sorted ascending. */
  function shareAtLeast(col, move) {
    const g = scen.move_grid[col];
    if (!g || !g.length || move === 0) return 1;
    const n = move < 0 ? g.filter(v => v <= move).length
                       : g.filter(v => v >= move).length;
    return n / g.length;
  }
  function largestObserved(col, dir) {
    const g = scen.move_grid[col];
    if (!g || !g.length) return 0;
    return dir < 0 ? g[0] : g[g.length - 1];
  }

  /* ── controls ───────────────────────────────────────────────── */
  const sel = document.getElementById("sim-country");
  meta.countries.slice().sort((a, b) => a.name.localeCompare(b.name)).forEach(c => {
    const o = document.createElement("option");
    o.value = c.iso2; o.textContent = c.name;
    sel.appendChild(o);
  });
  sel.value = "VN";
  sel.addEventListener("change", run);

  document.querySelectorAll("#policy-chips .chip").forEach(chip => {
    const s = scen.catalogue[chip.dataset.sid];
    chip.addEventListener("click", () => { chip.classList.toggle("on"); run(); });
    const html = `<b>${s.label}</b><span class="tip-body">${s.means}</span>`;
    chip.addEventListener("mousemove", ev => window.awpriTip.show(html, ev));
    chip.addEventListener("mouseleave", () => window.awpriTip.hide());
  });

  /* ── chart: every country, before and after ─────────────────── */
  const W = 960, H = 700, M = { top: 28, right: 34, bottom: 40, left: 122 };
  const svg = d3.select("#sim-chart").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const x = d3.scaleLinear().domain([0, 1]).range([M.left, W - M.right]);
  const yb = d3.scaleBand().range([M.top, H - M.bottom]).padding(0.42);

  let last = null;

  function run() {
    const i2 = sel.value;
    const iso3 = ISO3[i2];
    const sids = [...document.querySelectorAll("#policy-chips .chip.on")]
      .map(ch => ch.dataset.sid);
    const cname = nameOf(i2);

    const summary = document.getElementById("sim-summary");
    const layersHost = document.getElementById("sim-layers");
    const varsHost = document.getElementById("sim-vars");
    const selHost = document.getElementById("sim-selected");
    const readme = document.getElementById("sim-readme");

    /* What the selected benchmarks mean, printed on the page. The chips also
       carry this as a tooltip, but a tooltip does not exist on a touch screen
       and a reader should not have to hover to find out what they just did. */
    selHost.innerHTML = sids.length
      ? `<div class="bm-selected">` + sids.map(sid => {
          const s = scen.catalogue[sid];
          return `<p class="card-body" style="margin:0 0 0.55rem">` +
            `<b>${s.label}.</b> ${s.means}</p>`;
        }).join("") + `</div>`
      : "";

    if (!sids.length) {
      summary.innerHTML = '<p class="note">No benchmark is selected, so there is ' +
        'nothing to calculate. Tap one of the eight above and the whole panel is ' +
        'rebuilt around it.</p>';
      layersHost.innerHTML = ""; varsHost.innerHTML = "";
      svg.selectAll("*").remove();
      document.getElementById("sim-note").textContent = "";
      readme.textContent = "";
      last = null;
      return;
    }

    /* Substitute the raw targets. Where a country already sits at or past a
       benchmark the pipeline returns nothing for that variable, and the
       variable is reported as already met. No variable is moved backwards. */
    const raw = JSON.parse(JSON.stringify(baseRaw));
    const moved = [], alreadyMet = [];
    sids.forEach(sid => {
      const t = (scen.targets[i2] || {})[sid] || {};
      scen.catalogue[sid].columns.forEach(col => {
        if (t[col] === undefined) {
          alreadyMet.push({ sid, col });
        } else {
          raw[i2][col] = t[col].to;
          moved.push({ sid, col, to: t[col].to, benchmark: t[col].benchmark,
                       from: baseRaw[i2][col] });
        }
      });
    });

    const sim = score(raw);
    const bc = base[i2], sc = sim[i2];

    /* What gets printed is the published panel plus the change computed here,
       not this page's own recomputation of the baseline. The observed column
       then reads exactly as it does in the rankings table and on the country
       pages, and observed plus change equals after by construction. The two
       baselines agree to within worstGap, which is checked above. */
    const pub = o => panel[ISO3[o]][YEAR];
    const shown = {};
    CODES.forEach(o => {
      const p = pub(o);
      shown[o] = {
        A: p.A + (sim[o].A - base[o].A),
        L1: p.L1 + (sim[o].L1 - base[o].L1),
        L2: p.L2 + (sim[o].L2 - base[o].L2),
        L3: p.L3 + (sim[o].L3 - base[o].L3),
      };
    });
    const b = pub(i2), s = shown[i2];

    const rankBy = (val, who) =>
      CODES.filter(o => val(o) > val(who)).length + 1;
    const blRank = rankBy(o => pub(o).A, i2);
    const simRank = rankBy(o => shown[o].A, i2);

    /* spillovers: everyone else, moved only by the renormalisation */
    const others = CODES.filter(o => o !== i2)
      .map(o => ({ i2: o, d: shown[o].A - pub(o).A }))
      .filter(o => Math.abs(o.d) > 5e-4)
      .sort((a, c) => Math.abs(c.d) - Math.abs(a.d));

    const dA = s.A - b.A;
    summary.innerHTML =
      (DRIFT ? '<p class="note" style="color:var(--warn,inherit)"><b>Note.</b> ' +
        'The index rebuilt in this page differs from the published panel by ' +
        `${worstGap.toFixed(5)}, more than rounding accounts for. Treat these ` +
        'numbers as provisional and rebuild the site.</p>' : "") +
      `<div class="scores">` +
      `<div class="tone-card score-chip">Observed AWPRI (${YEAR})<b>${f3(b.A)}</b></div>` +
      `<div class="tone-card score-chip">After substitution<b>${f3(s.A)}</b></div>` +
      `<div class="tone-card score-chip">Change<b>${dA >= 0 ? "+" : "−"}${Math.abs(dA).toFixed(3)}</b></div>` +
      `<div class="tone-card score-chip">Rank<b>#${blRank} → #${simRank}</b></div>` +
      `<div class="tone-card score-chip">Other countries moved<b>${others.length} / ${CODES.length - 1}</b></div>` +
      `</div>` +
      (others.length
        ? `<p class="note" style="margin-top:0.9rem">Moving ${cname} changed the ` +
          `panel minimum or maximum on at least one variable, so ${others.length} ` +
          `other countries' scores moved as well, the largest by ` +
          `${Math.abs(others[0].d).toFixed(4)} (${nameOf(others[0].i2)}). ` +
          `Nothing happened in those countries. The movement is the min-max scale ` +
          `being reset by the composition of the panel.</p>`
        : `<p class="note" style="margin-top:0.9rem">No other country moved. ` +
          `${cname} held neither the lowest nor the highest value on any variable ` +
          `that the substitution changed, so the scale was unchanged for every ` +
          `other country.</p>`) +
      (alreadyMet.length
        ? `<p class="note">The following variables already stand at or past the ` +
          `benchmark and were left unchanged. ` +
          alreadyMet.map(a => meta.vars[a.col].label).join(", ") + `. The page ` +
          `never moves a country backwards in order to reach a target.</p>`
        : "");

    /* What the five figures above are. Without this note the page shows numbers
       whose direction a reader has to guess at. */
    readme.innerHTML =
      `<b>Reading the five figures.</b> <i>Observed</i> is ${cname}'s published ` +
      `AWPRI score for ${YEAR}, the same value as in the rankings table. <i>After ` +
      `substitution</i> is what the index reads once the benchmark values replace ` +
      `${cname}'s own values and the whole year is renormalised. <i>Change</i> is ` +
      `the difference between those two scores. The scale runs from 0 to 1 and a ` +
      `higher score means greater risk, so a negative change is a fall in risk. ` +
      `<i>Rank</i> is ${cname}'s position among the ${CODES.length} countries ` +
      `before and after the substitution, with the highest-risk country ranking ` +
      `first. <i>Other countries moved</i> counts how many of the remaining ` +
      `${CODES.length - 1} countries shifted by more than 0.0005 because the ` +
      `min-max scale changed around them.`;

    /* layer rows */
    layersHost.innerHTML = [
      ["L1. " + meta.layers.L1, b.L1, s.L1],
      ["L2. " + meta.layers.L2, b.L2, s.L2],
      ["L3. " + meta.layers.L3, b.L3, s.L3],
      ["AWPRI composite", b.A, s.A],
    ].map(([label, bv, sv]) =>
      `<div class="pc-row"><span class="pc-label">${label}</span>` +
      `<span class="pc-bar"><span style="width:${(sv * 100).toFixed(1)}%"></span></span>` +
      `<span class="pc-val" style="flex-basis:150px">${f3(bv)} → <b>${f3(sv)}</b> ` +
      `(${(sv - bv) >= 0 ? "+" : "−"}${Math.abs(sv - bv).toFixed(3)})</span></div>`
    ).join("");

    /* per-variable detail, including how unusual each move is */
    varsHost.innerHTML = moved.length ?
      `<p class="card-body" style="margin:0 0 0.8rem">The table below lists every ` +
      `variable that the substitution changed. <b>Raw now</b> and <b>raw after</b> ` +
      `are given in the variable's own units and not on the 0 to 1 scale, so that ` +
      `both values can be checked against the source. <b>Normalised move</b> is the ` +
      `same change expressed on the 0 to 1 risk scale after the year has been ` +
      `renormalised. <b>Effect on the composite</b> is the normalised move ` +
      `multiplied by the weight the variable carries, and the effects therefore sum ` +
      `to the change in the composite score.</p>` +
      `<div class="table-scroll"><table class="data"><thead><tr>` +
      `<th>Variable</th><th>Benchmark</th><th class="num">Raw now</th>` +
      `<th class="num">Raw after</th><th class="num">Normalised move</th>` +
      `<th class="num">Effect on the composite</th>` +
      `<th class="num">Share of observed moves at least this large</th>` +
      `</tr></thead><tbody>` +
      moved.map(m => {
        const nm = sc.v[m.col] - bc.v[m.col];
        const eff = meta.vars[m.col].weight * nm;
        const sh = shareAtLeast(m.col, nm);
        const big = largestObserved(m.col, nm);
        const flag = sh === 0
          ? ` <small>(larger than any move observed; the largest was ` +
            `${big >= 0 ? "+" : "−"}${Math.abs(big).toFixed(4)})</small>` : "";
        return `<tr><td>${meta.vars[m.col].label}</td><td>${m.benchmark}</td>` +
          `<td class="num">${m.from.toFixed(3)}</td>` +
          `<td class="num">${m.to.toFixed(3)}</td>` +
          `<td class="num">${nm >= 0 ? "+" : "−"}${Math.abs(nm).toFixed(4)}</td>` +
          `<td class="num">${eff >= 0 ? "+" : "−"}${Math.abs(eff).toFixed(4)}</td>` +
          `<td class="num">${(sh * 100).toFixed(1)}%${flag}</td></tr>`;
      }).join("") +
      `</tbody></table></div>` +
      `<p class="note" style="margin-top:0.8rem">The final column compares the ` +
      `requested move against every within-country change on that variable ` +
      `observed between ${meta.first_year} and ${YEAR}, taken over all ordered ` +
      `pairs of years. A reading of 0.0 per cent means that no country in this ` +
      `panel has ever moved that far on that variable. That share is the ` +
      `closest statement about feasibility the data supports.</p>` : "";

    last = { i2, now: Object.fromEntries(CODES.map(o => [o, pub(o).A])),
             then: Object.fromEntries(CODES.map(o => [o, shown[o].A])), others };
    renderChart();

    document.getElementById("sim-note").textContent =
      `Every country in the panel in ${YEAR}. A hollow circle marks the observed ` +
      `AWPRI and a filled diamond marks the score after ${cname}'s inputs are ` +
      `substituted and the year is renormalised. ${cname} is drawn in full ink. ` +
      `A row with no visible movement did not move. Point at any row for the ` +
      `underlying numbers.`;
  }

  function renderChart() {
    svg.selectAll("*").remove();
    if (!last) return;
    const ink = inkRGB();
    const rows = CODES.map(o => ({
      i2: o, now: last.now[o], then: last.then[o],
      me: o === last.i2,
    })).sort((a, c) => c.now - a.now);
    yb.domain(rows.map(r => r.i2));

    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(0,${H - M.bottom})`)
      .call(d3.axisBottom(x).ticks(5).tickSize(-(H - M.top - M.bottom)));
    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(${M.left},0)`)
      .call(d3.axisLeft(yb).tickFormat(o => nameOf(o)).tickSize(0));

    const g = svg.selectAll("g.row").data(rows).join("g").attr("class", "row");
    const cy = d => yb(d.i2) + yb.bandwidth() / 2;
    const al = d => d.me ? 0.95 : 0.42;

    g.append("rect")
      .attr("x", 0).attr("y", d => yb(d.i2) - yb.bandwidth() * 0.3)
      .attr("width", W - M.right).attr("height", yb.bandwidth() * 1.6)
      .attr("fill", "transparent");
    g.append("line")
      .attr("x1", d => x(d.now)).attr("x2", d => x(d.then))
      .attr("y1", cy).attr("y2", cy)
      .attr("stroke", d => `rgba(${ink}, ${al(d)})`).attr("stroke-width", 1.4)
      .attr("stroke-dasharray", "3 3");
    g.append("circle")
      .attr("cx", d => x(d.now)).attr("cy", cy).attr("r", d => d.me ? 6 : 4.5)
      .attr("fill", "var(--bg)")
      .attr("stroke", d => `rgba(${ink}, ${al(d)})`).attr("stroke-width", 1.6);
    g.append("path")
      .attr("transform", d => `translate(${x(d.then)},${cy(d)})`)
      .attr("d", d => d.me ? "M0,-6.5 L6.5,0 L0,6.5 L-6.5,0 Z"
                           : "M0,-4.6 L4.6,0 L0,4.6 L-4.6,0 Z")
      .attr("fill", d => `rgba(${ink}, ${al(d)})`);

    g.on("mousemove", (ev, d) => {
      const delta = d.then - d.now;
      const why = d.me ? "substituted inputs"
        : (Math.abs(delta) > 5e-4
          ? "moved only because the min-max scale changed"
          : "unchanged");
      window.awpriTip.show(
        `<b>${nameOf(d.i2)}</b><span class="tip-body">` +
        `observed ${f3(d.now)} → ${f3(d.then)}<br>` +
        `${delta >= 0 ? "+" : "−"}${Math.abs(delta).toFixed(4)} · ${why}` +
        `</span>`, ev);
    }).on("mouseleave", () => window.awpriTip.hide());
  }

  addEventListener("awpri-theme", renderChart);
  run();
})();
