/* Home page: choropleth + layer breakdown + risk-trajectory change (d3),
   one index/year control pair shared by all three views. Hovering a country
   in any view shows the shared national-profile card (profile.js), exactly
   as on the GAID dashboard. Higher score = greater risk throughout. */
(async function () {
  const [meta, panel, world] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
    fetch("/assets/world.geo.json").then(r => r.json()),
  ]);

  const names = Object.fromEntries(meta.countries.map(c => [c.iso3, c.name]));
  const indexSel = document.getElementById("index-select");
  const yrSlider = document.getElementById("year-slider");
  const yrLabel = document.getElementById("year-label");

  const ids = ["A", "L1", "L2", "L3"];
  const labels = {
    A: "Overall AWPRI Risk Index",
    L1: "L1. " + meta.layers.L1,
    L2: "L2. " + meta.layers.L2,
    L3: "L3. " + meta.layers.L3,
  };
  ids.forEach(id => {
    const o = document.createElement("option");
    o.value = id; o.textContent = labels[id];
    indexSel.appendChild(o);
  });

  const inkRGB = () => getComputedStyle(document.documentElement)
    .getPropertyValue("--ink-rgb").trim();
  const ramp = t => `rgba(${inkRGB()}, ${(0.07 + 0.85 * t).toFixed(3)})`;

  const scoresAt = (id, year) => {
    const out = {};
    Object.entries(panel).forEach(([iso, byYear]) => {
      if (byYear[year] !== undefined) out[iso] = byYear[year][id];
    });
    return out;
  };

  /* ── choropleth ─────────────────────────────────────────────── */
  const W = 960, H = 480;
  const mapSvg = d3.select("#choropleth").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  /* A polygon wound the wrong way round is read on the sphere as the whole
     globe minus its own outline, and it then paints over every country drawn
     before it and takes their hover with it. Bermuda arrived in this shape and
     cost Argentina and Australia their profile cards. The geometry is repaired
     in assets/world.geo.json; this rewinds any that arrives that way again,
     since no country covers half the globe. */
  world.features.forEach(f => {
    if (d3.geoArea(f) <= Math.PI) return;
    const polys = f.geometry.type === "Polygon"
      ? [f.geometry.coordinates] : f.geometry.coordinates;
    polys.forEach(poly => poly.forEach(ring => ring.reverse()));
    console.warn("world.geo.json: rewound inside-out geometry for " + f.id);
  });

  const proj = d3.geoNaturalEarth1().fitSize([W, H], world);
  const geopath = d3.geoPath(proj);
  /* Scored countries are drawn last so that they sit on top of their
     neighbours. Painting order is hit-test order, and a country buried under
     a neighbour cannot be hovered or clicked. */
  const feats = world.features.filter(f => f.id !== "ATA")
    .sort((a, b) => (names[a.id] ? 1 : 0) - (names[b.id] ? 1 : 0));
  const mapPaths = mapSvg.append("g").selectAll("path").data(feats).join("path")
    .attr("d", geopath)
    .attr("stroke-width", 0.5)
    .style("cursor", "pointer")
    .on("click", (_, d) => { if (names[d.id]) window.awpriNav("/countries/" + d.id + ".html", "map-" + d.id); })
    .on("mousemove", (ev, d) => {
      if (window.awpriProfile && names[d.id]) window.awpriProfile.show(d.id, ev);
    })
    .on("mouseleave", () => window.awpriProfile && window.awpriProfile.hide());

  /* ── layer breakdown (grouped bars, three ink alphas) ───────── */
  const LW = 960, LH = 360, LM = { top: 16, right: 10, bottom: 34, left: 46 };
  const laySvg = d3.select("#layerchart").append("svg").attr("viewBox", `0 0 ${LW} ${LH}`);
  const layG = laySvg.append("g");
  const layYAxis = laySvg.append("g").attr("class", "axis")
    .attr("transform", `translate(${LM.left},0)`);
  const layXAxis = laySvg.append("g").attr("class", "axis")
    .attr("transform", `translate(0,${LH - LM.bottom})`);
  const LAYER_ALPHA = { L1: 0.85, L2: 0.52, L3: 0.26 };

  function renderLayers(year) {
    const isos = meta.countries.map(c => c.iso3)
      .sort((a, b) => (panel[b][year]?.A ?? 0) - (panel[a][year]?.A ?? 0));
    const x0 = d3.scaleBand().domain(isos).range([LM.left, LW - LM.right]).paddingInner(0.28);
    const x1 = d3.scaleBand().domain(["L1", "L2", "L3"]).range([0, x0.bandwidth()]).padding(0.12);
    const y = d3.scaleLinear().domain([0, 1]).range([LH - LM.bottom, LM.top]);
    layYAxis.call(d3.axisLeft(y).ticks(5).tickSize(-(LW - LM.left - LM.right)));
    layXAxis.call(d3.axisBottom(x0).tickFormat(iso => meta.iso2[iso] || iso).tickSize(0));
    const groups = layG.selectAll("g.cgrp").data(isos, d => d).join("g")
      .attr("class", "cgrp")
      .attr("transform", d => `translate(${x0(d)},0)`)
      .style("cursor", "pointer")
      .on("click", (_, d) => window.awpriNav("/countries/" + d + ".html", "layer-" + d))
      .on("mousemove", (ev, d) => window.awpriProfile && window.awpriProfile.show(d, ev))
      .on("mouseleave", () => window.awpriProfile && window.awpriProfile.hide());
    groups.selectAll("rect").data(iso => ["L1", "L2", "L3"].map(l =>
      ({ l, v: panel[iso][year]?.[l] ?? 0 }))).join("rect")
      .attr("x", d => x1(d.l)).attr("width", x1.bandwidth())
      .attr("y", d => y(d.v)).attr("height", d => y(0) - y(d.v))
      .attr("fill", d => `rgba(${inkRGB()}, ${LAYER_ALPHA[d.l]})`);
  }

  /* ── change since the first panel year (diverging bars) ─────── */
  const TW = 960, TH = 330, TM = { top: 16, right: 10, bottom: 34, left: 46 };
  const trSvg = d3.select("#trendchart").append("svg").attr("viewBox", `0 0 ${TW} ${TH}`);
  const trG = trSvg.append("g");
  const trYAxis = trSvg.append("g").attr("class", "axis")
    .attr("transform", `translate(${TM.left},0)`);
  const trXAxis = trSvg.append("g").attr("class", "axis");

  function renderTrend(year) {
    const rows = meta.countries.map(c => ({
      iso: c.iso3,
      name: c.name,
      s0: panel[c.iso3][meta.first_year]?.A ?? 0,
      s1: panel[c.iso3][year]?.A ?? 0,
      change: (panel[c.iso3][year]?.A ?? 0) - (panel[c.iso3][meta.first_year]?.A ?? 0),
    })).sort((a, b) => b.change - a.change);
    const ext = Math.max(0.05, d3.max(rows, d => Math.abs(d.change)) * 1.15);
    const x = d3.scaleBand().domain(rows.map(d => d.iso))
      .range([TM.left, TW - TM.right]).padding(0.3);
    const y = d3.scaleLinear().domain([-ext, ext]).range([TH - TM.bottom, TM.top]);
    trYAxis.call(d3.axisLeft(y).ticks(5).tickSize(-(TW - TM.left - TM.right)));
    trXAxis.attr("transform", `translate(0,${TH - TM.bottom})`)
      .call(d3.axisBottom(x).tickFormat(iso => meta.iso2[iso] || iso).tickSize(0));
    // worsening = filled ink, improving = outlined (monochrome language)
    trG.selectAll("rect").data(rows, d => d.iso).join("rect")
      .attr("x", d => x(d.iso)).attr("width", x.bandwidth())
      .attr("y", d => d.change >= 0 ? y(d.change) : y(0))
      .attr("height", d => Math.abs(y(d.change) - y(0)))
      .attr("fill", d => d.change >= 0 ? `rgba(${inkRGB()}, 0.78)` : `rgba(${inkRGB()}, 0.10)`)
      .attr("stroke", `rgba(${inkRGB()}, 0.65)`)
      .attr("stroke-width", 0.8)
      .style("cursor", "pointer")
      .on("click", (_, d) => window.awpriNav("/countries/" + d.iso + ".html", "trend-" + d.iso))
      .on("mousemove", (ev, d) => window.awpriTip && window.awpriTip.show(
        `<b>${d.name}</b><span class="tip-body">` +
        `${meta.first_year}: ${d.s0.toFixed(3)} → ${year}: ${d.s1.toFixed(3)}<br>` +
        `change ${d.change >= 0 ? "+" : "−"}${Math.abs(d.change).toFixed(3)}, risk ` +
        `${d.change >= 0 ? "worsening" : "improving"}. ` +
        `${matchMedia("(hover: none), (pointer: coarse)").matches
          ? "Tap twice for the profile." : "Click for the profile."}</span>`, ev))
      .on("mouseleave", () => window.awpriTip && window.awpriTip.hide());
    document.getElementById("trend-note").textContent =
      `Change in overall AWPRI from ${meta.first_year} to ${year}. ` +
      `A filled bar marks risk worsening and an outlined bar marks risk ` +
      `improving. The bar is the difference between two years and not a fitted ` +
      `trend, and the trends page fits a trend. Hover for the national profile ` +
      `and click for the country page.`;
  }

  /* ── shared render ──────────────────────────────────────────── */
  function render() {
    const id = indexSel.value;
    const year = meta.years[+yrSlider.value];
    yrLabel.textContent = year;
    window.awpriYear = year;   // the profile card follows this year

    const scores = scoresAt(id, year);
    const vals = Object.values(scores);
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const t = v => hi > lo ? (v - lo) / (hi - lo) : 0.5;
    mapPaths
      .attr("stroke", `rgba(${inkRGB()}, 0.22)`)
      .attr("fill", d => scores[d.id] !== undefined
        ? ramp(t(scores[d.id])) : `rgba(${inkRGB()}, 0.045)`);
    document.getElementById("legend").textContent =
      `${Object.keys(scores).length} countries scored · ${labels[id]}, ${year} · ` +
      `scale 0 to 1, and a darker shade marks higher risk relative to peers in ` +
      `${year} · a grey country is not in the ${meta.n_countries}-country panel`;
    renderLayers(year);
    renderTrend(year);
  }

  indexSel.value = "A";
  yrSlider.min = 0; yrSlider.max = meta.years.length - 1;
  yrSlider.value = meta.years.length - 1;
  indexSel.addEventListener("change", render);
  yrSlider.addEventListener("input", render);
  addEventListener("awpri-theme", render);
  render();
})();
