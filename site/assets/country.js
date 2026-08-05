/* Country profile: the observed AWPRI series plus the OLS trend extended to
   2030 with its prediction interval (d3, monochrome ink), and hover read-outs
   on the radar vertices and on the trajectory chart.

   Not a forecast in the time-series sense. Only 13 annual observations are
   available, which will not identify a fitted ARIMA, so what is drawn is a
   straight line through the observed points. Where the slope is not distinguishable from zero the chart
   says so and asserts no direction. */
(async function () {
  const iso3 = document.body.dataset.iso3;
  const [meta, panel, forecasts] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
    fetch("/data/forecasts.json").then(r => r.json()),
  ]);

  const cname = (meta.countries.find(c => c.iso3 === iso3) || {}).name || iso3;

  /* ── radar vertex tooltips (built-time SVG carries the data) ── */
  document.querySelectorAll(".radar-pt").forEach(c => {
    const html = `<b>${c.dataset.n} · ${c.dataset.label}</b>` +
      `<span class="tip-body">${cname}: ${c.dataset.score} · ` +
      `${meta.n_countries}-country mean: ${c.dataset.avg}<br>` +
      `a higher score means heavier animal use, weaker welfare governance, ` +
      `or research tilted further towards automation</span>`;
    c.addEventListener("mousemove", ev => window.awpriTip.show(html, ev));
    c.addEventListener("mouseleave", () => window.awpriTip.hide());
  });

  const inkRGB = () => getComputedStyle(document.documentElement)
    .getPropertyValue("--ink-rgb").trim();

  const hist = meta.years.map(y => ({ year: y, v: panel[iso3][y].A }));
  const fc = forecasts[iso3];
  const lastHist = hist[hist.length - 1];

  const W = 960, H = 380, M = { top: 18, right: 26, bottom: 40, left: 50 };
  const svg = d3.select("#traj-chart").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const x = d3.scaleLinear().domain([meta.first_year, 2030]).range([M.left, W - M.right]);
  const y = d3.scaleLinear().domain([0, 1]).range([H - M.bottom, M.top]);

  function render() {
    svg.selectAll("*").remove();
    const ink = inkRGB();
    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(0,${H - M.bottom})`)
      .call(d3.axisBottom(x).ticks(13).tickFormat(d3.format("d"))
        .tickSize(-(H - M.top - M.bottom)));
    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(${M.left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.left - M.right)));

    // marker for the last observed year
    svg.append("line")
      .attr("x1", x(meta.latest_year)).attr("x2", x(meta.latest_year))
      .attr("y1", y(0)).attr("y2", y(1))
      .attr("stroke", `rgba(${ink}, 0.35)`).attr("stroke-dasharray", "2 4");
    svg.append("text").attr("class", "axis-title")
      .attr("x", x(meta.latest_year) - 6).attr("y", M.top + 10)
      .attr("text-anchor", "end")
      .text(`last observed year (${meta.latest_year})`);

    const line = d3.line().x(d => x(d.year)).y(d => y(d.v));

    if (fc) {
      // prediction interval around the fitted line
      const band = fc.years.map((yy, i) => ({ year: yy, lo: fc.lo[i], hi: fc.hi[i] }));
      svg.append("path")
        .datum(band)
        .attr("fill", `rgba(${ink}, 0.08)`)
        .attr("d", d3.area().x(d => x(d.year)).y0(d => y(d.lo)).y1(d => y(d.hi)));
      // trend line (dashed), joined to the last observed point
      const fline = [{ year: lastHist.year, v: lastHist.v }]
        .concat(fc.years.map((yy, i) => ({ year: yy, v: fc.f[i] })));
      svg.append("path").datum(fline)
        .attr("fill", "none")
        .attr("stroke", `rgba(${ink}, ${fc.flat ? 0.34 : 0.80})`)
        .attr("stroke-width", 1.8).attr("stroke-dasharray", "6 4")
        .attr("d", line);
      if (fc.flat) {
        svg.append("text")
          .attr("x", x(2030)).attr("y", y(fc.f[fc.f.length - 1]) - 10)
          .attr("text-anchor", "end").attr("font-size", 12)
          .attr("fill", `rgba(${ink}, 0.55)`)
          .text("slope not distinguishable from zero");
      }
    }

    // historical line + markers
    svg.append("path").datum(hist)
      .attr("fill", "none")
      .attr("stroke", `rgba(${ink}, 0.85)`).attr("stroke-width", 2)
      .attr("d", line);
    svg.selectAll("circle.h").data(hist).join("circle")
      .attr("class", "h")
      .attr("cx", d => x(d.year)).attr("cy", d => y(d.v)).attr("r", 2.6)
      .attr("fill", `rgba(${ink}, 0.85)`);

    // full-surface hover read-out: nearest year, historical or forecast
    svg.append("rect")
      .attr("x", M.left).attr("y", M.top)
      .attr("width", W - M.left - M.right).attr("height", H - M.top - M.bottom)
      .attr("fill", "transparent")
      .on("mousemove", ev => {
        const [px] = d3.pointer(ev);
        const yr = Math.max(meta.first_year, Math.min(2030, Math.round(x.invert(px))));
        let html = null;
        if (yr <= meta.latest_year) {
          const d = panel[iso3][yr];
          if (d) html = `<b>${cname} · ${yr}</b><span class="tip-body">` +
            `AWPRI ${d.A.toFixed(3)} (observed)<br>` +
            `L1 ${d.L1.toFixed(3)} · L2 ${d.L2.toFixed(3)} · L3 ${d.L3.toFixed(3)}</span>`;
        } else if (fc) {
          const i = fc.years.indexOf(yr);
          if (i >= 0) html = `<b>${cname} · ${yr}</b><span class="tip-body">` +
            `AWPRI ${fc.f[i].toFixed(3)} (OLS trend` +
            `${fc.flat ? ", slope not distinguishable from zero" : ""})<br>` +
            `95% prediction interval ${fc.lo[i].toFixed(3)}–${fc.hi[i].toFixed(3)}<br>` +
            `slope ${fc.slope >= 0 ? "+" : ""}${fc.slope.toFixed(4)}/yr · ` +
            `p ${fc.p.toFixed(3)} · R² ${fc.r2.toFixed(2)}</span>`;
        }
        if (html) window.awpriTip.show(html, ev); else window.awpriTip.hide();
      })
      .on("mouseleave", () => window.awpriTip.hide());
  }

  render();
  addEventListener("awpri-theme", render);
})();
