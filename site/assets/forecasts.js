/* Forecasts page: multi-country overlay (up to 6, ink-alpha series with
   direct ISO2 end-labels, added via a compact dropdown) + 2030
   projected-rankings dumbbell. Hover anywhere on either chart for exact
   values. Monochrome ink throughout. */
(async function () {
  const [meta, panel, forecasts] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
    fetch("/data/forecasts.json").then(r => r.json()),
  ]);

  const inkRGB = () => getComputedStyle(document.documentElement)
    .getPropertyValue("--ink-rgb").trim();
  const iso2 = iso3 => meta.iso2[iso3] || iso3;
  const nameOf = iso3 => (meta.countries.find(c => c.iso3 === iso3) || {}).name || iso3;
  /* House style: numbers below 10 are written out, and no sentence opens
     with a digit. */
  const WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six",
                 "Seven", "Eight", "Nine"];
  const word = n => n < 10 ? WORDS[n] : String(n);

  let selected = ["CHN", "VNM", "BRA", "USA", "GBR", "AUS"];
  let showCI = true;
  const ALPHAS = [0.9, 0.72, 0.56, 0.42, 0.3, 0.22];

  /* ── compact country picker: dropdown adds, chip × removes ──── */
  const addSel = document.getElementById("fc-add");
  meta.countries.slice().sort((a, b) => a.name.localeCompare(b.name)).forEach(c => {
    const o = document.createElement("option");
    o.value = c.iso3; o.textContent = c.name;
    addSel.appendChild(o);
  });
  addSel.addEventListener("change", () => {
    const iso3 = addSel.value;
    addSel.value = "";
    if (!iso3 || selected.includes(iso3)) return;
    if (selected.length >= 6) selected.shift();   // oldest makes room
    selected.push(iso3);
    sync();
  });

  const chipHost = document.getElementById("fc-selected");
  function renderChips() {
    chipHost.innerHTML = "";
    selected.forEach(iso3 => {
      const b = document.createElement("button");
      b.className = "chip on";
      b.innerHTML = `${iso2(iso3)} · ${nameOf(iso3)}<span class="rm">×</span>`;
      b.title = "Remove " + nameOf(iso3);
      b.addEventListener("click", () => {
        selected = selected.filter(s => s !== iso3);
        sync();
      });
      chipHost.appendChild(b);
    });
  }

  const ciBtn = document.getElementById("fc-ci");
  ciBtn.addEventListener("click", () => { showCI = !showCI; sync(); });

  function sync() {
    renderChips();
    ciBtn.classList.toggle("on", showCI);
    renderOverlay();
  }

  /* ── overlay chart ──────────────────────────────────────────── */
  const W = 960, H = 450, M = { top: 18, right: 44, bottom: 40, left: 50 };
  const svg = d3.select("#fc-overlay").append("svg").attr("viewBox", `0 0 ${W} ${H}`);
  const x = d3.scaleLinear().domain([meta.first_year, 2030]).range([M.left, W - M.right]);
  const y = d3.scaleLinear().domain([0, 1]).range([H - M.bottom, M.top]);

  function valueAt(iso3, yr) {
    if (yr <= meta.latest_year) {
      const d = panel[iso3][yr];
      return d ? { v: d.A, type: "historical" } : null;
    }
    const fc = forecasts[iso3];
    if (!fc) return null;
    const i = fc.years.indexOf(yr);
    return i >= 0 ? { v: fc.f[i], type: "forecast", lo: fc.lo[i], hi: fc.hi[i] } : null;
  }

  function renderOverlay() {
    svg.selectAll("*").remove();
    const ink = inkRGB();
    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(0,${H - M.bottom})`)
      .call(d3.axisBottom(x).ticks(13).tickFormat(d3.format("d"))
        .tickSize(-(H - M.top - M.bottom)));
    svg.append("g").attr("class", "axis")
      .attr("transform", `translate(${M.left},0)`)
      .call(d3.axisLeft(y).ticks(5).tickSize(-(W - M.left - M.right)));
    svg.append("line")
      .attr("x1", x(meta.latest_year)).attr("x2", x(meta.latest_year))
      .attr("y1", y(0)).attr("y2", y(1))
      .attr("stroke", `rgba(${ink}, 0.35)`).attr("stroke-dasharray", "2 4");

    const line = d3.line().x(d => d[0]).y(d => d[1]);
    selected.forEach((iso3, i) => {
      const a = ALPHAS[i] ?? 0.2;
      const hist = meta.years.map(yy => [x(yy), y(panel[iso3][yy].A)]);
      const fc = forecasts[iso3];
      if (showCI && fc) {
        svg.append("path")
          .datum(fc.years.map((yy, k) => ({ year: yy, lo: fc.lo[k], hi: fc.hi[k] })))
          .attr("fill", `rgba(${ink}, 0.055)`)
          .attr("d", d3.area().x(d => x(d.year)).y0(d => y(d.lo)).y1(d => y(d.hi)));
      }
      svg.append("path").attr("fill", "none")
        .attr("stroke", `rgba(${ink}, ${a})`).attr("stroke-width", 1.9)
        .attr("d", line(hist));
      if (fc) {
        const fl = [[x(meta.latest_year), y(panel[iso3][meta.latest_year].A)]]
          .concat(fc.years.map((yy, k) => [x(yy), y(fc.f[k])]));
        svg.append("path").attr("fill", "none")
          .attr("stroke", `rgba(${ink}, ${fc.flat ? a * 0.45 : a})`)
          .attr("stroke-width", 1.9)
          .attr("stroke-dasharray", fc.flat ? "2 4" : "6 4")
          .attr("d", line(fl));
        const endV = fc.f[fc.f.length - 1];
        svg.append("text")
          .attr("x", x(2030) + 5).attr("y", y(endV) + 4)
          .attr("fill", `rgba(${ink}, ${Math.max(a, 0.55)})`)
          .attr("font-size", 11).attr("font-weight", 600)
          .style("font-family", "var(--serif)")
          .text(iso2(iso3));
      }
    });

    // full-surface hover: nearest (country, year) point under the cursor
    svg.append("rect")
      .attr("x", M.left).attr("y", M.top)
      .attr("width", W - M.left - M.right).attr("height", H - M.top - M.bottom)
      .attr("fill", "transparent")
      .on("mousemove", ev => {
        if (!selected.length) return;
        const [px, py] = d3.pointer(ev);
        const yr = Math.max(meta.first_year, Math.min(2030, Math.round(x.invert(px))));
        let best = null;
        selected.forEach(iso3 => {
          const d = valueAt(iso3, yr);
          if (d && (!best || Math.abs(y(d.v) - py) < Math.abs(y(best.v) - py))) {
            best = { iso3, ...d };
          }
        });
        if (!best) { window.awpriTip.hide(); return; }
        const f = forecasts[best.iso3];
        const ci = best.type === "forecast"
          ? `<br>95% prediction interval ${best.lo.toFixed(3)}–${best.hi.toFixed(3)}` +
            (f && f.flat ? "<br>slope not distinguishable from zero" : "")
          : "";
        const kind = best.type === "forecast" ? "OLS trend" : "observed";
        window.awpriTip.show(
          `<b>${nameOf(best.iso3)} · ${yr}</b><span class="tip-body">` +
          `AWPRI ${best.v.toFixed(3)} (${kind})${ci}</span>`, ev);
      })
      .on("mouseleave", () => window.awpriTip.hide());

    document.getElementById("fc-note").textContent =
      `${word(selected.length)} of the ${meta.n_countries} countries are shown. ` +
      `Six is the maximum, and adding a seventh replaces the oldest pick. A ` +
      `solid line is the observed AWPRI and a dashed line is an ordinary least ` +
      `squares trend through the observed points, extended to 2030` +
      `${showCI ? ". A shaded band is the 95% prediction interval around that " +
                  "trend" : ""}. A country whose slope is not distinguishable ` +
      `from zero is drawn faint, and for that country the line carries no ` +
      `information about direction. Point anywhere on the chart for exact ` +
      `values. Line intensity follows selection order.`;
  }

  /* ── 2030 dumbbell ──────────────────────────────────────────── */
  const rows = meta.countries.map(c => {
    const fc = forecasts[c.iso3];
    return {
      iso3: c.iso3,
      now: panel[c.iso3][meta.latest_year].A,
      fc30: fc ? fc.f[fc.years.indexOf(2030)] : null,
      flat: fc ? fc.flat : true,
      slope: fc ? fc.slope : null,
      p: fc ? fc.p : null,
    };
  }).filter(r => r.fc30 !== null).sort((a, b) => b.fc30 - a.fc30);

  const DW = 960, DH = 640, DM = { top: 28, right: 30, bottom: 40, left: 118 };
  const dsvg = d3.select("#fc-dumbbell").append("svg").attr("viewBox", `0 0 ${DW} ${DH}`);
  const dx = d3.scaleLinear().domain([0, 1]).range([DM.left, DW - DM.right]);
  const dy = d3.scaleBand().domain(rows.map(r => r.iso3))
    .range([DM.top, DH - DM.bottom]).padding(0.4);

  function renderDumbbell() {
    dsvg.selectAll("*").remove();
    const ink = inkRGB();
    dsvg.append("g").attr("class", "axis")
      .attr("transform", `translate(0,${DH - DM.bottom})`)
      .call(d3.axisBottom(dx).ticks(5).tickSize(-(DH - DM.top - DM.bottom)));
    dsvg.append("g").attr("class", "axis")
      .attr("transform", `translate(${DM.left},0)`)
      .call(d3.axisLeft(dy).tickFormat(iso3 => nameOf(iso3)).tickSize(0));

    const g = dsvg.selectAll("g.row").data(rows).join("g").attr("class", "row")
      .style("cursor", "pointer");
    const cy = d => dy(d.iso3) + dy.bandwidth() / 2;
    // full-width invisible hit area so pointing anywhere on the row works
    g.append("rect")
      .attr("x", 0).attr("y", d => dy(d.iso3) - dy.bandwidth() * 0.35)
      .attr("width", DW - DM.right).attr("height", dy.bandwidth() * 1.7)
      .attr("fill", "transparent");
    g.append("line")
      .attr("x1", d => dx(d.now)).attr("x2", d => dx(d.fc30))
      .attr("y1", cy).attr("y2", cy)
      .attr("stroke", `rgba(${ink}, 0.55)`).attr("stroke-width", 1.4)
      .attr("stroke-dasharray", "3 3");
    // observed value in the latest year, drawn as a hollow circle
    g.append("circle")
      .attr("cx", d => dx(d.now)).attr("cy", cy).attr("r", 5.5)
      .attr("fill", "var(--bg)")
      .attr("stroke", `rgba(${ink}, 0.75)`).attr("stroke-width", 1.6);
    // the trend line at 2030, drawn as a filled diamond, faint where the slope is flat
    g.append("path")
      .attr("transform", d => `translate(${dx(d.fc30)},${cy(d)})`)
      .attr("d", "M0,-6 L6,0 L0,6 L-6,0 Z")
      .attr("fill", d => `rgba(${ink}, ${d.flat ? 0.3 : 0.85})`);

    const openHint = matchMedia("(hover: none), (pointer: coarse)").matches
      ? "Tap twice for the country profile." : "Click for the country profile.";
    g.on("click", (_, d) => window.awpriNav("/countries/" + d.iso3 + ".html", "db-" + d.iso3))
      .on("mousemove", (ev, d) => {
        const delta = d.fc30 - d.now;
        const dir = d.flat
          ? `slope not distinguishable from zero (p ${d.p.toFixed(2)}), so the ` +
            `line carries no direction`
          : `${delta >= 0 ? "+" : "\u2212"}${Math.abs(delta).toFixed(3)} on the ` +
            `trend, ${delta >= 0 ? "rising" : "falling"}`;
        window.awpriTip.show(
          `<b>${nameOf(d.iso3)}</b><span class="tip-body">` +
          `${meta.latest_year} observed: ${d.now.toFixed(3)}<br>` +
          `2030 on the OLS trend: ${d.fc30.toFixed(3)}<br>${dir}<br>` +
          `${openHint}</span>`, ev);
      })
      .on("mouseleave", () => window.awpriTip.hide());
  }

  renderDumbbell();
  addEventListener("awpri-theme", () => { renderOverlay(); renderDumbbell(); });
  sync();
})();
