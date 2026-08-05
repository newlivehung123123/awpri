/* Rankings page: year-switchable full table, rendered from panel.json.
   Same sortable-header behaviour and data-iso3 hover cards as GAID. */
(async function () {
  const [meta, panel, forecasts] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
    fetch("/data/forecasts.json").then(r => r.json()),
  ]);

  const yearSel = document.getElementById("rank-year");
  meta.years.slice().reverse().forEach(y => {
    const o = document.createElement("option");
    o.value = y; o.textContent = y;
    yearSel.appendChild(o);
  });

  const f3 = v => v === undefined || v === null ? "–" : v.toFixed(3);

  function render() {
    const year = +yearSel.value;
    window.awpriYear = year;
    const rows = meta.countries.map(c => ({
      ...c,
      d: panel[c.iso3][year],
      fc: forecasts[c.iso3] ? forecasts[c.iso3].f[forecasts[c.iso3].years.indexOf(2030)] : null,
      flat: forecasts[c.iso3] ? forecasts[c.iso3].flat : true,
      slope: forecasts[c.iso3] ? forecasts[c.iso3].slope : null,
    })).filter(r => r.d).sort((a, b) => b.d.A - a.d.A);

    document.getElementById("rank-title").textContent = `Rankings, ${year}`;
    const tb = document.querySelector("#rank-table tbody");
    tb.innerHTML = rows.map((r, i) =>
      `<tr data-iso3="${r.iso3}"><td class="rank num">#${i + 1}</td>` +
      `<td><a href="/countries/${r.iso3}.html">${r.name}</a></td>` +
      `<td class="num">${f3(r.d.A)}</td><td class="num">${f3(r.d.L1)}</td>` +
      `<td class="num">${f3(r.d.L2)}</td><td class="num">${f3(r.d.L3)}</td>` +
      `<td>${r.archetype}</td>` +
      `<td class="num">${r.flat ? "flat" : f3(r.fc) + (r.slope > 0 ? " \u2191" : " \u2193")}</td></tr>`).join("");

    tb.querySelectorAll("[data-iso3]").forEach(el => {
      el.addEventListener("mousemove", ev => window.awpriProfile &&
        window.awpriProfile.show(el.dataset.iso3, ev));
      el.addEventListener("mouseleave", () => window.awpriProfile &&
        window.awpriProfile.hide());
    });

    // downloadable CSV of exactly this year's table
    const esc = s => /[",]/.test(s) ? '"' + s.replace(/"/g, '""') + '"' : s;
    const csv = ["rank,country_iso2,country_name,year,AWPRI_score,L1_score,L2_score," +
                 "L3_score,cluster_group,ols_2030,slope_per_year,slope_flat_at_5pc"]
      .concat(rows.map((r, i) =>
        [i + 1, r.iso2, esc(r.name), year, r.d.A, r.d.L1, r.d.L2, r.d.L3,
         esc(r.archetype), r.fc ?? "", r.slope ?? "", r.flat].join(",")))
      .join("\n");
    const dl = document.getElementById("rank-download");
    if (dl) {
      if (dl.dataset.url) URL.revokeObjectURL(dl.dataset.url);
      const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
      dl.href = url;
      dl.dataset.url = url;
      dl.download = `awpri_rankings_${year}.csv`;
      dl.textContent = `Download this table (CSV, ${year})`;
    }
  }

  document.querySelectorAll("#rank-table th").forEach((th, i) =>
    th.addEventListener("click", () => {
      const tb = th.closest("table").querySelector("tbody");
      const asc = th.dataset.asc !== "true"; th.dataset.asc = asc;
      [...tb.rows].sort((a, b) => {
        const av = a.cells[i].innerText.replace(/[#,↑↓]/g, "").trim();
        const bv = b.cells[i].innerText.replace(/[#,↑↓]/g, "").trim();
        const an = parseFloat(av), bn = parseFloat(bv);
        const cmp = isNaN(an) || isNaN(bn) ? av.localeCompare(bv) : an - bn;
        return asc ? cmp : -cmp;
      }).forEach(r => tb.appendChild(r));
    }));

  yearSel.value = meta.latest_year;
  yearSel.addEventListener("change", render);
  render();
})();
