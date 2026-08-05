/* Shared hover national-profile card (cloned from the CORDA dashboard's
   CountryCard): country name, AWPRI score + rank + archetype, and the three
   layer scores with mini bars. Works across every view, meaning the map, the
   charts and the ranking tables (any element carrying data-iso3). */
(async function () {
  const [meta, panel] = await Promise.all([
    fetch("/data/meta.json").then(r => r.json()),
    fetch("/data/panel.json").then(r => r.json()),
  ]);
  const byIso = Object.fromEntries(meta.countries.map(c => [c.iso3, c]));

  const card = document.createElement("div");
  card.className = "profile-card";
  document.body.appendChild(card);

  const year = () => window.awpriYear || meta.latest_year;

  function html(iso3) {
    const c = byIso[iso3];
    const y = year();
    const d = (panel[iso3] || {})[y];
    if (!c || !d) return `<div class="pc-head"><b>${iso3}</b><span>not in the AWPRI panel</span></div>`;
    const rank = (meta.ranks[y] || {})[iso3];
    const head = `AWPRI <b>${d.A.toFixed(3)}</b>` +
      (rank ? ` · #${rank} of ${meta.countries.length}` : "") + ` (${y}) · ${c.archetype}`;
    const rows = [["L1", meta.layers.L1, d.L1], ["L2", meta.layers.L2, d.L2],
                  ["L3", meta.layers.L3, d.L3]].map(([id, name, v]) =>
      `<div class="pc-row"><span class="pc-label">${id} · ${name}</span>` +
      `<span class="pc-bar"><span style="width:${(v * 100).toFixed(1)}%"></span></span>` +
      `<span class="pc-val">${v.toFixed(3)}</span></div>`).join("");
    return `<div class="pc-head"><b>${c.name}</b><span>${head}</span></div>${rows}`;
  }

  window.awpriProfile = {
    show(iso3, ev) { card.innerHTML = html(iso3); card.classList.add("on"); this.move(ev); },
    move(ev) {
      // shared viewport clamp (tip.js) keeps the card fully on-screen on
      // desktop and mobile alike; inline fallback replicates it
      if (window.awpriClamp) { window.awpriClamp(card, ev); return; }
      const pad = 12;
      const vw = document.documentElement.clientWidth;
      const vh = document.documentElement.clientHeight;
      const cw = card.offsetWidth, ch = card.offsetHeight;
      let x = ev.clientX + 16;
      if (x + cw + pad > vw) x = ev.clientX - cw - 16;
      x = Math.max(pad, Math.min(x, vw - cw - pad));
      let y = Math.min(ev.clientY - 12, vh - ch - pad);
      y = Math.max(pad, y);
      card.style.left = (x + window.scrollX) + "px";
      card.style.top = (y + window.scrollY) + "px";
    },
    hide() { card.classList.remove("on"); },
  };

  // touch: tapping elsewhere or scrolling dismisses the card (mouseleave
  // never fires reliably on touch screens)
  document.addEventListener("touchstart", () => window.awpriProfile.hide(),
    { passive: true, capture: true });
  addEventListener("scroll", () => {
    if (matchMedia("(hover: none), (pointer: coarse)").matches)
      window.awpriProfile.hide();
  }, { passive: true });

  document.querySelectorAll("[data-iso3]").forEach(el => {
    if (el.tagName === "BODY") return;
    el.addEventListener("mousemove", ev => window.awpriProfile.show(el.dataset.iso3, ev));
    el.addEventListener("mouseleave", () => window.awpriProfile.hide());
  });
})();
