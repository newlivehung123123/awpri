/* Shared compact tooltip (same .profile-card.tip-sm language as the gaid
   evaluations page). Any chart can call awpriTip.show(html, ev) on
   mousemove and awpriTip.hide() on mouseleave.

   Also provides awpriNav(url, key): on desktop it navigates immediately;
   on touch devices (no hover) the FIRST tap only reveals the popup and a
   quick second tap on the same target navigates. */
(function () {
  const el = document.createElement("div");
  el.className = "profile-card tip-sm";
  function attach() { if (!el.isConnected) document.body.appendChild(el); }
  if (document.body) attach();
  else addEventListener("DOMContentLoaded", attach);

  const isCoarse = () =>
    matchMedia("(hover: none), (pointer: coarse)").matches;

  // shared viewport clamp used by both popups (tooltip + profile card):
  // the popup always stays `pad` px inside the screen edges
  function clampToViewport(node, ev, pad) {
    pad = pad || 12;
    const vw = document.documentElement.clientWidth;
    const vh = document.documentElement.clientHeight;
    const cw = node.offsetWidth, ch = node.offsetHeight;
    let x = ev.clientX + 14;
    if (x + cw + pad > vw) x = ev.clientX - cw - 14;   // flip to the left
    x = Math.max(pad, Math.min(x, vw - cw - pad));
    let y = Math.min(ev.clientY - 10, vh - ch - pad);   // never past the bottom
    y = Math.max(pad, y);                               // never past the top
    node.style.left = (x + window.scrollX) + "px";
    node.style.top = (y + window.scrollY) + "px";
  }
  window.awpriClamp = clampToViewport;

  window.awpriTip = {
    show(html, ev) { attach(); el.innerHTML = html; el.classList.add("on"); this.move(ev); },
    move(ev) { clampToViewport(el, ev); },
    hide() { el.classList.remove("on"); },
  };

  // touch: tapping elsewhere or scrolling dismisses the tooltip (mouseleave
  // never fires reliably on touch screens)
  document.addEventListener("touchstart", () => window.awpriTip.hide(),
    { passive: true, capture: true });
  addEventListener("scroll", () => { if (isCoarse()) window.awpriTip.hide(); },
    { passive: true });

  /* tap-to-peek, double-tap-to-open navigation for chart elements */
  let lastKey = null, lastT = 0;
  window.awpriNav = function (url, key) {
    key = key || url;
    if (!isCoarse()) { location.href = url; return; }
    const now = Date.now();
    if (key === lastKey && now - lastT < 700) { location.href = url; return; }
    lastKey = key; lastT = now;   // first tap: the popup (already shown) is the answer
  };
})();
