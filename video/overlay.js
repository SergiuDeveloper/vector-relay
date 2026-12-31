// Cards, captions and a pointer, injected into the live site by video/engine.mjs and driven step by step from a
// scene, in time with the narration. Everything a scene does goes through window.VR.
(() => {
  if (window.VR) return;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const el = (tag, id) => { const e = document.createElement(tag); e.id = id; document.body.appendChild(e); return e; };
  const ov = el("div", "vr-ov"), cap = el("div", "vr-cap"), cur = el("div", "vr-cur");
  cur.innerHTML = `<svg viewBox="0 0 24 24"><path d="M3 2l17 10-7.5 1.6L9 21z" fill="#101828" stroke="#fff" stroke-width="1.5" stroke-linejoin="round"/></svg><div class="ring"></div>`;
  let x = innerWidth * .62, y = innerHeight * .64;

  const LOGO = `<svg viewBox="0 0 64 64"><defs><linearGradient id="vr-video-logo" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
    <stop offset="0" stop-color="#6366f1"/><stop offset="1" stop-color="#4338ca"/></linearGradient></defs>
    <rect width="64" height="64" rx="15" fill="url(#vr-video-logo)"/><path d="M38.5 17H48L36.5 47H27z" fill="#fff" fill-opacity=".62"/><path d="M16 17h9.5L37 47h-9.5z" fill="#fff"/></svg>`;

  // the element to act on: a CSS selector, an element, or { text, tag } for a button or link by its label
  const find = t => {
    if (!t) return null;
    if (t instanceof Element) return t;
    if (typeof t === "string") return document.querySelector(t);
    const want = t.text.toLowerCase();
    return [...document.querySelectorAll(t.tag || "button, a, [role=tab]")].find(e => e.offsetParent && e.textContent.trim().toLowerCase().includes(want));
  };
  const reveal = async (sel, gap = 160) => {
    for (const e of ov.querySelectorAll(sel)) { e.classList.add("in"); await sleep(gap); }
  };
  // React keeps inputs' values itself: set them through the native setter so it sees the change
  const setValue = (e, v) => {
    const proto = e instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value").set.call(e, v);
    e.dispatchEvent(new Event("input", { bubbles: true }));
  };

  window.VR = {
    LOGO, find, reveal, sleep,
    async card(html) {
      const old = ov.querySelector(".vr-card");
      if (old && ov.classList.contains("on")) { old.classList.add("out"); await sleep(420); }
      ov.innerHTML = `<div class="vr-card">${html.replaceAll("{logo}", LOGO)}</div>`;
      ov.classList.add("on");
      await sleep(80);
    },
    async hide() { ov.classList.remove("on"); await sleep(720); },
    caption(html) { if (html) { cap.innerHTML = html; cap.classList.add("on"); } else cap.classList.remove("on"); },
    highlight(t, on = true) { const e = find(t); if (e) e.classList.toggle("vr-hl", on); },
    clearHighlights() { document.querySelectorAll(".vr-hl").forEach(e => e.classList.remove("vr-hl")); },
    exists(t) { return !!find(t); },

    // the pointer
    show(on = true) { cur.classList.toggle("on", on); },
    async move(t, ms = 700) {
      let tx, ty;
      if (Array.isArray(t)) [tx, ty] = t;
      else { const r = find(t).getBoundingClientRect(); tx = r.left + Math.min(r.width / 2, 80); ty = r.top + Math.min(r.height / 2, 28); }
      const fx = x, fy = y, t0 = performance.now();
      await new Promise(ok => { const step = now => {
        const k = Math.min(1, (now - t0) / ms), s = k < .5 ? 2 * k * k : 1 - (-2 * k + 2) ** 2 / 2;
        x = fx + (tx - fx) * s; y = fy + (ty - fy) * s; cur.style.transform = `translate(${x - 4}px, ${y - 3}px)`;
        k < 1 ? requestAnimationFrame(step) : ok(); }; requestAnimationFrame(step); });
    },
    async click(t, ms = 700) {
      const e = find(t);
      if (!e) throw new Error(`nothing to click: ${JSON.stringify(t)}`);
      e.scrollIntoView({ block: "nearest", behavior: "smooth" }); await sleep(250);
      await this.move(e, ms); cur.classList.remove("click"); void cur.offsetWidth; cur.classList.add("click"); await sleep(140);
      e.focus?.(); e.click();
    },
    async type(t, text, ms = 32) {
      const e = find(t); e.focus(); setValue(e, "");
      let v = "";
      for (const ch of text) { v += ch; setValue(e, v); await sleep(ch === " " ? ms * .6 : ms); }
    },
    async scrollTo(t, block = "center") { find(t).scrollIntoView({ behavior: "smooth", block }); await sleep(800); },
    async scrollBy(px) { scrollBy({ top: px, behavior: "smooth" }); await sleep(800); },
  };
})();
