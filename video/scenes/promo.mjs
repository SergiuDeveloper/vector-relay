// The promo for the front page, filmed on the live site: the judges account's real one-million-row run over Amazon
// reviews (mixed rules, calibration, rows per second), the Python live stream, and images, audio and video.
export const account = "judges@vector-relay.com";
export const poster = 2.2;

const PROJECT = "prj_08e5f650c34d";

const OPENING = `<h2 class="r">Good data is <span>the hard part.</span></h2>
    <p class="r">Millions of rows. Brittle scripts. Weeks of work.</p>`;

export async function setup(v) {
  // before filming: off the sign-in page, and the first card already up, so the first frame is the card
  await v.go(`/app/projects/${PROJECT}?tab=data`);
  await v.sleep(800);
  await v.vr("card", OPENING);
  await v.vr("reveal", ".r", 0);
  await v.sleep(900);
}

export default async function (v) {
  // 1 · the problem
  v.say(1); await v.done(200);

  // 2 · a million rows from the Hub
  await v.vr("card", `<div class="brand"><div class="r">{logo}</div><div class="word r">VectorRelay</div>
    <div class="tag r">Curate datasets in <b>plain language</b>.</div></div>`);
  await v.vr("reveal", ".r", 220);
  await v.sleep(1200);
  await v.vr("hide"); await v.vr("show");
  v.say(2);
  await v.cue("million");
  await v.vr("caption", "<b>1,000,000</b> Amazon reviews");
  await v.done(200); await v.vr("caption", null);

  // 3 · simple rules and judgment calls
  await v.vr("click", { text: "rules", tag: "button" }, 600);
  await v.sleep(600);
  v.say(3);
  await v.vr("scrollTo", "textarea", "center");
  await v.vr("highlight", "textarea");
  await v.cue("code");
  await v.vr("caption", "<b>At least 4 stars</b>: plain code, first");
  await v.cue("judgment");
  await v.vr("caption", "<b>Would recommend it to a friend</b>: a judgment call");
  await v.done(200); await v.vr("caption", null); await v.vr("clearHighlights");

  // 4 · the rules
  v.say(4);
  await v.vr("scrollTo", { text: "What will happen", tag: "div.font-semibold" }, "start");
  await v.vr("caption", "Rules you can <b>read and check</b>");
  await v.done(200); await v.vr("caption", null);

  // 5 · a time-lapse of the whole one-million-row run, drawn with the dashboard's own run card and chart styles. The
  // speeds are this run's: its calibration stretch, then its measured batches, repeated for the rows it hasn't reached.
  const job = (await v.api(`/api/projects/${PROJECT}/jobs`)).jobs[0];
  const measured = job.timeline.filter(t => t.speed != null).map(t => t.speed);
  const keptShare = job.kept / Math.max(1, job.rows_done);
  const upTo = job.rows_done;
  await v.vr("card", `<div class="r" style="width:900px;text-align:left">
    <div class="card p-5" style="margin-bottom:14px">
      <div class="flex items-center justify-between"><div class="flex items-center gap-3">
        <span class="badge" id="tl-badge" style="font-size:12px;padding:2px 8px;border-radius:999px;background:#eef2ff;color:#4338ca">running</span>
        <span class="text-sm text-ink-400" id="tl-phase">Calibrating to your rules</span></div>
        <span class="text-sm text-ink-400" id="tl-pct">0%</span></div>
      <div style="height:6px;border-radius:999px;background:#eceef2;margin:14px 0 6px;overflow:hidden"><div id="tl-bar" style="height:100%;width:0;background:#4f46e5"></div></div>
      <div class="text-xs text-ink-500"><span id="tl-rows">0</span> of 1,000,000 rows</div>
      <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-top:16px">
        <div class="card p-4"><div class="text-xs text-ink-500" style="text-transform:uppercase">Kept</div><div style="font-size:26px;font-weight:600" id="tl-kept">0</div></div>
        <div class="card p-4"><div class="text-xs text-ink-500" style="text-transform:uppercase">Rows processed</div><div style="font-size:26px;font-weight:600" id="tl-done">0</div></div>
        <div class="card p-4"><div class="text-xs text-ink-500" style="text-transform:uppercase">Dropped</div><div style="font-size:26px;font-weight:600" id="tl-drop">0</div></div></div>
    </div>
    <div class="card p-5"><div class="flex items-baseline justify-between"><div class="font-semibold">Processing speed, in rows a second</div>
      <div class="text-xs text-ink-500">Slow at first while calibrating to your rules, then faster.</div></div>
      <svg id="tl-svg" viewBox="0 0 860 200" style="width:100%;height:200px;margin-top:12px"></svg></div>
    <div class="text-xs text-ink-500" style="margin-top:8px">Time-lapse of the run: its first ${upTo.toLocaleString("en-US")} rows as measured, the rest at the same speeds.</div>
  </div>`);
  await v.vr("show", false);
  await v.vr("reveal", ".r", 200);
  v.say(5);
  await v.js(`(async () => {
    const measured = ${JSON.stringify(measured)}, keptShare = ${keptShare};
    // the run over time, one point per batch of 128 rows: calibration first (about 8 rows a second, as measured), then
    // the measured speeds; each batch takes 128 / speed seconds, so the slow start takes its real share of the time
    const calibRows = 7680, pts = [];
    let t = 0, rows = 0, k = 0;
    while (rows < 1e6) {
      const sp = rows < calibRows ? 6 + 5 * Math.abs(Math.sin(k * 1.7)) : measured[(k - calibRows / 128) % measured.length | 0];
      t += 128 / sp; rows += 128; k++;
      pts.push({ t, rows: Math.min(rows, 1e6), sp });
    }
    const total = t, sorted = measured.slice().sort((a, b) => a - b);
    const maxY = Math.ceil(sorted[Math.floor(sorted.length * 0.99)] * 1.15 / 50) * 50;
    const svg = document.getElementById("tl-svg"), W = 860, H = 200, L = 40, B = 22;
    const X = s => L + (W - L - 6) * s / total, Y = s => (H - B) - (H - B - 6) * Math.min(s, maxY) / maxY;
    let g = "";
    for (let val = 0; val <= maxY; val += 100) { const y = Y(val);
      g += '<line x1="' + L + '" x2="' + (W - 6) + '" y1="' + y + '" y2="' + y + '" stroke="#eceef2" stroke-dasharray="3 3"/>' +
           '<text x="' + (L - 6) + '" y="' + (y + 4) + '" text-anchor="end" font-size="11" fill="#667085">' + val + '</text>'; }
    const mins = total / 60, tick = mins > 60 ? 15 : 10;
    for (let m = 0; m <= mins; m += tick) g += '<text x="' + X(m * 60) + '" y="' + (H - 4) + '" text-anchor="middle" font-size="11" fill="#667085">' + m + ' min</text>';
    svg.innerHTML = g + '<path id="tl-area" fill="#4f46e5" fill-opacity="0.14"/><path id="tl-line" fill="none" stroke="#4f46e5" stroke-width="2"/>';
    const line = document.getElementById("tl-line"), area = document.getElementById("tl-area");
    const $ = id => document.getElementById(id), f = n => Math.round(n).toLocaleString("en-US");
    const T = 8200, t0 = performance.now(), step = Math.max(1, Math.floor(pts.length / 700));
    while (true) {
      const x = Math.min(1, (performance.now() - t0) / T), now = x * total;
      let n = 0; while (n < pts.length - 1 && pts[n].t < now) n++;
      let d = "";
      for (let i = 0; i <= n; i += (pts[i].rows < calibRows ? 1 : step)) d += (i ? "L" : "M") + X(pts[i].t).toFixed(1) + " " + Y(pts[i].sp).toFixed(1) + " ";
      line.setAttribute("d", d); area.setAttribute("d", d + "L" + X(pts[n].t).toFixed(1) + " " + (H - B) + " L" + X(pts[0].t).toFixed(1) + " " + (H - B) + " Z");
      const done = pts[n].rows;
      $("tl-rows").textContent = f(done); $("tl-done").textContent = f(done);
      $("tl-kept").textContent = f(done * keptShare); $("tl-drop").textContent = f(done * (1 - keptShare));
      $("tl-bar").style.width = (done / 1e4) + "%"; $("tl-pct").textContent = Math.floor(done / 1e4) + "%";
      $("tl-phase").textContent = done < calibRows ? "Calibrating to your rules" : x < 1 ? "Calibrated: faster with every row" : "Finished";
      if (x >= 1) { $("tl-badge").textContent = "done"; break; }
      await new Promise(r => requestAnimationFrame(r));
    }
    return true;
  })()`);
  await v.done(600);

  // 7 · live streams from Python
  await v.vr("card", `<div class="code r"><pre>import vector_relay as vr

client = vr.Client(api_key="vr_...")
live = vr.Live(client, "Support tickets",
    "Keep complaints about billing. Add the customer's mood.")

for row in live.run(ticket_stream()):
    model.train_on(row)      # kept rows, as they arrive</pre></div>
    <p class="r">Live data, from <b>Python</b></p>`);
  await v.vr("reveal", ".r", 260);
  v.say(7); await v.done(300);

  // 8 · images, audio and video
  await v.vr("card", `<h2 class="r">Text, images, <span>audio and video.</span></h2>
    <div class="pills r"><span class="pill">Photos: what they show</span><span class="pill">Recordings: what is said</span><span class="pill">Videos: frames and speech</span></div>`);
  await v.vr("reveal", ".r", 260);
  v.say(8); await v.done(300);

  // 9 · outro
  await v.vr("card", `<div class="brand"><div class="r">{logo}</div><div class="word r">VectorRelay</div>
    <div class="pills r"><span class="pill">Any Hugging Face dataset</span><span class="pill">Live streams from Python</span><span class="pill">Faster with every row</span></div>
    <div class="url r">vector-relay.com</div></div>`);
  await v.vr("reveal", ".r", 240);
  v.say(9); await v.done(2400);
}
