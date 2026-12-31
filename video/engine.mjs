// The VectorRelay video engine: films a scene (video/scenes/<name>.mjs) on the live site in headless Chrome, with a
// pointer that really clicks and types, in time with the narration (video/build/<name>/audio, from narrate.py), and
// mixes voice and music (video/build/music.mp3, from music.py) into one MP4.
//
// Usage: node video/engine.mjs <name>          Output: video/build/<name>/<name>.mp4 and a poster .jpg
// Env:   SITE (default https://vector-relay.com), VIDEO_EMAIL (the account the scene signs in to),
//        VIDEO_PASSWORD (default: the Keychain's VECTOR_RELAY_JUDGE_PASSWORD; never printed)
//
// A scene is `export default async function (v) { ... }` using the helpers on `v` below. Waits that would bore the
// viewer (a dataset loading, a long run) go inside `v.cut(async () => ...)`: they are cut out of the video.
import { spawn, execFileSync } from "node:child_process";
import { mkdtempSync, mkdirSync, writeFileSync, readFileSync, rmSync, existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const NAME = process.argv[2];
if (!NAME) { console.error("usage: node video/engine.mjs <scene name>"); process.exit(2); }
const CHROME = process.env.CHROME || "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const SITE = (process.env.SITE || "https://vector-relay.com").replace(/\/$/, "");
const W = 1120, H = 630, SCALE = 1920 / 1120, FPS = 30, PORT = 9340 + Math.floor(Math.random() * 50);
const BUILD = join(HERE, "build", NAME), AUDIO = join(BUILD, "audio");
const sleep = ms => new Promise(r => setTimeout(r, ms));
const length = f => Number(execFileSync("ffprobe", ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", f]).toString());
const norm = w => String(w).toLowerCase().replace(/[^a-z0-9]/g, "");
const secret = name => process.env[name] || execFileSync("security", ["find-generic-password", "-s", name, "-w"]).toString().trim();

const scene = await import(pathToFileURL(join(HERE, "scenes", `${NAME}.mjs`)).href);
const work = mkdtempSync(join(tmpdir(), "vr-video-")), frames = join(work, "f");
mkdirSync(frames);
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${join(work, "profile")}`,
  "--hide-scrollbars", "--mute-audio", `--window-size=${W},${H}`, "--no-first-run", "--force-color-profile=srgb", "about:blank"], { stdio: "ignore" });

try {
  let tabs;
  for (let i = 0; i < 60 && !tabs; i++) { await sleep(200); tabs = await fetch(`http://127.0.0.1:${PORT}/json/list`).then(r => r.json()).catch(() => null); }
  const ws = new WebSocket(tabs.find(t => t.type === "page").webSocketDebuggerUrl);
  await new Promise(r => ws.onopen = r);
  let id = 0; const wait = new Map(), shots = [];
  const send = (method, params = {}) => new Promise(r => { wait.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
  ws.onmessage = e => {
    const m = JSON.parse(e.data);
    if (m.id && wait.has(m.id)) { wait.get(m.id)(m.result ?? m.error); wait.delete(m.id); }
    if (m.method === "Page.screencastFrame") {
      const f = join(frames, `${String(shots.length).padStart(6, "0")}.jpg`);
      writeFileSync(f, Buffer.from(m.params.data, "base64"));
      shots.push({ f, t: m.params.metadata.timestamp });
      send("Page.screencastFrameAck", { sessionId: m.params.sessionId });
    }
  };
  const js = async expr => {
    const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
    if (r?.exceptionDetails) throw new Error(`page: ${r.exceptionDetails.exception?.description || r.exceptionDetails.text}`);
    return r?.result?.value;
  };
  const until = async (expr, ms = 180e3) => {
    const t0 = Date.now();
    while (!(await js(expr).catch(() => false))) { if (Date.now() - t0 > ms) throw new Error(`timed out waiting for: ${expr}`); await sleep(200); }
  };

  // the overlay on every page, and nothing on screen that only the video's own account would show
  const css = readFileSync(join(HERE, "overlay.css"), "utf8"), overlay = readFileSync(join(HERE, "overlay.js"), "utf8");
  const boot = `(() => { const go = () => {
      const s = document.createElement("style"); s.textContent = ${JSON.stringify(css)}; document.head.appendChild(s);
      ${overlay}
      const hide = () => document.querySelectorAll("div").forEach(d => { if (d.firstElementChild?.textContent === "Guest access") d.style.display = "none"; });
      new MutationObserver(hide).observe(document.body, { childList: true, subtree: true }); hide();
    }; document.readyState === "loading" ? addEventListener("DOMContentLoaded", go) : go(); })();`;
  await send("Page.enable"); await send("Runtime.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: SCALE, mobile: false });
  await send("Emulation.setEmulatedMedia", { features: [{ name: "prefers-color-scheme", value: "light" }, { name: "prefers-reduced-motion", value: "no-preference" }] });
  await send("Page.addScriptToEvaluateOnNewDocument", { source: boot });

  const go = async path => {
    await send("Page.navigate", { url: SITE + path });
    await until(`document.readyState === "complete" && !!window.VR && !!document.querySelector("#root > *")`, 60e3);
    await sleep(500);
  };
  await go("/login");
  const email = process.env.VIDEO_EMAIL || scene.account || "video@vector-relay.com";
  const status = await js(`fetch("/api/auth/login", { method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email: ${JSON.stringify(email)}, name: "VectorRelay", password: ${JSON.stringify(secret(process.env.VIDEO_PASSWORD ? "VIDEO_PASSWORD" : "VECTOR_RELAY_JUDGE_PASSWORD"))} }) }).then(r => r.status)`);
  if (status !== 200) throw new Error(`sign-in failed: ${status}`);

  // narration, cues and cuts on one clock
  const clips = [], cuts = [];
  let clip = null, t0 = 0;
  const v = {
    site: SITE, js, until, sleep, go,
    vr: (method, ...args) => js(`VR.${method}(${args.map(a => JSON.stringify(a)).join(", ")})`),
    api: (path, opts = {}) => js(`fetch(${JSON.stringify(path)}, ${JSON.stringify({ headers: { "Content-Type": "application/json" }, ...opts })}).then(r => r.json())`),
    route: async path => { await js(`history.pushState({}, "", ${JSON.stringify(path)}); dispatchEvent(new PopStateEvent("popstate")); true`); await sleep(700); },
    say(n) {
      const words = JSON.parse(readFileSync(join(AUDIO, `v${n}.json`), "utf8"));
      clip = { n, at: Date.now(), words, wi: 0, dur: length(join(AUDIO, `v${n}.mp3`)) };
      clips.push({ n, at: clip.at });
      console.log(`v${n} at ${((clip.at - t0) / 1000).toFixed(1)} s`);
    },
    async cue(w) {   // wait until the narration reaches this word
      const k = norm(w); let i = clip.wi; while (i < clip.words.length && clip.words[i].w !== k) i++;
      if (i >= clip.words.length) { console.warn(`v${clip.n}: no cue word "${w}"`); return; }
      clip.wi = i + 1;
      const ms = clip.at + clip.words[i].t * 1000 - Date.now(); if (ms > 0) await sleep(ms);
    },
    async done(after = 150) { const ms = clip.at + clip.dur * 1000 - Date.now(); if (ms > 0) await sleep(ms); await sleep(after); },
    async cut(fn) { const a = Date.now(); const r = await fn(); await sleep(200); cuts.push([a, Date.now()]); return r; },
  };

  if (scene.setup) await scene.setup(v);   // before filming: e.g. create the project the scene opens
  await send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: 1920, maxHeight: 1080, everyNthFrame: 1 });
  t0 = Date.now();
  await sleep(300);
  await scene.default(v);
  await send("Page.stopScreencast");
  ws.close();

  // ---- frames and sound on one clock, with the cut-out waits removed
  const cutBefore = ms => cuts.reduce((s, [a, b]) => s + Math.max(0, Math.min(ms, b) - a), 0);
  const map = ms => (ms - t0 - cutBefore(ms)) / 1000;
  const inCut = ms => cuts.some(([a, b]) => ms > a && ms < b);
  const last = clips.at(-1), end = map(last.at) + length(join(AUDIO, `v${last.n}.mp3`)) + 2.2;
  const kept = shots.map(s => ({ ...s, v: map(s.t * 1000) })).filter(s => !inCut(s.t * 1000) && s.v >= 0 && s.v < end);
  let list = "";
  kept.forEach((s, i) => { list += `file '${s.f}'\nduration ${Math.max(0.001, (kept[i + 1]?.v ?? end) - s.v).toFixed(4)}\n`; });
  list += `file '${kept.at(-1).f}'\n`;
  writeFileSync(join(work, "frames.txt"), list);

  const inputs = [], mix = [];
  clips.forEach((c, i) => {
    inputs.push("-i", join(AUDIO, `v${c.n}.mp3`));
    const ms = Math.round(map(c.at) * 1000);
    mix.push(`[${i + 1}:a]adelay=${ms}|${ms}[a${i}]`);
  });
  let filter = mix.join(";") + ";" + clips.map((_, i) => `[a${i}]`).join("") + `amix=inputs=${clips.length}:normalize=0:dropout_transition=0,apad`;
  const music = join(HERE, "build", "music.mp3");
  if (existsSync(music)) {   // a soft music bed, ducked under the voice, fading in and out
    const n = clips.length + 1;
    inputs.push("-stream_loop", "-1", "-i", music);
    filter += `,asplit=2[v][key];[${n}:a]volume=0.22,afade=t=in:d=1.2,afade=t=out:st=${(end - 3).toFixed(2)}:d=3,atrim=0:${end.toFixed(2)}[m];`
      + `[m][key]sidechaincompress=threshold=0.04:ratio=5:attack=40:release=600[md];[v][md]amix=inputs=2:normalize=0:dropout_transition=0[a]`;
  } else filter += "[a]";
  mkdirSync(BUILD, { recursive: true });
  const out = join(BUILD, `${NAME}.mp4`);
  execFileSync("ffmpeg", ["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", join(work, "frames.txt"), ...inputs,
    "-filter_complex", filter, "-map", "0:v", "-map", "[a]", "-vf", `scale=1920:1080:flags=lanczos,fps=${FPS},format=yuv420p`,
    "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-c:a", "aac", "-b:a", "192k", "-t", end.toFixed(3), "-movflags", "+faststart", out]);
  execFileSync("ffmpeg", ["-y", "-v", "error", "-ss", String(scene.poster ?? 2.5), "-i", out, "-frames:v", "1", "-vf", "scale=1280:-1", "-q:v", "3", join(BUILD, `${NAME}.jpg`)]);
  console.log(`${out}: ${end.toFixed(1)} s, ${kept.length} frames, ${clips.length} clips, ${cuts.length} cut(s) of ${(cuts.reduce((s, [a, b]) => s + b - a, 0) / 1000).toFixed(1)} s`);
} finally {
  chrome.kill();
  await sleep(300);
  rmSync(work, { recursive: true, force: true });
}
