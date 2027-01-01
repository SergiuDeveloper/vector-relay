import { BookOpen, Download, ExternalLink, Image as ImageIcon, Play, RotateCcw, Sparkles, Square, Trash2, UploadCloud, Wand2 } from "lucide-react";
import { FormEvent, ReactNode, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { RunChart, UsageCharts } from "../components/Charts";
import { DqlEditor, ProgramView, Why } from "../components/Dql";
import { PageHeader } from "../components/Layout";
import { Badge, CodeBlock, Empty, ErrorNote, Modal, Spinner, Stat } from "../components/ui";
import { Job, Project, api } from "../lib/api";
import { ago, duration, num, pct } from "../lib/format";

const TABS = ["data", "rules", "runs", "analytics", "settings"] as const;
type Tab = (typeof TABS)[number];

export default function ProjectPage() {
  const { id } = useParams();
  const [sp, setSp] = useSearchParams();
  const tab = (sp.get("tab") as Tab) || "rules";
  const [p, setP] = useState<Project | null>(null);
  const [sample, setSample] = useState<any[]>([]);
  const [err, setErr] = useState("");
  const load = useCallback(() => api(`/api/projects/${id}`).then((r) => { setP(r.project); setSample(r.sample); }).catch((e) => setErr(e.message)), [id]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (p?.status !== "importing") return;
    const t = setInterval(load, 2500);
    return () => clearInterval(t);
  }, [p?.status, load]);
  if (err) return <ErrorNote>{err}</ErrorNote>;
  if (!p) return <Spinner />;
  const go = (t: Tab, extra: Record<string, string> = {}) => setSp({ tab: t, ...extra });
  return (
    <>
      <PageHeader
        title={p.name}
        sub={<>{p.description || "—"} · {num(p.rows)} rows · {Object.keys(p.schema).length} columns</>}
        actions={<Badge>{p.status}</Badge>}
      />
      {p.status === "importing" && <div className="card mb-6 flex items-center gap-3 p-4 text-sm"><Spinner className="text-wheat-400" /> Importing the dataset…</div>}
      {p.status === "failed" && <div className="mb-6"><ErrorNote>The import failed: {p.error}</ErrorNote></div>}
      <div className="mb-6 flex gap-6 border-b border-ink-800">
        {TABS.map((t) => (
          <button key={t} onClick={() => go(t)} className={`tab capitalize ${tab === t ? "tab-active" : ""}`}>{t}</button>
        ))}
      </div>
      {tab === "data" && <DataTab p={p} sample={sample} />}
      {tab === "rules" && <RulesTab p={p} onSaved={setP} onRun={(job) => go("runs", { job: job.id })} />}
      {tab === "runs" && <RunsTab p={p} selected={sp.get("job")} select={(j) => go("runs", { job: j })} />}
      {tab === "analytics" && <AnalyticsTab p={p} />}
      {tab === "settings" && <SettingsTab p={p} onSaved={setP} />}
    </>
  );
}

/* ------------------------------------------------------------ cells */
function waitText(s: number) {
  if (s < 90) return "a minute";
  if (s < 3600) return `${Math.round(s / 60)} minutes`;
  const h = s / 3600;
  return h < 1.5 ? "an hour" : `${Math.round(h)} hours`;
}

const TYPE_TONE: Record<string, string> = { text: "text-sky-400", number: "text-sage-400", image: "text-violet-400", audio: "text-rose-400", video: "text-violet-400", boolean: "text-wheat-300", other: "text-ink-400" };

function Cell({ v }: { v: any }) {
  if (v === null || v === undefined) return <span className="text-ink-500">—</span>;
  if (typeof v === "string" && v.startsWith("data:audio/")) return <audio controls preload="none" src={v} className="h-9 w-56" />;
  if (typeof v === "string" && v.startsWith("data:video/")) return <video controls preload="metadata" src={v} className="h-24 rounded-md border border-ink-700" />;
  if (typeof v === "string" && v.startsWith("data:image/")) return <img src={v} alt="" className="h-12 w-12 rounded-md border border-ink-700 object-cover [image-rendering:pixelated]" />;
  if (typeof v === "boolean") return <span className={v ? "text-sage-400" : "text-rose-400"}>{String(v)}</span>;
  if (typeof v === "number") return <span className="tabular-nums">{v}</span>;
  const s = typeof v === "string" ? v : JSON.stringify(v);
  return <span className="line-clamp-3 break-words">{s}</span>;
}

function RowsTable({ rows, columns }: { rows: any[]; columns: string[] }) {
  return (
    <div className="card scroll-thin overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="border-b border-ink-700 text-left text-xs uppercase tracking-wider text-ink-500">
          <tr>{columns.map((c) => <th key={c} className="whitespace-nowrap px-4 py-3">{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={i} className="border-b border-ink-800 align-top last:border-0">
              {columns.map((c) => <td key={c} className="max-w-md px-4 py-3 text-ink-200"><Cell v={r[c]} /></td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function DataTab({ p, sample }: { p: Project; sample: any[] }) {
  const cols = Object.keys(p.schema);
  return (
    <div className="space-y-5">
      <div className="card p-5">
        <div className="mb-3 text-xs font-semibold uppercase tracking-wider text-ink-400">Columns</div>
        <div className="flex flex-wrap gap-2">
          {Object.entries(p.schema).map(([c, t]) => (
            <span key={c} className="inline-flex items-center gap-2 rounded-lg border border-ink-700 bg-ink-850 px-3 py-1.5 text-sm">
              <span className="font-mono">{c}</span><span className={`text-xs ${TYPE_TONE[t] || ""}`}>{t}</span>
            </span>
          ))}
        </div>
        {p.source?.type === "live" ? (
        <div className="mt-4 text-xs text-ink-500">
          Live data from the Python library: rows arrive through <span className="font-mono text-wheat-400">vr.Live(client, "{p.name}", ...)</span> and
          are filtered as they come. {num(p.rows)} rows so far. The rules are in <span className="font-mono">{p.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "")}.dql</span> next to your code.
        </div>
        ) : (
        <div className="mt-4 text-xs text-ink-500">
          Streamed from Hugging Face: <a className="font-mono text-wheat-400 hover:underline" href={`https://huggingface.co/datasets/${p.source?.name}`} target="_blank" rel="noreferrer">{p.source?.name}</a>
          {p.source?.config ? ` (${p.source.config})` : ""}, split {p.source?.split}. Each run reads the first {num(p.rows)} rows{p.dataset_rows ? ` of ${num(p.dataset_rows)}` : ""}.
          {p.hf_repo ? <> Kept rows go to <a className="font-mono text-wheat-400 hover:underline" href={`https://huggingface.co/datasets/${p.hf_repo}`} target="_blank" rel="noreferrer">{p.hf_repo}</a>.</> : " Kept rows stay on this server (up to 5,000 per run); name an output dataset in Settings to send them to the Hub."}
        </div>
        )}
      </div>
      <div className="text-sm text-ink-400">The first {sample.length} rows</div>
      {sample.length ? <RowsTable rows={sample} columns={cols} /> : <Empty title="No rows to show" />}
    </div>
  );
}

/* ------------------------------------------------------------ rules */
function RulesTab({ p, onSaved, onRun }: { p: Project; onSaved: (p: Project) => void; onRun: (j: Job) => void }) {
  const [constitution, setConstitution] = useState(p.constitution || "");
  const [dql, setDql] = useState(p.dql || "");
  const [parsed, setParsed] = useState<any>(null);
  const [compiling, setCompiling] = useState(false);
  const [err, setErr] = useState("");
  const [help, setHelp] = useState(false);
  const [starting, setStarting] = useState(false);
  const timer = useRef<any>(null);
  const saver = useRef<any>(null);

  useEffect(() => {
    clearTimeout(saver.current);
    if (constitution === (p.constitution || "") && dql === (p.dql || "")) return;
    saver.current = setTimeout(() => {
      api(`/api/projects/${p.id}`, { method: "PATCH", json: { constitution, dql } }).catch(() => {});
    }, 800);
  }, [constitution, dql, p.id]);

  useEffect(() => {
    clearTimeout(timer.current);
    if (!dql.trim()) { setParsed(null); return; }
    timer.current = setTimeout(() => {
      api("/api/dql/parse", { method: "POST", json: { dql, project_id: p.id } }).then(setParsed).catch(() => {});
    }, 300);
  }, [dql, p.id]);

  async function compile() {
    setCompiling(true);
    setErr("");
    try {
      const r = await api(`/api/projects/${p.id}/compile`, { method: "POST", json: { constitution } });
      setDql(r.dql);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setCompiling(false);
    }
  }
  async function run() {
    setStarting(true);
    setErr("");
    try {
      await api(`/api/projects/${p.id}`, { method: "PATCH", json: { constitution, dql } });
      const r = await api(`/api/projects/${p.id}/jobs`, { method: "POST", json: { dql } });
      onRun(r.job);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setStarting(false);
    }
  }
  const ok = parsed?.ok;
  const columns = Object.entries(p.schema);
  return (
    <div className="grid gap-6 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
      <div className="min-w-0 space-y-5">
        <div className="card p-5">
          <div className="mb-1 flex flex-wrap items-center justify-between gap-2">
            <div className="font-semibold">Constitution</div>
            <div className="flex flex-wrap gap-1">{columns.map(([c, t]) => <span key={c} className={`chip font-mono ${TYPE_TONE[t]}`}>{c}</span>)}</div>
          </div>
          <p className="mb-3 text-sm text-ink-400">Describe in plain language which rows to keep and which columns to add or remove.</p>
          <textarea className="input min-h-32 leading-relaxed" value={constitution} onChange={(e) => setConstitution(e.target.value)}
            placeholder="Keep only Romanian or Spanish pages that are factual and longer than 300 characters. Add a column with the page's topic." />
          <Suggestions types={columns.map(([, t]) => t as string)} value={constitution} onChange={setConstitution} />
          <div className="mt-3 flex justify-end">
            <button className="btn btn-primary" onClick={compile} disabled={compiling || !constitution.trim()}>
              {compiling ? <Spinner /> : <Wand2 className="h-4 w-4" />} Compile to DQL
            </button>
          </div>
        </div>
        <div className="card p-5">
          <div className="mb-3 flex items-center justify-between">
            <div className="font-semibold">DQL</div>
            <button className="btn btn-ghost px-2.5 py-1.5 text-xs" onClick={() => setHelp(true)}><BookOpen className="h-3.5 w-3.5" /> Help</button>
          </div>
          <DqlEditor value={dql} onChange={setDql} errorLine={parsed && !parsed.ok ? parsed.line : null} />
          <div className="mt-3 min-h-6 text-sm">
            {parsed?.error && <ErrorNote>{parsed.error}</ErrorNote>}
            {parsed?.problems?.length > 0 && <ErrorNote>{parsed.problems.join(" · ")}</ErrorNote>}
            {ok && <span className="text-sage-400">The program is valid.</span>}
          </div>
        </div>
      </div>
      <div className="min-w-0 space-y-5">
        <div className="card p-5">
          <div className="mb-4 flex items-center justify-between">
            <div className="font-semibold">What will happen</div>
            <Sparkles className="h-4 w-4 text-wheat-400" />
          </div>
          {parsed?.program ? <ProgramView program={parsed.program} /> : <div className="py-10 text-center text-sm text-ink-500">Compile a constitution or write DQL to see the tree.</div>}
        </div>
        {p.source?.type === "live" ? (
        <div className="card p-5">
          <div className="font-semibold">Live stream</div>
          <div className="mt-1 text-xs text-ink-400">Your Python code sends the rows. Its rules are in the .dql file next to that code: edit them there, or delete the file to compile the constitution again.</div>
        </div>
        ) : (
        <div className="card p-5">
          <div className="font-semibold">Run over {num(p.rows)} rows</div>
          <div className="mt-1 text-xs text-ink-400">Kept rows show up as the run goes.</div>
          <div className="mt-2 rounded-lg border border-wheat-500/30 bg-wheat-400/5 px-3 py-2 text-xs text-ink-300">The first minutes of a run are slower: VectorRelay is calibrating to your rules. It speeds up as the run goes.</div>
          <ErrorNote>{err}</ErrorNote>
          <div className="mt-4 flex justify-end">
            <button className="btn btn-primary" disabled={!ok || starting || p.status !== "ready"} onClick={run}>{starting ? <Spinner /> : <Play className="h-4 w-4" />} Filter the dataset</button>
          </div>
        </div>
        )}
      </div>
      <Modal open={help} onClose={() => setHelp(false)} title="DQL reference" wide>
        <HelpBody />
      </Modal>
    </div>
  );
}

function HelpBody() {
  const [h, setH] = useState("");
  useEffect(() => { api("/api/dql/help").then((r) => setH(r.help)); }, []);
  return <pre className="code scroll-thin max-h-[65vh] overflow-auto whitespace-pre-wrap text-ink-200">{h || "Loading…"}</pre>;
}

/* ------------------------------------------------------------ runs */
function RunsTab({ p, selected, select }: { p: Project; selected: string | null; select: (id: string) => void }) {
  const [jobs, setJobs] = useState<Job[] | null>(null);
  const load = useCallback(() => api(`/api/projects/${p.id}/jobs`).then((r) => setJobs(r.jobs)), [p.id]);
  useEffect(() => { load(); }, [load]);
  useEffect(() => {
    if (!jobs?.some((j) => j.status === "running" || j.status === "queued")) return;
    const t = setInterval(load, 2000);
    return () => clearInterval(t);
  }, [jobs, load]);
  if (!jobs) return <Spinner />;
  if (!jobs.length) return <Empty icon={<Play className="h-8 w-8" />} title="No runs yet">Write the rules in the Rules tab, then filter the dataset.</Empty>;
  const current = jobs.find((j) => j.id === selected) || jobs[0];
  return (
    <div className="grid gap-6 xl:grid-cols-[17rem_minmax(0,1fr)]">
      <div className="space-y-2">
        {jobs.map((j) => (
          <button key={j.id} onClick={() => select(j.id)} className={`card block w-full p-3 text-left text-sm transition ${j.id === current.id ? "border-wheat-500/60" : "hover:border-ink-600"}`}>
            <div className="flex items-center justify-between"><span className="font-mono text-xs text-ink-400">{j.id}</span><Badge>{j.queue ? `waiting · #${j.queue.position}` : j.status}</Badge></div>
            <div className="mt-1.5 text-ink-300">{num(j.kept)} kept of {num(j.rows_done)}</div>
            <div className="text-xs text-ink-500">{ago(j.created)}</div>
          </button>
        ))}
      </div>
      <JobView job={current} project={p} />
    </div>
  );
}

function JobView({ job, project }: { job: Job; project: Project }) {
  const [preview, setPreview] = useState<any[]>([]);
  const [filter, setFilter] = useState<"all" | "kept" | "dropped">("all");
  const [push, setPush] = useState(false);
  useEffect(() => {
    api(`/api/jobs/${job.id}/preview`).then((r) => setPreview(r.rows));
  }, [job.id, job.rows_done]);
  const s = job.stats;
  const progress = job.rows_total ? job.rows_done / job.rows_total : 0;
  const shown = preview.filter((r) => filter === "all" || (filter === "kept" ? r.keep : !r.keep)).slice(0, 60);
  const outCols = useMemo(() => {
    const k = preview.find((r) => r.output)?.output;
    return k ? Object.keys(k) : Object.keys(project.schema);
  }, [preview, project.schema]);
  return (
    <div className="min-w-0 space-y-5">
      {(job.stats?.akp_skipped || 0) > 0 && (
        <div className="rounded-lg border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-sm text-amber-200">
          The fact-check service did not answer, so {job.stats!.akp_skipped!.toLocaleString()} rows skipped their fact check and were kept by the other rules alone.
        </div>
      )}
      {job.queue && (
        <div className="rounded-lg border border-sky-500/30 bg-sky-400/5 px-4 py-2.5 text-sm text-ink-300">
          <span className="font-medium text-ink-100">All workers are busy.</span> This run is number {job.queue.position} in line
          and starts when the runs ahead of it finish{job.queue.wait_seconds > 0 ? `, in about ${waitText(job.queue.wait_seconds)}` : ""}.
        </div>
      )}
      {!job.queue && (job.status === "queued" || (job.status === "running" && (job.calibrating ?? (job.rows_done || 0) < 512))) && (
        <div className="flex items-start gap-3 rounded-xl border border-wheat-500/50 bg-wheat-400/10 px-4 py-3 text-sm text-ink-200">
          <Spinner />
          <div><div className="font-semibold text-wheat-300">Calibrating to your rules</div>
            VectorRelay is calibrating to your rules, so these first minutes are much slower than the rest of the run.
            It speeds up on its own once calibration is done, and the time left below shortens with it.</div>
        </div>
      )}
      <div className="card p-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3"><Badge>{job.queue ? "all workers busy" : job.status}</Badge><span className="text-sm text-ink-400">{duration(job.started, job.finished)}</span>
            {job.status === "running" && job.eta_seconds != null && (
              <span className="text-sm text-ink-400" title={job.calibrating ? "Measured while calibrating: the real time left is likely shorter" : "At the speed of the last few minutes"}>
                · about {waitText(job.eta_seconds)} left{job.calibrating ? " (likely less once calibrated)" : ""}</span>)}
            {job.status === "running" && job.rows_per_second != null && (
              <span className="rounded-full bg-ink-800 px-2 py-0.5 font-mono text-xs text-ink-200">{job.rows_per_second.toLocaleString()} rows/s now</span>)}</div>
          <div className="flex flex-wrap gap-2">
            {job.status === "interrupted" && (
              <button className="btn btn-primary" onClick={() => api(`/api/jobs/${job.id}/resume`, { method: "POST" }).catch((e) => alert(e.message))}>
                <RotateCcw className="h-4 w-4" /> Resume
              </button>
            )}
            {(job.status === "running" || job.status === "queued") && (
              <button className="btn btn-ghost" onClick={() => api(`/api/jobs/${job.id}/cancel`, { method: "POST" })}><Square className="h-4 w-4" /> Stop</button>
            )}
            {job.status === "done" && !job.hf_url && (
              <>
                <a className="btn btn-ghost" href={`/api/jobs/${job.id}/download?format=parquet`}><Download className="h-4 w-4" /> Parquet</a>
                <a className="btn btn-ghost" href={`/api/jobs/${job.id}/download?format=jsonl`}><Download className="h-4 w-4" /> JSONL</a>
                {!job.hf_url && <button className="btn btn-primary" onClick={() => setPush(true)}><UploadCloud className="h-4 w-4" /> Push to Hugging Face</button>}
              </>
            )}
          </div>
        </div>
        <div className="mt-4 h-2 overflow-hidden rounded-full bg-ink-800"><div className="h-full rounded-full bg-wheat-400 transition-all" style={{ width: `${(progress * 100).toFixed(1)}%` }} /></div>
        <div className="mt-2 flex justify-between text-xs text-ink-400"><span>{num(job.rows_done)} of {num(job.rows_total)} rows</span><span>{pct(progress)}</span></div>
        {job.error && <div className="mt-3"><ErrorNote>{job.error}</ErrorNote></div>}
        {job.hf_url && <a href={job.hf_url} target="_blank" rel="noreferrer" className="mt-3 inline-flex items-center gap-1.5 text-sm text-wheat-400 hover:underline">{job.shards ? `${num(job.shards)} shard${job.shards === 1 ? "" : "s"} uploaded to` : "Sending kept rows to"} {job.hf_url.replace("https://huggingface.co/datasets/", "")} <ExternalLink className="h-3.5 w-3.5" /></a>}
      </div>

      <div className="grid grid-cols-2 gap-4 lg:grid-cols-3">
        <Stat label="Kept" value={num(job.kept)} sub={job.rows_done ? `${pct(job.kept / job.rows_done)} of rows` : undefined} />
        <Stat label="Rows processed" value={num(job.rows_done)} sub={job.rows_total ? `of ${num(job.rows_total)}` : undefined} />
        <Stat label="Dropped" value={num(Math.max(0, (job.rows_done || 0) - (job.kept || 0)))} />
      </div>

      {job.timeline && job.timeline.some((t) => t.speed != null) && (
        <div className="card p-5">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div className="font-semibold">Processing speed, in rows a second</div>
            <div className="text-xs text-ink-500">Slow at first while calibrating to your rules, then faster.</div>
          </div>
          <div className="mt-4 h-56"><RunChart timeline={job.timeline} /></div>
        </div>
      )}


      <div>
        <div className="mb-3 flex items-center justify-between">
          <div className="font-semibold">Rows, and why</div>
          <div className="flex gap-1 rounded-lg border border-ink-700 p-0.5 text-xs">
            {(["all", "kept", "dropped"] as const).map((f) => <button key={f} onClick={() => setFilter(f)} className={`rounded-md px-2.5 py-1 capitalize ${filter === f ? "bg-ink-800 font-medium text-ink-100" : "text-ink-400 hover:text-ink-200"}`}>{f}</button>)}
          </div>
        </div>
        <div className="space-y-3">
          {shown.map((r, i) => <RowWhy key={i} r={r} program={job.program} outCols={outCols} />)}
          {!shown.length && <Empty title="No rows yet" />}
        </div>
      </div>

      <PushModal open={push} onClose={() => setPush(false)} job={job} project={project} />
    </div>
  );
}

function RowWhy({ r, program, outCols }: { r: any; program: any; outCols: string[] }) {
  const [open, setOpen] = useState(false);
  const src = r.output || r.input;
  const cols = r.output ? outCols : Object.keys(r.input);
  return (
    <div className={`card overflow-hidden ${r.keep ? "" : "opacity-80"}`}>
      <button className="flex w-full items-start gap-3 p-4 text-left" onClick={() => setOpen(!open)}>
        <span className={`mt-0.5 shrink-0 rounded-md px-2 py-0.5 text-[0.7rem] font-bold tracking-wider ${r.keep ? "bg-sage-500/15 text-sage-400" : "bg-rose-400/15 text-rose-400"}`}>{r.keep ? "KEPT" : "DROPPED"}</span>
        <div className="grid min-w-0 flex-1 gap-x-6 gap-y-1 text-sm sm:grid-cols-[auto_1fr]">
          {cols.slice(0, 4).map((c) => (
            <div key={c} className="contents">
              <span className="font-mono text-xs text-ink-500">{c}</span>
              <span className="min-w-0 text-ink-200">{typeof src[c] === "string" && src[c]?.startsWith("data:image/") ? <img src={src[c]} className="h-10 w-10 rounded border border-ink-700 [image-rendering:pixelated]" alt="" /> : <span className="line-clamp-2 break-words">{src[c] === null || src[c] === undefined ? "—" : String(src[c])}</span>}</span>
            </div>
          ))}
        </div>
        <span className="text-xs text-ink-500">{open ? "hide" : "why?"}</span>
      </button>
      {open && program?.filter && (
        <div className="border-t border-ink-800 bg-ink-950/50 p-4"><ProgramView program={{ filter: program.filter }} why={r.why as Why} /></div>
      )}
    </div>
  );
}

function PushModal({ open, onClose, job, project }: { open: boolean; onClose: () => void; job: Job; project: Project }) {
  const [repo, setRepo] = useState(project.hf_repo || "");
  const [priv, setPriv] = useState(true);
  const [token, setToken] = useState("");
  const [busy, setBusy] = useState(false);
  const [err, setErr] = useState("");
  const [url, setUrl] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      const r = await api(`/api/jobs/${job.id}/push`, { method: "POST", json: { repo, private: priv, token: token || null } });
      setUrl(r.url);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Modal open={open} onClose={onClose} title="Push to the Hugging Face Hub">
      {url ? (
        <div className="text-sm">Uploaded: <a className="text-wheat-400 hover:underline" href={url} target="_blank" rel="noreferrer">{url}</a></div>
      ) : (
        <form onSubmit={submit} className="space-y-4">
          <div><label className="label">Dataset repository</label><input className="input font-mono" required value={repo} onChange={(e) => setRepo(e.target.value)} placeholder="your-name/curated-pages" /></div>
          {!project.hf_token_set && <div><label className="label">Token with write access</label><input className="input font-mono" type="password" required value={token} onChange={(e) => setToken(e.target.value)} placeholder="hf_…" /></div>}
          <label className="flex items-center gap-2 text-sm"><input type="checkbox" checked={priv} onChange={(e) => setPriv(e.target.checked)} /> Private repository</label>
          <ErrorNote>{err}</ErrorNote>
          <div className="flex justify-end gap-2"><button type="button" className="btn btn-ghost" onClick={onClose}>Cancel</button><button className="btn btn-primary" disabled={busy}>{busy && <Spinner />} Push</button></div>
        </form>
      )}
    </Modal>
  );
}

/* ------------------------------------------------------------ analytics & settings */
function AnalyticsTab({ p }: { p: Project }) {
  const [a, setA] = useState<any>(null);
  useEffect(() => { api(`/api/analytics?project_id=${p.id}`).then(setA); }, [p.id]);
  if (!a) return <Spinner />;
  const t = a.totals;
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-3">
        <Stat label="Rows processed" value={num(t.rows_in)} sub={`${num(t.kept)} kept, ${num(t.dropped)} dropped`} />
        <Stat label="Rows kept" value={num(t.kept)} sub={t.rows_in ? `${pct(t.kept / t.rows_in, 1)} of rows` : undefined} accent />
        <Stat label="Runs" value={num(a.counts?.jobs ?? a.daily.length)} />
      </div>
      {a.daily.length ? <UsageCharts daily={a.daily} /> : <Empty title="No runs yet" />}
    </div>
  );
}

function SettingsTab({ p, onSaved }: { p: Project; onSaved: (p: Project) => void }) {
  const [name, setName] = useState(p.name);
  const [description, setDescription] = useState(p.description || "");
  const [token, setToken] = useState("");
  const [output, setOutput] = useState(p.hf_repo || "");
  const [priv, setPriv] = useState(p.hf_private ?? true);
  const [rows, setRows] = useState(p.source?.max_rows || p.rows);
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");
  const [confirm, setConfirm] = useState(false);
  const nav = useNavigate();
  async function save(e: FormEvent) {
    e.preventDefault();
    const body: any = { name, description, hf_repo: output, hf_private: priv, max_rows: rows };
    if (token) body.hf_token = token;
    setMsg("");
    setErr("");
    try {
      const r = await api(`/api/projects/${p.id}`, { method: "PATCH", json: body });
      onSaved(r.project);
      setToken("");
      setMsg("Saved.");
    } catch (e: any) {
      setErr(e.message);
    }
  }
  return (
    <div className="max-w-2xl space-y-6">
      <form onSubmit={save} className="card space-y-4 p-5">
        <div><label className="label">Name</label><input className="input" value={name} onChange={(e) => setName(e.target.value)} /></div>
        <div><label className="label">Description</label><input className="input" value={description} onChange={(e) => setDescription(e.target.value)} /></div>
        <div><label className="label">Rows to process per run</label><input className="input" type="number" min={1} value={rows} onChange={(e) => setRows(Number(e.target.value))} /></div>
        <div>
          <label className="label">Output dataset on Hugging Face</label>
          <input className="input font-mono" value={output} onChange={(e) => setOutput(e.target.value)} placeholder="you/curated-reviews (empty: keep up to 5,000 kept rows here)" />
          <label className="mt-2 flex items-center gap-2 text-sm"><input type="checkbox" checked={priv} onChange={(e) => setPriv(e.target.checked)} /> Private</label>
        </div>
        <div>
          <label className="label">Hugging Face token {p.hf_token_set && <span className="text-sage-400">· saved, and never shown again</span>}</label>
          <input className="input font-mono" type="password" value={token} onChange={(e) => setToken(e.target.value)} placeholder={p.hf_token_set ? "••••••••  Paste a new token to replace it" : "hf_… with write access, to send results and read private datasets"} />
          {p.hf_token_set && <button type="button" className="mt-2 text-xs text-ink-400 hover:text-rose-400" onClick={async () => { const r = await api(`/api/projects/${p.id}`, { method: "PATCH", json: { hf_token: "" } }); onSaved(r.project); }}>Remove the token</button>}
        </div>
        <ErrorNote>{err}</ErrorNote>
        <div className="flex items-center justify-end gap-3">{msg && <span className="text-sm text-sage-400">{msg}</span>}<button className="btn btn-primary">Save</button></div>
      </form>
      <div className="card border-rose-400/30 p-5">
        <div className="font-semibold">Delete the project</div>
        <p className="mt-1 text-sm text-ink-400">Deletes its dataset, its runs and their results. </p>
        {confirm ? (
          <div className="mt-4 flex gap-2">
            <button className="btn btn-danger" onClick={async () => { await api(`/api/projects/${p.id}`, { method: "DELETE" }); nav("/app/projects"); }}><Trash2 className="h-4 w-4" /> Delete for good</button>
            <button className="btn btn-ghost" onClick={() => setConfirm(false)}>Keep it</button>
          </div>
        ) : <button className="btn btn-danger mt-4" onClick={() => setConfirm(true)}><Trash2 className="h-4 w-4" /> Delete project</button>}
      </div>
    </div>
  );
}

const FILTERS: { label: string; text: string; needs: string }[] = [
  { label: "English only", text: "Keep only rows written in English.", needs: "text" },
  { label: "One language", text: "Keep only rows written in Spanish.", needs: "text" },
  { label: "Long enough", text: "Drop rows shorter than 200 characters.", needs: "text" },
  { label: "No spam or ads", text: "Drop advertising, spam and SEO filler.", needs: "text" },
  { label: "No toxic content", text: "Drop hateful, harassing or sexually explicit content.", needs: "text" },
  { label: "No personal data", text: "Drop rows that contain emails, phone numbers or home addresses.", needs: "text" },
  { label: "No duplicates", text: "Drop near-duplicates: rows that say nearly the same as a row already kept.", needs: "text|image|audio|video" },
  { label: "No boilerplate", text: "Drop cookie notices, navigation menus and other page boilerplate.", needs: "text" },
  { label: "Factual", text: "Drop text whose facts are wrong.", needs: "text" },
  { label: "Topic column", text: "Add a column with the row's main topic.", needs: "text" },
  { label: "Sharp photos", text: "Keep only sharp photos, with no watermarks or text overlays.", needs: "image" },
  { label: "Large images", text: "Keep only images at least 512 pixels wide.", needs: "image" },
  { label: "On topic", text: "Keep only recordings where the speaker talks about the product.", needs: "audio" },
  { label: "Safe for work", text: "Drop anything not safe for work.", needs: "image|video" },
];

const EXAMPLES: { label: string; text: string; needs: string }[] = [
  { label: "Pretraining corpus", needs: "text",
    text: "Keep well-written English pages longer than 300 characters. Drop spam, boilerplate and toxic content. Add a column with the page's topic." },
  { label: "Instruction data", needs: "text",
    text: "Keep only examples where the answer fully and correctly follows the instruction. Drop answers that refuse without reason. Add a column with the task type: coding, math, writing, question answering or other." },
  { label: "Support tickets", needs: "text",
    text: "Keep complaints about billing or delivery. Add a column with the customer's mood: angry, neutral or happy, and drop any names or emails." },
  { label: "Image set", needs: "image",
    text: "Keep sharp photos of animals with no watermarks. Add a column with the animal's species, and resize the images to 512 pixels." },
  { label: "Speech set", needs: "audio",
    text: "Keep recordings where someone asks for a refund. Add a column with the spoken language." },
];

function Suggestions({ types, value, onChange }: { types: string[]; value: string; onChange: (v: string) => void }) {
  const has = (needs: string) => needs.split("|").some((t) => types.includes(t));
  const filters = FILTERS.filter((f) => has(f.needs) && !value.includes(f.text));
  const examples = EXAMPLES.filter((e) => has(e.needs));
  if (!filters.length && !examples.length) return null;
  const add = (t: string) => onChange(value.trim() ? `${value.trim()} ${t}` : t);
  return (
    <div className="mt-3 space-y-2.5 text-xs">
      {filters.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 font-medium text-ink-400">Common filters</span>
          {filters.map((f) => f.label === "Factual" ? (
            <span key={f.label} className="inline-flex items-center rounded-full border border-ink-700">
              <button type="button" title={f.text} onClick={() => add(f.text)}
                className="rounded-l-full py-1 pl-2.5 pr-2 text-ink-300 hover:text-wheat-400">+ {f.label}</button>
              <a href="https://www.agent-knowledge-protocol.com" target="_blank" rel="noreferrer"
                className="inline-flex items-center gap-1 rounded-r-full border-l border-ink-700 py-1 pl-2 pr-2.5 text-[11px] text-ink-400 hover:text-ink-100">
                <img src="/akp.svg" alt="" className="h-3.5 w-3.5 rounded-sm" />Powered by Agent Knowledge Protocol</a>
            </span>
          ) : (
            <button key={f.label} type="button" title={f.text} onClick={() => add(f.text)}
              className="rounded-full border border-ink-700 px-2.5 py-1 text-ink-300 hover:border-wheat-400 hover:text-wheat-400">+ {f.label}</button>
          ))}
        </div>
      )}
      {examples.length > 0 && (
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 font-medium text-ink-400">Examples</span>
          {examples.map((e) => (
            <button key={e.label} type="button" title={e.text} onClick={() => onChange(e.text)}
              className="rounded-full bg-ink-800 px-2.5 py-1 text-ink-300 hover:text-wheat-400">{e.label}</button>
          ))}
        </div>
      )}
    </div>
  );
}
