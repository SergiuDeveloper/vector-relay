import { Boxes, Brain, Inbox, KeyRound, Plus, Trash2 } from "lucide-react";
import { FormEvent, useEffect, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { UsageCharts } from "../components/Charts";
import { PageHeader, useMe } from "../components/Layout";
import { Badge, CodeBlock, Empty, ErrorNote, Modal, Spinner, Stat } from "../components/ui";
import { DecisionModel, Project, api } from "../lib/api";
import { ago, num, pct } from "../lib/format";
import { DqlDocs } from "./Public";

/* ------------------------------------------------------------ overview */
export function Overview() {
  const me = useMe();
  const [a, setA] = useState<any>(null);
  const [projects, setProjects] = useState<Project[] | null>(null);
  useEffect(() => {
    api("/api/analytics").then(setA);
    api("/api/projects").then((r) => setProjects(r.projects));
  }, []);
  const t = a?.totals || {};
  return (
    <>
      <PageHeader title={`Welcome, ${me?.name}`} sub="Your account across all projects."
        actions={<Link to="/app/projects?new=1" className="btn btn-primary"><Plus className="h-4 w-4" /> New project</Link>} />
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <Stat label="Rows processed" value={num(t.rows_in)} sub={`${num(t.kept)} kept`} />
        <Stat label="Rows kept" value={num(t.kept)} sub={t.rows_in ? `${pct(t.kept / t.rows_in, 1)} of rows` : undefined} accent />
        <Stat label="Projects" value={num(a?.counts?.projects)} />
        <Stat label="Runs" value={num(a?.counts?.jobs)} />
      </div>
      <div className="mt-6">
        {a ? (a.daily.length ? <UsageCharts daily={a.daily} /> : <Empty title="No runs yet">Run a project and its statistics appear here.</Empty>) : <Spinner />}
      </div>
      <h2 className="mb-3 mt-10 font-semibold">Projects</h2>
      <ProjectTable projects={projects} byProject={a?.by_project} />
    </>
  );
}

function ProjectTable({ projects, byProject }: { projects: Project[] | null; byProject?: any[] }) {
  if (!projects) return <Spinner />;
  if (!projects.length) return <Empty icon={<Boxes className="h-8 w-8" />} title="No projects yet">Create a project from a file or a Hugging Face dataset.</Empty>;
  const use = Object.fromEntries((byProject || []).map((b) => [b.project_id, b]));
  return (
    <div className="card overflow-x-auto">
      <table className="w-full text-sm">
        <thead className="border-b border-ink-700 text-left text-xs uppercase tracking-wider text-ink-500">
          <tr><th className="px-4 py-3">Project</th><th className="px-4 py-3">Data</th><th className="px-4 py-3">Status</th><th className="px-4 py-3 text-right">Rows processed</th><th className="px-4 py-3 text-right">Rows kept</th><th className="px-4 py-3">Updated</th></tr>
        </thead>
        <tbody>
          {projects.map((p) => (
            <tr key={p.id} className="border-b border-ink-800 last:border-0 hover:bg-ink-850">
              <td className="px-4 py-3"><Link to={`/app/projects/${p.id}`} className="font-medium hover:text-wheat-300">{p.name}</Link><div className="max-w-sm truncate text-xs text-ink-500">{p.description}</div></td>
              <td className="whitespace-nowrap px-4 py-3 text-ink-300">{num(p.rows)} rows · {Object.keys(p.schema || {}).length} columns</td>
              <td className="px-4 py-3"><Badge>{p.last_job?.status || p.status}</Badge></td>
              <td className="px-4 py-3 text-right tabular-nums">{num(use[p.id]?.rows_in)}</td>
              <td className="px-4 py-3 text-right tabular-nums">{num(use[p.id]?.kept)}</td>
              <td className="px-4 py-3 text-ink-400">{ago(p.updated)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/* ------------------------------------------------------------ projects */
export function Projects() {
  const [projects, setProjects] = useState<Project[] | null>(null);
  const [open, setOpen] = useState(new URLSearchParams(location.search).has("new"));
  const load = () => api("/api/projects").then((r) => setProjects(r.projects));
  useEffect(() => { load(); }, []);
  return (
    <>
      <PageHeader title="Projects" sub="Each project is one dataset with its rules and its runs."
        actions={<button className="btn btn-primary" onClick={() => setOpen(true)}><Plus className="h-4 w-4" /> New project</button>} />
      <ProjectTable projects={projects} />
      <NewProject open={open} onClose={() => setOpen(false)} />
    </>
  );
}

function NewProject({ open, onClose }: { open: boolean; onClose: () => void }) {
  const me = useMe();
  const judge = me?.role === "judge";
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [hf, setHf] = useState({ dataset: "", config: "", split: "train", token: "", output: "" });
  const [priv, setPriv] = useState(true);
  const [maxRows, setMaxRows] = useState(1000);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const [check, setCheck] = useState<{ ok: boolean; error?: string; configs?: Record<string, string[]> } | null>(null);
  const nav = useNavigate();
  // check the dataset, configuration and split on the Hub as they are typed
  useEffect(() => {
    if (!hf.dataset.trim().includes("/")) { setCheck(null); return; }
    const t = setTimeout(() => {
      api("/api/hf/check", { method: "POST", json: { dataset: hf.dataset, config: hf.config || null, split: hf.split || null, hf_token: hf.token || null } })
        .then(setCheck).catch(() => setCheck(null));
    }, 600);
    return () => clearTimeout(t);
  }, [hf.dataset, hf.config, hf.split, hf.token]);
  const configs = Object.keys(check?.configs || {});
  const splits = (check?.configs || {})[hf.config || (configs.includes("default") ? "default" : configs[0])] || [];
  async function submit(e: FormEvent) {
    e.preventDefault();
    setErr("");
    setBusy(true);
    try {
      const r = await api("/api/projects", { method: "POST", json: {
        name: name || hf.dataset, description, dataset: hf.dataset, config: hf.config || null, split: hf.split || "train",
        max_rows: maxRows, hf_token: hf.token || null, output: hf.output || null, private: priv } });
      nav(`/app/projects/${r.project.id}`);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <Modal open={open} onClose={onClose} title="New project">
      <form onSubmit={submit} className="space-y-4">
        <p className="text-sm text-ink-400">A project reads a dataset from the Hugging Face Hub. Rows are streamed during each run, never copied to this server.</p>
        <div className="rounded-xl border border-ink-700 bg-ink-950 p-3 text-xs text-ink-400">
          <div className="font-medium text-ink-200">Images, audio and video</div>
          Use a dataset whose columns have the Hub's <span className="font-mono">Image</span>, <span className="font-mono">Audio</span> or <span className="font-mono">Video</span> type
          (the dataset page shows a preview player or picture). They are found automatically, and your rules name them like any column:
          <span className="font-mono text-wheat-400"> "{"{image}"} shows a dog"</span>, <span className="font-mono text-wheat-400">"{"{audio}"} is someone speaking English"</span>.
          Try <span className="font-mono">uoft-cs/cifar10</span> (photos).
          <div className="mt-2 rounded-lg border border-amber-500/30 bg-amber-500/10 p-2 text-amber-200">
            Audio is read as the speech in it, not as sound: an audio column reaches your rules as what is said, written out
            (<span className="font-mono">"{"{audio}"} mentions a refund"</span>). Rules about sounds themselves, like music or a dog barking, are not supported.
            Videos are read as frames together with what is said over them.
          </div>
        </div>
        <div><label className="label">Dataset on Hugging Face</label><input className="input font-mono" required value={hf.dataset} onChange={(e) => setHf({ ...hf, dataset: e.target.value })} placeholder="Yelp/yelp_review_full" /></div>
        <div className="grid grid-cols-3 gap-3">
          <div><label className="label">Configuration</label><input className="input font-mono" value={hf.config} onChange={(e) => setHf({ ...hf, config: e.target.value })} placeholder="optional" list="hf-configs" />
            <datalist id="hf-configs">{configs.map((c) => <option key={c} value={c} />)}</datalist></div>
          <div><label className="label">Split</label><input className="input font-mono" value={hf.split} onChange={(e) => setHf({ ...hf, split: e.target.value })} list="hf-splits" />
            <datalist id="hf-splits">{splits.map((c) => <option key={c} value={c} />)}</datalist></div>
          <div><label className="label">Rows to process</label><input className="input" type="number" min={1} value={maxRows} onChange={(e) => setMaxRows(Number(e.target.value))} /></div>
        </div>
        {check && !check.ok && <ErrorNote>{check.error}</ErrorNote>}
        {check?.ok && configs.length > 0 && <p className="-mt-2 text-xs text-emerald-400">Found on Hugging Face{splits.length ? `: splits ${splits.join(", ")}` : ""}.</p>}
        <div><label className="label">Name</label><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="Defaults to the dataset's name" /></div>
        <div><label className="label">Description</label><input className="input" value={description} onChange={(e) => setDescription(e.target.value)} placeholder="Optional" /></div>
        <div className="rounded-xl border border-ink-700 bg-ink-950 p-4">
          <div className="text-sm font-medium">Send results to the Hub <span className="font-normal text-ink-500">(optional)</span></div>
          <p className="mt-1 text-xs text-ink-500">Kept rows are uploaded as Parquet shards of 1,000 while the run goes. Without an output dataset, up to 5,000 kept rows are kept here to download.</p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            <div><label className="label">Output dataset</label><input className="input font-mono" value={hf.output} onChange={(e) => setHf({ ...hf, output: e.target.value })} placeholder="you/curated-reviews" /></div>
            <div><label className="label">Token</label><input className="input font-mono" type="password" value={hf.token} onChange={(e) => setHf({ ...hf, token: e.target.value })} placeholder="hf_… (write access)" /></div>
          </div>
          <label className="mt-3 flex items-center gap-2 text-sm"><input type="checkbox" checked={priv} onChange={(e) => setPriv(e.target.checked)} /> Make the output dataset private</label>
          <p className="mt-2 text-xs text-ink-500">The token is also used to read private or gated datasets.</p>
        </div>
        <ErrorNote>{err}</ErrorNote>
        <div className="flex justify-end gap-2">
          <button type="button" className="btn btn-ghost" onClick={onClose}>Cancel</button>
          <button className="btn btn-primary" disabled={busy || !hf.dataset.trim() || check?.ok === false || (!!hf.output.trim() && !hf.token.trim())}>{busy && <Spinner />} Create project</button>
        </div>
      </form>
    </Modal>
  );
}

/* ------------------------------------------------------------ learned rules */
export function Models() {
  const [models, setModels] = useState<DecisionModel[] | null>(null);
  useEffect(() => { api("/api/models").then((r) => setModels(r.models)); }, []);
  return (
    <>
      <PageHeader title="Learned rules"
        sub="What VectorRelay has learned for each rule, shared by every project on this server." />
      {!models ? <Spinner /> : !models.length ? (
        <Empty icon={<Brain className="h-8 w-8" />} title="No learned rules yet">They appear the first time a run uses a sentence.</Empty>
      ) : (
        <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
          {models.map((m) => (
            <div key={m.key} className="card p-5">
              <div className="flex items-start justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs font-semibold uppercase tracking-wider text-ink-500">{m.type === "factual" ? "AKP check" : m.kind === "binary" ? "true / false" : m.kind === "multiclass" ? "label" : "number"}</div>
                  <div className="mt-1 font-medium leading-snug">{m.title}</div>
                  {m.labels?.length > 0 && <div className="mt-1.5 flex flex-wrap gap-1">{m.labels.map((l) => <span key={l} className="chip text-ink-400">{l}</span>)}</div>}
                </div>
                <Badge>{m.status}</Badge>
              </div>
              <div className="mt-4">
                <div className="mb-1 flex justify-between text-xs text-ink-400"><span>decided by this model</span><span className="tabular-nums text-ink-200">{pct(m.model_share, 1)}</span></div>
                <div className="h-1.5 overflow-hidden rounded-full bg-ink-800"><div className="h-full rounded-full bg-sage-500" style={{ width: `${(m.model_share * 100).toFixed(1)}%` }} /></div>
              </div>
              <dl className="mt-4 grid grid-cols-3 gap-2 text-xs">
                <div><dt className="text-ink-500">agreement on checks</dt><dd className="mt-0.5 text-sm tabular-nums">{pct(m.agreement, 1)}</dd></div>
                <div><dt className="text-ink-500">labels learned</dt><dd className="mt-0.5 text-sm tabular-nums">{num(m.labels_seen)}</dd></div>
                <div><dt className="text-ink-500">projects</dt><dd className="mt-0.5 text-sm tabular-nums">{num(m.projects)}</dd></div>
              </dl>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

/* ------------------------------------------------------------ API keys */
export function Keys() {
  const [keys, setKeys] = useState<any[] | null>(null);
  const [name, setName] = useState("");
  const [fresh, setFresh] = useState("");
  const load = () => api("/api/keys").then((r) => setKeys(r.keys));
  useEffect(() => { load(); }, []);
  async function create(e: FormEvent) {
    e.preventDefault();
    const r = await api("/api/keys", { method: "POST", json: { name: name || "default" } });
    setFresh(r.key);
    setName("");
    load();
  }
  return (
    <>
      <PageHeader title="API keys" sub="For the Python library and the REST API." />
      <form onSubmit={create} className="card flex flex-wrap items-end gap-3 p-5">
        <div className="min-w-60 flex-1"><label className="label">Key name</label><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="training cluster" /></div>
        <button className="btn btn-primary"><KeyRound className="h-4 w-4" /> Create key</button>
      </form>
      {fresh && (
        <div className="mt-4 rounded-xl border border-wheat-500/40 bg-wheat-400/5 p-4">
          <div className="text-sm font-semibold text-wheat-300">Copy your key now. It is shown only once.</div>
          <div className="mt-3"><CodeBlock code={fresh} /></div>
        </div>
      )}
      <div className="card mt-6 overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="border-b border-ink-700 text-left text-xs uppercase tracking-wider text-ink-500"><tr><th className="px-4 py-3">Name</th><th className="px-4 py-3">Key</th><th className="px-4 py-3">Created</th><th className="px-4 py-3">Last used</th><th /></tr></thead>
          <tbody>
            {keys?.map((k) => (
              <tr key={k.id} className="border-b border-ink-800 last:border-0">
                <td className="px-4 py-3">{k.name}</td>
                <td className="px-4 py-3 font-mono text-ink-400">{k.prefix}…</td>
                <td className="px-4 py-3 text-ink-400">{ago(k.created)}</td>
                <td className="px-4 py-3 text-ink-400">{ago(k.last_used)}</td>
                <td className="px-4 py-3 text-right"><button className="text-ink-500 hover:text-rose-400" title="Delete" onClick={async () => { await api(`/api/keys/${k.id}`, { method: "DELETE" }); load(); }}><Trash2 className="h-4 w-4" /></button></td>
              </tr>
            ))}
            {keys && !keys.length && <tr><td colSpan={5} className="px-4 py-8 text-center text-ink-500">No keys yet.</td></tr>}
          </tbody>
        </table>
      </div>
      <h2 className="mb-3 mt-10 font-semibold">Install the library</h2>
      <CodeBlock lang="shell" code={`pip install https://github.com/SergiuDeveloper/vector-relay/releases/latest/download/vector_relay-0.1.0-py3-none-any.whl`} />
    </>
  );
}

/* ------------------------------------------------------------ contact messages */
export function Messages() {
  const [msgs, setMsgs] = useState<any[] | null>(null);
  useEffect(() => { api("/api/messages").then((r) => setMsgs(r.messages)); }, []);
  return (
    <>
      <PageHeader title="Messages" sub="Sent through the contact form." />
      {!msgs ? <Spinner /> : !msgs.length ? <Empty icon={<Inbox className="h-8 w-8" />} title="No messages yet" /> : (
        <div className="space-y-3">
          {msgs.map((m) => (
            <div key={m.id} className="card p-5">
              <div className="flex flex-wrap justify-between gap-2 text-sm">
                <div><b>{m.name}</b> <a className="text-wheat-400" href={`mailto:${m.email}`}>{m.email}</a></div>
                <div className="text-ink-500">{ago(m.created)}</div>
              </div>
              {m.subject && <div className="mt-2 font-medium">{m.subject}</div>}
              <p className="mt-2 whitespace-pre-wrap text-sm text-ink-300">{m.body}</p>
            </div>
          ))}
        </div>
      )}
    </>
  );
}

export function AppDql() {
  return <div className="-mx-6 -my-16"><DqlDocs /></div>;
}
