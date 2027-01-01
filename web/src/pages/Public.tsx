import { ArrowRight, Check, Lock } from "lucide-react";
import { FormEvent, ReactNode, useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { DqlEditor } from "../components/Dql";
import { ErrorNote, AkpMark, Logo, Spinner } from "../components/ui";
import { api } from "../lib/api";

export function Login() {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  const nav = useNavigate();
  const [sp] = useSearchParams();
  useEffect(() => { api("/api/auth/me").then(() => nav(sp.get("next") || "/app")).catch(() => {}); }, []);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      await api("/api/auth/login", { method: "POST", json: { email, password } });
      nav(sp.get("next") || "/app");
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }
  return (
    <div className="relative flex min-h-[80vh] items-center justify-center px-6 py-16">
      <div className="grain absolute inset-0 opacity-60 [mask-image:radial-gradient(ellipse,black,transparent_65%)]" />
      <form onSubmit={submit} className="card glow fade-up relative w-full max-w-sm p-7">
        <div className="flex flex-wrap items-center gap-3"><Logo size={34} /><AkpMark /></div>
        <h1 className="mt-5 text-xl font-semibold">Sign in</h1>
        <p className="mt-1 text-sm text-ink-400">Access is by invitation. Use the access password you were given.</p>
        <div className="mt-6 space-y-4">
          <div>
            <label className="label" htmlFor="email">Email</label>
            <input id="email" className="input" type="email" required autoComplete="email" value={email} onChange={(e) => setEmail(e.target.value)} />
          </div>
          <div>
            <label className="label" htmlFor="pw">Access password</label>
            <input id="pw" className="input" type="password" required autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} />
          </div>
          <ErrorNote>{err}</ErrorNote>
          <button className="btn btn-primary w-full justify-center py-2.5" disabled={busy}>
            {busy ? <Spinner /> : <Lock className="h-4 w-4" />} Sign in
          </button>
        </div>
        <p className="mt-5 text-center text-xs text-ink-500">No password? <Link to="/contact" className="text-wheat-400 hover:underline">Ask for access</Link></p>
      </form>
    </div>
  );
}

function Prose({ title, updated, children }: { title: string; updated?: string; children: ReactNode }) {
  return (
    <div className="mx-auto max-w-3xl px-6 py-16">
      <h1 className="text-3xl font-semibold tracking-tight">{title}</h1>
      {updated && <p className="mt-2 text-sm text-ink-500">Last updated {updated}</p>}
      <div className="prose-vector-relay mt-8 space-y-5 text-[0.95rem] leading-relaxed text-ink-300 [&_h2]:mt-9 [&_h2]:text-lg [&_h2]:font-semibold [&_h2]:text-ink-100 [&_a]:text-wheat-400 [&_a:hover]:underline [&_li]:ml-5 [&_li]:list-disc [&_li]:mt-1.5 [&_code]:font-mono [&_code]:text-sm [&_code]:text-wheat-300">
        {children}
      </div>
    </div>
  );
}

export function Terms() {
  return (
    <Prose title="Terms of use" updated="1 January 2027">
      <p>These terms cover your use of this VectorRelay server and its website, run by Sergiu Nistor ("we"). By signing in you agree to them.</p>
      <h2>Access</h2>
      <p>Access is by invitation and needs an access password. Keep it to yourself. We may limit, suspend or end any account at any time, for example to stop abuse or to control costs. Guest accounts have limits on rows and on daily use.</p>
      <h2>Your data</h2>
      <p>You keep all rights to the datasets you bring and to the results VectorRelay produces from them. You must have the right to use every dataset you bring, and you must not bring personal data about others, health information, or anything unlawful.</p>
      <p>To decide what to keep, VectorRelay sends parts of your rows to its AI service provider (Google), and for FACTUAL and SUPPORTED checks it sends text to the Agent Knowledge Protocol. Do not use VectorRelay for data you may not share with those services.</p>
      <h2>Improving the service</h2>
      <p>VectorRelay keeps numeric data derived from the rows it processes, to make later runs in every project on this server faster and cheaper. It does not keep the rows themselves. If a dataset must not contribute to this, do not run it here.</p>
      <h2>Acceptable use</h2>
      <ul>
        <li>Do not try to get around access controls, limits or rate limits.</li>
        <li>Do not use VectorRelay to build datasets meant to harm people, or to make medical, legal or financial decisions about individuals.</li>
        <li>Follow the terms of the datasets and services you use through VectorRelay, including those of the AI service provider we use.</li>
      </ul>
      <h2>No warranty</h2>
      <p>VectorRelay is provided as it is, without warranties of any kind. Results can be wrong; check results before relying on them. To the extent the law allows, we are not liable for indirect or consequential losses, or for lost data.</p>
      <h2>Changes and contact</h2>
      <p>We may update these terms; the date above shows the latest version. Questions go through the <Link to="/contact">contact form</Link>.</p>
    </Prose>
  );
}

export function Privacy() {
  return (
    <Prose title="Privacy policy" updated="1 January 2027">
      <p>This policy explains what this VectorRelay server stores and why. It is run by Sergiu Nistor (<a href="https://sergiu-nistor.com" target="_blank" rel="noreferrer">sergiu-nistor.com</a>).</p>
      <h2>What we store</h2>
      <ul>
        <li><b>Your account:</b> your email address and name, used to sign you in and to keep your projects apart.</li>
        <li><b>Your projects:</b> which Hugging Face dataset each project reads, a sample of 25 rows, your constitutions and DQL, run results that were not sent to the Hub (up to 5,000 rows a run) and usage statistics, stored on this server's disk. Rows are streamed from Hugging Face during a run and not kept. A Hugging Face token you give is stored to read and write the datasets you named, and nothing else.</li>
        <li><b>API keys</b> you create, stored only as a one-way hash.</li>
        <li><b>Hugging Face tokens</b> you add, used only to read the datasets and push the results you ask for. They are never shown back to the website.</li>
        <li><b>Contact messages:</b> what you send through the contact form, so we can reply. They are stored here and emailed to us through Resend.</li>
      </ul>
      <h2>What we send to others</h2>
      <ul>
        <li><b>Our AI service provider (Google):</b> rows, or the columns a rule needs, to decide or to check a decision. We use its free tier for now, under whose terms Google may use what is sent to improve its products, and people may review it. Do not run sensitive, confidential or personal data through VectorRelay.</li>
        <li><b>Agent Knowledge Protocol:</b> short searches and queries about the claims in a text, for FACTUAL and SUPPORTED checks.</li>
        <li><b>Hugging Face:</b> only when you import from it or push a result to it.</li>
        <li><b>Google Tag Manager and Google Analytics:</b> which pages are visited and how, to see how the website is used. Google may set analytics cookies for this. Your datasets, rules and results are never sent to it.</li>
      </ul>
      <p>We do not sell data or show ads. Besides the analytics cookies above, the only cookie is the sign-in session cookie.</p>
      <h2>Keeping and deleting</h2>
      <p>Deleting a project deletes its sample, its runs and the results stored here (datasets on the Hub stay yours to delete). The numeric data derived from them stays. To delete your account or ask what we hold about you, use the <Link to="/contact">contact form</Link>.</p>
    </Prose>
  );
}

export function Contact() {
  const [f, setF] = useState({ name: "", email: "", subject: "", message: "" });
  const [sent, setSent] = useState(false);
  const [err, setErr] = useState("");
  const [busy, setBusy] = useState(false);
  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setErr("");
    try {
      await api("/api/contact", { method: "POST", json: f });
      setSent(true);
    } catch (e: any) {
      setErr(e.message);
    } finally {
      setBusy(false);
    }
  }
  const set = (k: keyof typeof f) => (e: any) => setF({ ...f, [k]: e.target.value });
  return (
    <div className="mx-auto grid max-w-5xl gap-12 px-6 py-16 md:grid-cols-[1fr_1.2fr]">
      <div>
        <h1 className="text-3xl font-semibold tracking-tight">Contact</h1>
        <p className="mt-3 text-ink-300">Ask for access, report a problem, or talk about using VectorRelay for your data. Messages go to Sergiu Nistor.</p>
        <p className="mt-6 text-sm text-ink-400">More about me and my research at <a href="https://sergiu-nistor.com" target="_blank" rel="noreferrer" className="text-wheat-400 hover:underline">sergiu-nistor.com</a>.</p>
      </div>
      {sent ? (
        <div className="card flex flex-col items-center justify-center p-10 text-center">
          <div className="flex h-12 w-12 items-center justify-center rounded-full bg-sage-500/15"><Check className="h-6 w-6 text-sage-400" /></div>
          <div className="mt-4 font-semibold">Thanks, your message is in.</div>
          <div className="mt-1 text-sm text-ink-400">You'll get a reply at {f.email}.</div>
        </div>
      ) : (
        <form onSubmit={submit} className="card space-y-4 p-6">
          <div className="grid gap-4 sm:grid-cols-2">
            <div><label className="label">Name</label><input className="input" value={f.name} onChange={set("name")} required /></div>
            <div><label className="label">Email</label><input className="input" type="email" value={f.email} onChange={set("email")} required /></div>
          </div>
          <div><label className="label">Subject</label><input className="input" value={f.subject} onChange={set("subject")} /></div>
          <div><label className="label">Message</label><textarea className="input min-h-36" value={f.message} onChange={set("message")} required /></div>
          <ErrorNote>{err}</ErrorNote>
          <button className="btn btn-primary" disabled={busy}>{busy ? <Spinner /> : <ArrowRight className="h-4 w-4" />} Send</button>
        </form>
      )}
    </div>
  );
}

const DQL_EXAMPLES: [string, string, string][] = [
  ["Languages and length", "Spanish or Romanian text of at least 300 characters.",
    `FILTER ("{text} is written in Spanish" OR "{text} is written in Romanian")\n   AND LENGTH({text}) >= 300`],
  ["Across columns", "Answers that really answer their question, from rated rows.",
    `FILTER "{answer} correctly answers {question}" AND {rating} >= 4`],
  ["Factual content", "Pages the Agent Knowledge Protocol finds nothing wrong with.",
    `FILTER FACTUAL({text}) AND NOT "{text} is advertising or spam"`],
  ["New columns", "A label, a number and a translation, then drop a column.",
    `DERIVE topic AS CATEGORY("the main topic of {text}", ['science', 'politics', 'other'])\nDERIVE reading_level AS NUMBER("the school grade needed to read {text}")\nDERIVE english AS TEXT("an English translation of {text}")\nDROP url`],
  ["No duplicates", "How-to pages, keeping one of each group of pages that say nearly the same.",
    `FILTER "{text} is a how-to guide" AND WORDS({text}) >= 50\nDEDUP {text} ABOVE 0.95`],
  ["Images", "Photos of animals, with the animal's name and a small grayscale copy.",
    `FILTER "{image} shows an animal" AND WIDTH({image}) >= 32\nDERIVE animal AS TEXT("the name of the animal in {image}")\nDERIVE thumbnail AS GRAYSCALE({image})`],
];

export function DqlDocs({ help }: { help?: string }) {
  const [text, setText] = useState(help || "");
  useEffect(() => { if (!help) api("/api/dql/help").then((r) => setText(r.help)).catch(() => {}); }, []);
  return (
    <div className="mx-auto max-w-5xl px-6 py-16">
      <div className="text-sm font-semibold text-wheat-400">Reference</div>
      <h1 className="mt-2 text-3xl font-semibold tracking-tight">DQL, the Data Querying Language</h1>
      <p className="mt-4 max-w-3xl text-ink-300">
        DQL describes what to keep from a dataset and how to change it. Its building blocks are plain English sentences about a
        row's columns, which VectorRelay judges true or false. AND, OR, NOT and comparisons join them into a tree. You rarely need to
        write DQL yourself: VectorRelay compiles your constitution into it, and you check and edit the result.
      </p>
      <div className="mt-10 grid gap-5 md:grid-cols-2">
        {DQL_EXAMPLES.map(([t, d, code]) => (
          <div key={t} className="card p-5">
            <div className="font-semibold">{t}</div>
            <div className="mb-3 mt-0.5 text-sm text-ink-400">{d}</div>
            <DqlEditor value={code} readOnly minRows={2} />
          </div>
        ))}
      </div>
      <h2 className="mt-14 text-xl font-semibold">Full reference</h2>
      <pre className="code card scroll-thin mt-4 overflow-x-auto whitespace-pre-wrap p-6 text-ink-200">{text || "Loading…"}</pre>
    </div>
  );
}
