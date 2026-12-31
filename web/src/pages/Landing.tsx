import { ArrowRight, Boxes, Brain, Database, FileText, Gauge, Image as ImageIcon, Layers, Sparkles, Split, Wand2 } from "lucide-react";
import { Link } from "react-router-dom";
import { Area, AreaChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { DqlEditor, ProgramView } from "../components/Dql";
import { AkpBadge, CodeBlock } from "../components/ui";

const EXAMPLE_DQL = `-- Spanish or Romanian pages only
FILTER ("{text} is written in Spanish" OR "{text} is written in Romanian")
   AND LENGTH({text}) >= 300
   AND NOT "{text} is advertising or spam"
   AND FACTUAL({text})
-- a new column with each page's topic
DERIVE topic AS CATEGORY("the main topic of {text}",
                         ['science', 'politics', 'culture', 'other'])
DROP url`;

const EXAMPLE_PROGRAM = {
  derives: [{ name: "topic", value: { type: "model", kind: "category", text: "the main topic of {text}", labels: ["science", "politics", "culture", "other"] } }],
  filter: {
    id: "a", type: "and", children: [
      { id: "o", type: "or", children: [
        { id: "s1", type: "sentence", text: "{text} is written in Spanish" },
        { id: "s2", type: "sentence", text: "{text} is written in Romanian" }] },
      { id: "c", type: "compare", op: ">=", left: { type: "func", fn: "length", column: "text" }, right: { type: "literal", value: 300 } },
      { id: "n", type: "not", child: { id: "s3", type: "sentence", text: "{text} is advertising or spam" } },
      { id: "f", type: "factual", mode: "factual", column: "text" },
    ],
  },
  drop: ["url"],
};

// An illustration of the shape of every run: the cost of each row falls as the run goes.
const CURVE = [100, 100, 98, 71, 44, 27, 18, 12, 9, 7, 6, 5, 4.5, 4, 3.8, 3.5].map((g, i) => ({ rows: (i + 1) * 128, cost: g }));

const FEATURES = [
  { icon: FileText, title: "A constitution, not code", text: "Describe the data you want in plain language. VectorRelay compiles it into DQL, a small language of sentences joined by AND, OR, NOT and comparisons, and draws it as a tree you can check." },
  { icon: Brain, title: "Accurate, and cheaper every row", text: "VectorRelay gets faster and cheaper as a run goes, without trading away accuracy: answers keep being checked from the first row to the last." },
  { icon: Boxes, title: "Faster on familiar ground", text: "Rules like ones already run on this server start fast. When two projects both need Romanian text, the second starts ahead." },
  { icon: Split, title: "Filter and transform", text: "Add columns with BOOLEAN, NUMBER, CATEGORY or TEXT, drop or keep columns, and write rules across several columns at once." },
  { icon: ImageIcon, title: "Text, images, audio and video", text: "Rows can mix columns of any kind. Filter photos by what they show, recordings by what is said in them, and videos by both, label them, or resize and convert images." },
  { icon: Sparkles, title: "Factuality, proved", text: "FACTUAL() checks the claims in a text column against the Agent Knowledge Protocol, where every answer is proved from facts. Rows with nothing to check, like fiction or chat, are passed over, not dropped." },
  { icon: Layers, title: "Streamed from the Hub and back", text: "Rows stream in from Hugging Face and kept rows stream back to your dataset on the Hub in Parquet shards, as they are found. Or read them as a PyTorch dataset." },
  { icon: Gauge, title: "No wasted work", text: "Rows already decided by one condition skip the rest, so no work is spent on a row once its answer is known." },
];

export default function Landing() {
  return (
    <div>
      {/* hero */}
      <section className="relative overflow-hidden">
        <div className="grain absolute inset-0 opacity-70 [mask-image:radial-gradient(ellipse_at_top,black,transparent_65%)]" />
        <div className="absolute inset-x-0 top-0 h-[420px] bg-[radial-gradient(60%_60%_at_50%_0%,rgb(79_70_229/0.08),transparent)]" />
        <div className="relative mx-auto max-w-6xl px-6 pb-20 pt-20 md:pt-28">
          <div className="fade-up mx-auto max-w-3xl text-center">
            <div className="mb-6 flex justify-center"><AkpBadge /></div>
            <h1 className="text-4xl font-semibold leading-[1.08] tracking-tight md:text-6xl">
              Curate datasets in <span className="text-wheat-400">plain language</span>.
            </h1>
            <p className="mx-auto mt-6 max-w-2xl text-lg text-ink-300">
              Say which rows to keep, drop or change, in a few sentences. VectorRelay turns them into rules and runs them over
              your whole dataset: accurate from the first row, and cheaper with every row after it.
            </p>
            <div className="mt-9 flex flex-wrap justify-center gap-3">
              <Link to="/login" className="btn btn-primary px-5 py-3 text-base">Start filtering <ArrowRight className="h-4 w-4" /></Link>
              <Link to="/dql" className="btn btn-ghost px-5 py-3 text-base">Read about DQL</Link>
            </div>
          </div>

          <div className="fade-up mx-auto mt-14 max-w-4xl" style={{ animationDelay: ".08s" }}>
            <div className="card glow overflow-hidden p-0">
              <video className="block aspect-video w-full bg-ink-950" src="/video/promo-5.mp4" poster="/video/promo-5.jpg"
                controls playsInline preload="metadata" aria-label="VectorRelay in one minute" />
            </div>
          </div>

          <div className="fade-up mt-16 grid gap-5 lg:grid-cols-[1fr_1.05fr]" style={{ animationDelay: ".12s" }}>
            <div className="card glow p-5">
              <div className="mb-3 flex items-center justify-between">
                <span className="text-xs font-semibold uppercase tracking-wider text-ink-400">Your constitution</span>
                <Wand2 className="h-4 w-4 text-wheat-400" />
              </div>
              <p className="rounded-xl border border-ink-700 bg-ink-950 p-4 text-[0.95rem] leading-relaxed text-ink-200">
                “Only pages in Spanish or Romanian, at least 300 characters, no advertising or spam, and nothing that is factually wrong.
                Tag each page with its topic, and drop the URL.”
              </p>
              <div className="my-4 flex items-center gap-2 text-xs text-ink-500"><div className="h-px flex-1 bg-ink-700" />compiled into DQL<div className="h-px flex-1 bg-ink-700" /></div>
              <DqlEditor value={EXAMPLE_DQL} readOnly minRows={9} />
            </div>
            <div className="card p-5">
              <div className="mb-4 text-xs font-semibold uppercase tracking-wider text-ink-400">The same rules, as a tree</div>
              <ProgramView program={EXAMPLE_PROGRAM} />
            </div>
          </div>
        </div>
      </section>

      {/* how */}
      <section id="how" className="border-t border-ink-800 bg-ink-900">
        <div className="mx-auto max-w-6xl px-6 py-20">
          <div className="max-w-2xl">
            <div className="text-sm font-semibold text-wheat-400">How it works</div>
            <h2 className="mt-2 text-3xl font-semibold tracking-tight">One pass, from raw data to a curated dataset.</h2>
            <p className="mt-4 text-ink-300">
              There is no setup phase. VectorRelay reads your dataset once. It gets faster and cheaper
              as the run goes, and keeps checking its answers along the way, so the quality stays and the cost falls.
            </p>
          </div>
          <div className="mt-12 grid gap-6 lg:grid-cols-[1fr_1.2fr]">
            <ol className="space-y-4">
              {[
                ["Create a project", "Point it at a dataset on the Hugging Face Hub: text, numbers, images, audio or video."],
                ["Write a constitution", "Say what to keep and what to add. VectorRelay compiles it into DQL and shows you the tree."],
                ["Run it", "Watch kept rows arrive, and the cost of each row fall."],
                ["Use the result", "Download it, push it to the Hugging Face Hub, or read it from PyTorch."],
              ].map(([t, d], i) => (
                <li key={t} className="card flex gap-4 p-4">
                  <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-wheat-400/15 font-mono text-sm font-bold text-wheat-300">{i + 1}</span>
                  <div><div className="font-semibold">{t}</div><div className="mt-0.5 text-sm text-ink-400">{d}</div></div>
                </li>
              ))}
            </ol>
            <div className="card p-5">
              <div className="flex flex-wrap items-baseline justify-between gap-2">
                <div className="font-semibold">Cost of each row during a run</div>
              </div>
              <div className="mt-1 text-xs text-ink-500">Illustration: the typical shape of a run over 2,000 rows</div>
              <div className="mt-4 h-64">
                <ResponsiveContainer>
                  <AreaChart data={CURVE} margin={{ left: -18, right: 6, top: 6 }}>
                    <CartesianGrid stroke="#eceef2" strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="rows" stroke="#98a0ae" tick={{ fill: "#667085" }} fontSize={11} tickLine={false} />
                    <YAxis stroke="#98a0ae" tick={{ fill: "#667085" }} fontSize={11} tickLine={false} unit="%" />
                    <Tooltip contentStyle={{ background: "#ffffff", border: "1px solid #e2e5ea", borderRadius: 10, fontSize: 12, color: "#1f2430", boxShadow: "0 8px 24px -8px rgb(16 24 40 / .18)" }}
                      formatter={(v: any) => [`${Number(v).toFixed(0)}% of the first row's cost`, "cost per row"]} labelFormatter={(l) => `after ${l} rows`} />
                    <Area type="monotone" dataKey="cost" stroke="#4f46e5" fill="#4f46e5" fillOpacity={0.14} strokeWidth={2} />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* features */}
      <section id="features" className="border-t border-ink-800">
        <div className="mx-auto max-w-6xl px-6 py-20">
          <div className="max-w-2xl">
            <div className="text-sm font-semibold text-wheat-400">Features</div>
            <h2 className="mt-2 text-3xl font-semibold tracking-tight">Everything a data curation run needs.</h2>
          </div>
          <div className="mt-10 grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            {FEATURES.map((f) => (
              <div key={f.title} className="card p-5 transition hover:border-ink-600">
                <f.icon className="h-5 w-5 text-wheat-400" />
                <div className="mt-3 font-semibold">{f.title}</div>
                <p className="mt-1.5 text-sm leading-relaxed text-ink-400">{f.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* code */}
      <section className="border-t border-ink-800 bg-ink-900">
        <div className="mx-auto grid max-w-6xl gap-10 px-6 py-20 lg:grid-cols-2">
          <div>
            <div className="text-sm font-semibold text-wheat-400">For your training code</div>
            <h2 className="mt-2 text-3xl font-semibold tracking-tight">The result is a dataset on the Hub.</h2>
            <p className="mt-4 text-ink-300">
              Kept rows land in your Hugging Face dataset as Parquet shards while the run goes. Load it like any other
              dataset, in any framework.
            </p>
            <div className="mt-6 flex flex-wrap gap-2">
              <span className="chip"><Database className="h-3 w-3" /> Hugging Face datasets</span>
              <span className="chip">Parquet and JSONL</span>
            </div>
          </div>
          <CodeBlock lang="python" code={`from datasets import load_dataset

ds = load_dataset("you/curated", split="train")
ds.with_format("torch")   # or "numpy", "pandas", "jax"`} />
        </div>
      </section>

      {/* cta */}
      <section className="border-t border-ink-800">
        <div className="mx-auto max-w-4xl px-6 py-20 text-center">
          <h2 className="text-3xl font-semibold tracking-tight">Write what you want. Keep only that.</h2>
          <p className="mx-auto mt-3 max-w-xl text-ink-300">VectorRelay is open source. Access to this server is by invitation while it is in early use.</p>
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <Link to="/login" className="btn btn-primary px-5 py-3">Sign in</Link>
            <Link to="/contact" className="btn btn-ghost px-5 py-3">Ask for access</Link>
          </div>
        </div>
      </section>
    </div>
  );
}
