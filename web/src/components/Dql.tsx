import { ArrowRight, Columns3, Image as ImageIcon, Plus, ShieldCheck, Sigma, Trash2, Type } from "lucide-react";
import { Fragment, ReactNode } from "react";

/* ------------------------------------------------------------ syntax highlighting */
const KW = /\b(DERIVE|AS|FILTER|DROP|KEEP|DEDUP|ABOVE|AND|OR|NOT|IN|CONTAINS|TRUE|FALSE)\b/;
const FN = /\b(BOOLEAN|NUMBER|CATEGORY|TEXT|FACTUAL|SUPPORTED|LENGTH|WORDS|WIDTH|HEIGHT|RESIZE|GRAYSCALE)\b/;
const TOKEN = /(--[^\n]*)|("(?:[^"\\]|\\.)*"?)|('(?:[^'\\]|\\.)*'?)|(\{[^{}\n]*\})|(\b[A-Za-z_]+\b)|(-?\d+(?:\.\d+)?)|(<=|>=|!=|=|<|>)/g;

function highlightSentence(s: string, key: string) {
  const parts = s.split(/(\{[^{}]*\})/g);
  return (
    <span key={key} className="text-wheat-300">
      {parts.map((p, i) => (p.startsWith("{") ? <span key={i} className="text-sky-400">{p}</span> : <Fragment key={i}>{p}</Fragment>))}
    </span>
  );
}

export function highlight(src: string): ReactNode[] {
  const out: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let i = 0;
  TOKEN.lastIndex = 0;
  while ((m = TOKEN.exec(src))) {
    if (m.index > last) out.push(src.slice(last, m.index));
    const t = m[0];
    const k = `t${i++}`;
    if (m[1]) out.push(<span key={k} className="text-ink-500 italic">{t}</span>);
    else if (m[2]) out.push(highlightSentence(t, k));
    else if (m[3]) out.push(<span key={k} className="text-sage-400">{t}</span>);
    else if (m[4]) out.push(<span key={k} className="text-sky-400">{t}</span>);
    else if (m[5] && KW.test(t)) out.push(<span key={k} className="font-semibold text-violet-400">{t}</span>);
    else if (m[5] && FN.test(t)) out.push(<span key={k} className="text-rose-400">{t}</span>);
    else if (m[6] || m[7]) out.push(<span key={k} className="text-sage-400">{t}</span>);
    else out.push(t);
    last = m.index + t.length;
  }
  out.push(src.slice(last));
  return out;
}

export function DqlEditor({ value, onChange, errorLine, readOnly, minRows = 10 }: {
  value: string; onChange?: (v: string) => void; errorLine?: number | null; readOnly?: boolean; minRows?: number;
}) {
  const lines = Math.max(minRows, value.split("\n").length);
  const pad = "\n".repeat(Math.max(0, lines - value.split("\n").length));
  return (
    <div className="scroll-thin overflow-x-auto rounded-xl border border-ink-700 bg-ink-950 focus-within:border-wheat-500 focus-within:ring-3 focus-within:ring-wheat-400/15">
      <div className="flex min-w-full w-max">
        <div className="code sticky left-0 z-10 select-none border-r border-ink-700 bg-ink-950 px-3 py-3 text-right text-ink-500/70" aria-hidden>
          {Array.from({ length: lines }, (_, i) => (
            <div key={i} className={errorLine === i + 1 ? "text-rose-400" : ""}>{i + 1}</div>
          ))}
        </div>
        <div className="relative flex-1">
          <pre aria-hidden className="code m-0 whitespace-pre px-3 py-3 pr-8 text-ink-200">{highlight(value)}{pad}{"\n"}</pre>
          <textarea
            value={value}
            readOnly={readOnly}
            spellCheck={false}
            wrap="off"
            onChange={(e) => onChange?.(e.target.value)}
            className="code absolute inset-0 h-full w-full resize-none overflow-hidden whitespace-pre bg-transparent px-3 py-3 text-transparent caret-wheat-400 outline-none"
            placeholder={'FILTER "{text} is written in Romanian" AND LENGTH({text}) > 300'}
          />
        </div>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------ the tree */
const COLS = /(\{[^{}]+\})/g;

function Sentence({ text }: { text: string }) {
  return (
    <span className="leading-snug">
      {text.split(COLS).map((p, i) =>
        p.startsWith("{") ? (
          <span key={i} className="mx-0.5 rounded-md border border-sky-400/20 bg-sky-400/[0.07] px-1.5 py-px font-mono text-[0.78rem] text-sky-400">{p.slice(1, -1)}</span>
        ) : (
          <Fragment key={i}>{p}</Fragment>
        ),
      )}
    </span>
  );
}

function valueText(v: any): string {
  if (!v) return "?";
  if (v.type === "column") return `{${v.name}}`;
  if (v.type === "func") return `${v.fn.toUpperCase()}({${v.column}})`;
  if (v.type === "literal") return Array.isArray(v.value) ? `[${v.value.map((x: any) => JSON.stringify(x)).join(", ")}]` : JSON.stringify(v.value);
  return "?";
}

export type Why = Record<string, [any, string]>;

function Verdict({ id, why }: { id: string; why?: Why }) {
  const w = why?.[id];
  if (!w) return why ? <span className="chip border-ink-700 text-ink-500">skipped</span> : null;
  const [v, src] = w;
  const tone = v === true ? "text-sage-400 border-sage-500/40" : v === false ? "text-rose-400 border-rose-400/40" : "text-ink-400 border-ink-600";
  return (
    <span className={`chip ${tone}`} title={src === "rule" ? "computed" : "decided"}>
      {v === true ? "true" : v === false ? "false" : "unknown"}
    </span>
  );
}

export function TreeNode({ node, why, depth = 0 }: { node: any; why?: Why; depth?: number }) {
  if (!node) return null;
  if (node.type === "and" || node.type === "or") {
    const isAnd = node.type === "and";
    return (
      <div className={`rounded-xl border ${isAnd ? "border-violet-400/20 bg-violet-400/[0.03]" : "border-wheat-500/25 bg-wheat-400/[0.03]"} p-2.5`}>
        <div className={`mb-2 inline-flex items-center gap-1.5 rounded-md px-2 py-0.5 text-[0.7rem] font-bold tracking-wider ${isAnd ? "bg-violet-400/10 text-violet-400" : "bg-wheat-400/10 text-wheat-300"}`}>
          {isAnd ? "ALL OF" : "ANY OF"}
        </div>
        <div className="space-y-2">
          {node.children.map((c: any, i: number) => (
            <div key={c.id || i} className="flex items-stretch gap-2">
              <div className={`w-0.5 shrink-0 rounded ${isAnd ? "bg-violet-400/25" : "bg-wheat-500/30"}`} />
              <div className="min-w-0 flex-1"><TreeNode node={c} why={why} depth={depth + 1} /></div>
            </div>
          ))}
        </div>
      </div>
    );
  }
  if (node.type === "not") {
    return (
      <div className="flex items-start gap-2">
        <span className="mt-2.5 rounded-md bg-rose-400/10 px-2 py-0.5 text-[0.7rem] font-bold tracking-wider text-rose-400">NOT</span>
        <div className="min-w-0 flex-1"><TreeNode node={node.child} why={why} depth={depth + 1} /></div>
      </div>
    );
  }
  if (node.type === "sentence") {
    return (
      <div className="flex items-start justify-between gap-3 rounded-lg border border-ink-700 bg-ink-900 px-3 py-2.5 text-sm">
        <div className="flex min-w-0 items-start gap-2.5">
          <Type className="mt-0.5 h-4 w-4 shrink-0 text-wheat-400" />
          <Sentence text={node.text} />
        </div>
        <Verdict id={node.id} why={why} />
      </div>
    );
  }
  if (node.type === "factual") {
    return (
      <div className="flex items-start justify-between gap-3 rounded-lg border border-sage-500/25 bg-sage-500/[0.05] px-3 py-2.5 text-sm">
        <div className="flex min-w-0 items-start gap-2.5">
          <img src="/akp.svg" className="mt-px h-5 w-5 shrink-0 rounded" alt="" />
          <div className="min-w-0 space-y-1">
            <div className="leading-5">
              <b className="font-semibold">{node.mode === "supported" ? "Proved" : "Not contradicted"}</b>{" "}
              by the Agent Knowledge Protocol: <Sentence text={`{${node.column}}`} />
            </div>
            <div className="text-xs leading-4 text-ink-400">
              Only rows that state checkable facts are checked{node.mode === "supported" ? "; the rest count as not proved" : "; the rest pass"}.
            </div>
            <a href="https://www.agent-knowledge-protocol.com/" target="_blank" rel="noreferrer"
              className="inline-block text-xs font-medium leading-4 text-sage-500 hover:underline">Powered by AKP</a>
          </div>
        </div>
        <Verdict id={node.id} why={why} />
      </div>
    );
  }
  if (node.type === "compare") {
    return (
      <div className="flex items-center justify-between gap-3 rounded-lg border border-ink-700 bg-ink-900 px-3 py-2 text-sm">
        <div className="flex items-center gap-2.5 font-mono text-[0.82rem]">
          <Sigma className="h-4 w-4 text-sage-400" />
          <span className="text-sky-400">{valueText(node.left)}</span>
          <span className="text-violet-400">{node.op}</span>
          <span className="text-sage-400">{valueText(node.right)}</span>
        </div>
        <Verdict id={node.id} why={why} />
      </div>
    );
  }
  if (node.type === "const") return <span className="chip">{String(node.value)}</span>;
  return null;
}

function deriveDesc(v: any): ReactNode {
  if (v.type === "model") {
    const kind = { boolean: "true or false", number: "a number", category: "one label", text: "text" }[v.kind as string];
    return (
      <>
        <span className="text-ink-400">{kind} · </span>
        <Sentence text={v.text} />
        {v.labels && <div className="mt-1.5 flex flex-wrap gap-1">{v.labels.map((l: string) => <span key={l} className="chip text-ink-300">{l}</span>)}</div>}
      </>
    );
  }
  if (v.type === "image_op") return <span className="font-mono text-[0.82rem]">{v.op.toUpperCase()}({`{${v.column}}`}{v.size ? `, ${v.size}` : ""})</span>;
  if (v.type === "factual") return <span>{v.mode} check of <Sentence text={`{${v.column}}`} />{" "}
    <a href="https://www.agent-knowledge-protocol.com/" target="_blank" rel="noreferrer" className="chip inline-flex items-center gap-1 text-sage-500"><img src="/akp.svg" className="h-3.5 w-3.5 rounded" alt="" />Powered by AKP</a></span>;
  return <span className="font-mono text-[0.82rem]">{valueText(v)}</span>;
}

export function ProgramView({ program, why }: { program: any; why?: Why }) {
  if (!program) return null;
  const { filter, derives = [], drop = [], keep = [] } = program;
  return (
    <div className="space-y-5">
      {derives.length > 0 && (
        <section>
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-400"><Plus className="h-3.5 w-3.5" /> New columns</div>
          <div className="space-y-2">
            {derives.map((d: any) => (
              <div key={d.name} className="flex items-start gap-3 rounded-lg border border-ink-700 bg-ink-900 px-3 py-2.5 text-sm">
                <span className="mt-px shrink-0 rounded-md bg-sky-400/10 px-2 py-0.5 font-mono text-[0.78rem] text-sky-400">{d.name}</span>
                <ArrowRight className="mt-1 h-3.5 w-3.5 shrink-0 text-ink-500" />
                <div className="min-w-0">{d.value.type === "image_op" ? <span className="inline-flex items-center gap-1.5"><ImageIcon className="h-4 w-4 text-ink-400" />{deriveDesc(d.value)}</span> : deriveDesc(d.value)}</div>
              </div>
            ))}
          </div>
        </section>
      )}
      {filter && (
        <section>
          <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-400"><ShieldCheck className="h-3.5 w-3.5" /> Keep a row when</div>
          <TreeNode node={filter} why={why} />
        </section>
      )}
      {(drop.length > 0 || keep.length > 0) && (
        <section className="flex flex-wrap gap-4">
          {keep.length > 0 && (
            <div>
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-400"><Columns3 className="h-3.5 w-3.5" /> Only these columns</div>
              <div className="flex flex-wrap gap-1.5">{keep.map((c: string) => <span key={c} className="chip text-sky-400">{c}</span>)}</div>
            </div>
          )}
          {drop.length > 0 && (
            <div>
              <div className="mb-2 flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-ink-400"><Trash2 className="h-3.5 w-3.5" /> Dropped columns</div>
              <div className="flex flex-wrap gap-1.5">{drop.map((c: string) => <span key={c} className="chip text-rose-400 line-through decoration-rose-400/50">{c}</span>)}</div>
            </div>
          )}
        </section>
      )}
    </div>
  );
}
