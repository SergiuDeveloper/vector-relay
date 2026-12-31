import { Check, Copy, Loader2, X } from "lucide-react";
import { ReactNode, useEffect, useId, useState } from "react";

export function Logo({ size = 28, word = true }: { size?: number; word?: boolean }) {
  // one gradient id per logo: a shared id resolves to the first copy, which may sit in a hidden sidebar
  const gid = `vr-logo-${useId().replace(/[^a-zA-Z0-9_-]/g, "")}`;
  return (
    <span className="inline-flex items-center gap-2.5 align-middle leading-none">
      <svg width={size} height={size} viewBox="0 0 64 64" aria-hidden className="block shrink-0">
        <defs>
          <linearGradient id={gid} x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
            <stop offset="0" stopColor="#6366f1" />
            <stop offset="1" stopColor="#4338ca" />
          </linearGradient>
        </defs>
        <rect width="64" height="64" rx="15" fill={`url(#${gid})`} />
        <path d="M38.5 17H48L36.5 47H27z" fill="#fff" fillOpacity=".62" />
        <path d="M16 17h9.5L37 47h-9.5z" fill="#fff" />
      </svg>
      {word && <span className="block font-semibold tracking-tight text-[1.05rem] leading-none">VectorRelay</span>}
    </span>
  );
}

/** A small "Powered by Agent Knowledge Protocol" mark for navbars; on phones only the AKP logo shows. */
export function AkpMark({ iconOnly = false, stacked = false, className = "" }: { iconOnly?: boolean; stacked?: boolean; className?: string }) {
  if (stacked)   // narrow places (the sidebar): the short name, so it never runs past its column
    return (
      <a href="https://www.agent-knowledge-protocol.com" target="_blank" rel="noreferrer" title="Powered by Agent Knowledge Protocol"
        className={`inline-flex max-w-full items-center gap-2 rounded-full border border-ink-700 py-0.5 pl-0.5 pr-2.5 text-ink-400 hover:text-ink-100 transition ${className}`}>
        <img src="/akp.svg" alt="Agent Knowledge Protocol" className="h-4 w-4 shrink-0 rounded-full" />
        <span className="whitespace-nowrap text-[11px] leading-none">Powered by <b className="font-semibold text-ink-200">AKP</b></span>
      </a>
    );
  return (
    <a href="https://www.agent-knowledge-protocol.com" target="_blank" rel="noreferrer" title="Powered by Agent Knowledge Protocol"
      className={`inline-flex items-center gap-1.5 rounded-full border border-ink-700 py-0.5 pl-0.5 pr-0.5 text-[11px] leading-none text-ink-400 hover:text-ink-100 transition ${iconOnly ? "" : "sm:pr-2.5"} ${className}`}>
      <img src="/akp.svg" alt="Agent Knowledge Protocol" className="h-4 w-4 rounded-full" />
      {!iconOnly && <span className="hidden whitespace-nowrap sm:inline">Powered by <b className="font-semibold text-ink-200">Agent Knowledge Protocol</b></span>}
    </a>
  );
}

export function AkpBadge({ className = "" }: { className?: string }) {
  return (
    <a href="https://www.agent-knowledge-protocol.com" target="_blank" rel="noreferrer"
      className={`inline-flex items-center gap-2 rounded-full border border-ink-700 bg-ink-900 px-3 py-1.5 text-xs text-ink-200 hover:border-sage-500/50 hover:text-ink-100 transition ${className}`}>
      <img src="/akp.svg" alt="" className="h-5 w-5 rounded" />
      <span>Powered by <b className="text-ink-100">Agent Knowledge Protocol</b></span>
    </a>
  );
}

export function Spinner({ className = "" }: { className?: string }) {
  return <Loader2 className={`h-4 w-4 animate-spin ${className}`} />;
}

const tones: Record<string, string> = {
  trusted: "border-sage-500/30 text-sage-400 bg-sage-500/10",
  done: "border-sage-500/30 text-sage-400 bg-sage-500/10",
  ready: "border-sage-500/30 text-sage-400 bg-sage-500/10",
  learning: "border-sky-400/25 text-sky-400 bg-sky-400/[0.07]",
  running: "border-wheat-500/30 text-wheat-300 bg-wheat-400/[0.07]",
  queued: "border-wheat-500/30 text-wheat-300 bg-wheat-400/[0.07]",
  importing: "border-wheat-500/30 text-wheat-300 bg-wheat-400/[0.07]",
  benched: "border-rose-400/25 text-rose-400 bg-rose-400/[0.07]",
  failed: "border-rose-400/25 text-rose-400 bg-rose-400/[0.07]",
  cancelled: "border-ink-700 text-ink-400 bg-ink-850",
  interrupted: "border-ink-700 text-ink-400 bg-ink-850",
};

export function Badge({ children, tone }: { children: ReactNode; tone?: string }) {
  const t = tones[tone || String(children)] || "border-ink-700 text-ink-300 bg-ink-850";
  return (
    <span className={`chip ${t}`}>
      {(tone || children) === "running" && <span className="h-1.5 w-1.5 rounded-full bg-wheat-400 pulse-dot" />}
      {children}
    </span>
  );
}

export function Stat({ label, value, sub, accent }: { label: string; value: ReactNode; sub?: ReactNode; accent?: boolean }) {
  return (
    <div className="card p-4">
      <div className="text-[0.72rem] font-semibold uppercase tracking-wider text-ink-400">{label}</div>
      <div className={`mt-1.5 text-2xl font-semibold tabular-nums ${accent ? "text-wheat-400" : ""}`}>{value}</div>
      {sub && <div className="mt-1 text-xs text-ink-400">{sub}</div>}
    </div>
  );
}

export function Modal({ open, onClose, title, children, wide }: { open: boolean; onClose: () => void; title: string; children: ReactNode; wide?: boolean }) {
  useEffect(() => {
    const k = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [onClose]);
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 flex items-start justify-center overflow-y-auto bg-ink-100/30 p-4 pt-[8vh] backdrop-blur-[2px]" onMouseDown={onClose}>
      <div className={`card glow fade-up w-full ${wide ? "max-w-3xl" : "max-w-lg"} p-6`} onMouseDown={(e) => e.stopPropagation()}>
        <div className="mb-4 flex items-center justify-between">
          <h2 className="text-lg font-semibold">{title}</h2>
          <button onClick={onClose} className="text-ink-400 hover:text-ink-100" aria-label="Close"><X className="h-5 w-5" /></button>
        </div>
        {children}
      </div>
    </div>
  );
}

export function CodeBlock({ code, lang }: { code: string; lang?: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <div className="relative rounded-xl border border-ink-700 bg-ink-950">
      {lang && <div className="border-b border-ink-700 px-4 py-2 text-[0.7rem] font-semibold uppercase tracking-wider text-ink-500">{lang}</div>}
      <button className="absolute right-2.5 top-2 rounded-md p-1.5 text-ink-400 hover:bg-ink-800 hover:text-ink-100"
        onClick={() => { navigator.clipboard.writeText(code); setCopied(true); setTimeout(() => setCopied(false), 1500); }}
        aria-label="Copy">
        {copied ? <Check className="h-4 w-4 text-sage-400" /> : <Copy className="h-4 w-4" />}
      </button>
      <pre className="code scroll-thin overflow-x-auto p-4 text-ink-200">{code}</pre>
    </div>
  );
}

export function Empty({ icon, title, children }: { icon?: ReactNode; title: string; children?: ReactNode }) {
  return (
    <div className="card flex flex-col items-center px-6 py-14 text-center">
      {icon && <div className="mb-3 text-ink-500">{icon}</div>}
      <div className="font-semibold">{title}</div>
      {children && <div className="mt-1.5 max-w-md text-sm text-ink-400">{children}</div>}
    </div>
  );
}

export function ErrorNote({ children }: { children: ReactNode }) {
  if (!children) return null;
  return <div className="rounded-lg border border-rose-400/25 bg-rose-400/[0.06] px-3 py-2 text-sm text-rose-400">{children}</div>;
}
