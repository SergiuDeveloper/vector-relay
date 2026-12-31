import { BarChart3, BookOpen, Boxes, Brain, Inbox, KeyRound, LogOut, Menu, X } from "lucide-react";
import { ReactNode, createContext, useContext, useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { AkpBadge, AkpMark, Logo, Spinner } from "./ui";

export function Footer() {
  return (
    <footer className="border-t border-ink-700 bg-ink-900">
      <div className="mx-auto grid max-w-6xl gap-10 px-6 py-12 md:grid-cols-[1.4fr_1fr_1fr]">
        <div>
          <Logo />
          <p className="mt-3 max-w-sm text-sm text-ink-400">
            Curate datasets in plain language. Accurate results, cheaper with every row.
          </p>
          <div className="mt-5 flex flex-wrap gap-2">
            <AkpBadge />
          </div>
        </div>
        <div className="text-sm">
          <div className="mb-3 font-semibold text-ink-200">Product</div>
          <ul className="space-y-2 text-ink-400">
            <li><Link className="hover:text-ink-100" to="/#how">How it works</Link></li>
            <li><Link className="hover:text-ink-100" to="/dql">The DQL language</Link></li>
            <li><Link className="hover:text-ink-100" to="/login">Sign in</Link></li>
            <li><Link className="hover:text-ink-100" to="/contact">Contact</Link></li>
            <li><a className="hover:text-ink-100" href="https://github.com/SergiuDeveloper/vector-relay" target="_blank" rel="noreferrer">Source code on GitHub</a></li>
          </ul>
        </div>
        <div className="text-sm">
          <div className="mb-3 font-semibold text-ink-200">About</div>
          <ul className="space-y-2 text-ink-400">
            <li>Made by <a className="text-ink-200 underline decoration-ink-600 underline-offset-4 hover:text-wheat-400" href="https://sergiu-nistor.com" target="_blank" rel="noreferrer">Sergiu Nistor</a></li>
            <li><a className="hover:text-ink-100" href="https://www.agent-knowledge-protocol.com" target="_blank" rel="noreferrer">Agent Knowledge Protocol</a></li>
            <li><Link className="hover:text-ink-100" to="/terms">Terms</Link></li>
            <li><Link className="hover:text-ink-100" to="/privacy">Privacy</Link></li>
          </ul>
        </div>
      </div>
      <div className="border-t border-ink-700 py-5 text-center text-xs text-ink-500">
        © 2027 Sergiu Nistor · <a href="https://sergiu-nistor.com" className="hover:text-ink-300">sergiu-nistor.com</a> · <a href="https://github.com/SergiuDeveloper/vector-relay" target="_blank" rel="noreferrer" className="hover:text-ink-300">GitHub</a>
      </div>
    </footer>
  );
}

async function signOut(go: (to: string) => void) {
  await api("/api/auth/logout", { method: "POST" }).catch(() => {});
  go("/");
}

export function PublicLayout() {
  const [open, setOpen] = useState(false);
  const [signedIn, setSignedIn] = useState(false);
  const loc = useLocation();
  const nav = useNavigate();
  useEffect(() => { api("/api/auth/me").then(() => setSignedIn(true)).catch(() => setSignedIn(false)); }, [loc.pathname]);
  const out = () => signOut((to) => { setSignedIn(false); nav(to); });
  useEffect(() => {
    setOpen(false);
    if (loc.hash) setTimeout(() => document.querySelector(loc.hash)?.scrollIntoView({ behavior: "smooth" }), 50);
    else window.scrollTo(0, 0);
  }, [loc.pathname, loc.hash]);
  const links = (
    <>
      <Link to="/#how" className="hover:text-ink-100">How it works</Link>
      <Link to="/#features" className="hover:text-ink-100">Features</Link>
      <Link to="/dql" className="hover:text-ink-100">DQL</Link>
      <Link to="/contact" className="hover:text-ink-100">Contact</Link>
    </>
  );
  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-40 border-b border-ink-700/80 bg-white/80 backdrop-blur-md">
        <div className="mx-auto flex h-16 max-w-6xl items-center justify-between px-6">
          <div className="flex min-w-0 items-center gap-3">
            <Link to="/" className="flex items-center"><Logo /></Link>
            <AkpMark className="lg:inline-flex" />
          </div>
          <nav className="hidden items-center gap-7 text-sm font-medium text-ink-400 md:flex">{links}</nav>
          <div className="flex items-center gap-3">
            {signedIn ? (
              <>
                <button onClick={out} className="btn btn-ghost hidden md:inline-flex"><LogOut className="h-4 w-4" /> Sign out</button>
                <Link to="/app" className="btn btn-primary hidden md:inline-flex">Open the app</Link>
              </>
            ) : <Link to="/login" className="btn btn-primary hidden md:inline-flex">Sign in</Link>}
            <button className="md:hidden" onClick={() => setOpen(!open)} aria-label="Menu">{open ? <X /> : <Menu />}</button>
          </div>
        </div>
        {open && <nav className="flex flex-col gap-4 border-t border-ink-800 px-6 py-4 text-sm text-ink-300 md:hidden">{links}{signedIn
          ? <><Link to="/app" className="text-wheat-400">Open the app</Link><button onClick={out} className="text-left text-ink-300">Sign out</button></>
          : <Link to="/login" className="text-wheat-400">Sign in</Link>}</nav>}
      </header>
      <Outlet />
      <Footer />
    </div>
  );
}

/* ------------------------------------------------------------ the signed-in app */
interface Me { id: string; email: string; name: string; role?: string }
const MeCtx = createContext<Me | null>(null);
export const useMe = () => useContext(MeCtx);

export function AppLayout() {
  const [me, setMe] = useState<Me | null>(null);
  const [limits, setLimits] = useState<any>(null);
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  const loc = useLocation();
  useEffect(() => {
    api("/api/auth/me").then((r) => setMe(r.account)).catch(() => nav("/login?next=" + encodeURIComponent(loc.pathname)));
    api("/api/limits").then(setLimits).catch(() => {});
  }, []);
  useEffect(() => setOpen(false), [loc.pathname]);
  if (!me) return <div className="flex h-screen items-center justify-center"><Spinner className="h-6 w-6 text-wheat-400" /></div>;
  const item = (to: string, icon: ReactNode, label: string, end = false) => (
    <NavLink to={to} end={end}
      className={({ isActive }) => `flex items-center gap-3 rounded-lg px-3 py-2 text-sm transition ${isActive ? "bg-wheat-400/[0.08] font-medium text-wheat-300" : "text-ink-400 hover:bg-ink-850 hover:text-ink-100"}`}>
      {icon}{label}
    </NavLink>
  );
  const side = (
    <div className="flex h-full flex-col">
      <div className="px-3 pb-6 pt-1">
        <Link to="/" className="flex items-center"><Logo /></Link>
        <AkpMark stacked className="mt-2.5" />
      </div>
      <nav className="space-y-1">
        {item("/app", <BarChart3 className="h-4 w-4" />, "Overview", true)}
        {item("/app/projects", <Boxes className="h-4 w-4" />, "Projects")}
        {me.role === "owner" && item("/app/models", <Brain className="h-4 w-4" />, "Learned rules")}
        {item("/app/keys", <KeyRound className="h-4 w-4" />, "API keys")}
        {me.role !== "judge" && item("/app/messages", <Inbox className="h-4 w-4" />, "Messages")}
        {item("/app/dql", <BookOpen className="h-4 w-4" />, "DQL reference")}
      </nav>
      <div className="mt-auto space-y-3">
        {limits?.role === "judge" && (
          <div className="rounded-lg border border-wheat-500/30 bg-wheat-400/5 p-3 text-xs text-ink-300">
            <div className="font-semibold text-wheat-300">Guest access</div>
            Up to {limits.max_rows.toLocaleString()} rows per project, with a daily limit
            ({Math.min(100, Math.round(100 * limits.spent_today / limits.daily_usd))}% used today).
          </div>
        )}
        <div className="flex items-center justify-between rounded-lg border border-ink-700 bg-ink-950 px-3 py-2.5">
          <div className="min-w-0">
            <div className="truncate text-sm font-medium">{me.name}</div>
            <div className="truncate text-xs text-ink-500">{me.email}</div>
          </div>
          <button className="btn btn-ghost shrink-0 px-2.5 py-1.5 text-xs" onClick={() => signOut(nav)}>
            <LogOut className="h-3.5 w-3.5" /> Sign out
          </button>
        </div>
      </div>
    </div>
  );
  return (
    <MeCtx.Provider value={me}>
      <div className="flex min-h-screen">
        <aside className="sticky top-0 hidden h-screen w-60 shrink-0 border-r border-ink-700 bg-ink-900 p-4 lg:block">{side}</aside>
        {open && (
          <div className="fixed inset-0 z-50 bg-ink-100/30 lg:hidden" onClick={() => setOpen(false)}>
            <aside className="h-full w-64 border-r border-ink-700 bg-ink-900 p-4" onClick={(e) => e.stopPropagation()}>{side}</aside>
          </div>
        )}
        <main className="flex min-w-0 flex-1 flex-col">
          <div className="flex h-14 items-center border-b border-ink-700 bg-ink-900 px-4 lg:hidden">
            <button onClick={() => setOpen(true)} aria-label="Menu"><Menu /></button>
            <Link to="/app" className="ml-3 flex items-center"><Logo size={24} /></Link>
            <AkpMark iconOnly className="ml-2" />
          </div>
          <div className="mx-auto w-full max-w-7xl flex-1 px-5 py-8 lg:px-10"><Outlet /></div>
          <Footer />
        </main>
      </div>
    </MeCtx.Provider>
  );
}

export function PageHeader({ title, sub, actions }: { title: ReactNode; sub?: ReactNode; actions?: ReactNode }) {
  return (
    <div className="mb-7 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        {sub && <p className="mt-1 text-sm text-ink-400">{sub}</p>}
      </div>
      {actions && <div className="flex flex-wrap gap-2">{actions}</div>}
    </div>
  );
}
