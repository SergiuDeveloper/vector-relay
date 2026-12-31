import { Area, AreaChart, Bar, BarChart, CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { compact, num, pct } from "../lib/format";

const tip = { background: "#ffffff", border: "1px solid #e2e5ea", borderRadius: 10, fontSize: 12, color: "#1f2430", boxShadow: "0 8px 24px -8px rgb(16 24 40 / .18)" };
const axis = { stroke: "#98a0ae", tick: { fill: "#667085" }, fontSize: 11, tickLine: false } as const;
const GRID = "#eceef2";
const CURSOR = "#f3f4f7";
const ACCENT = "#4f46e5";
const GREEN = "#16a34a"; // kept
const GRAY = "#c9ced6"; // dropped

function ChartCard({ title, sub, legend, children }: { title: string; sub?: string; legend?: [string, string][]; children: any }) {
  return (
    <div className="card p-5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <div className="font-semibold">{title}</div>
          {sub && <div className="text-xs text-ink-500">{sub}</div>}
        </div>
        {legend && (
          <div className="flex gap-4 text-xs text-ink-400">
            {legend.map(([c, l]) => <span key={l} className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full" style={{ background: c }} />{l}</span>)}
          </div>
        )}
      </div>
      <div className="mt-4 h-56">{children}</div>
    </div>
  );
}

const day = (d: string) => new Date(d + "T00:00:00Z").toLocaleDateString("en-GB", { day: "numeric", month: "short" });

export function UsageCharts({ daily }: { daily: any[] }) {
  const data = daily.map((d) => ({ ...d, label: day(d.day) }));
  return (
    <div className="grid gap-4">
      <ChartCard title="Rows processed per day" legend={[[GREEN, "kept"], [GRAY, "dropped"]]}>
        <ResponsiveContainer>
          <BarChart data={data} margin={{ left: -12, right: 4 }}>
            <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
            <XAxis dataKey="label" {...axis} />
            <YAxis {...axis} tickFormatter={compact} />
            <Tooltip contentStyle={tip} cursor={{ fill: CURSOR }} formatter={(v: any, n: any) => [num(v), n]} />
            <Bar dataKey="kept" stackId="a" fill={GREEN} radius={[0, 0, 0, 0]} maxBarSize={36} />
            <Bar dataKey="dropped" stackId="a" fill={GRAY} radius={[4, 4, 0, 0]} maxBarSize={36} />
          </BarChart>
        </ResponsiveContainer>
      </ChartCard>
    </div>
  );
}

export function RunChart({ timeline }: { timeline: { rows: number; speed?: number }[] }) {
  // processing speed in rows a second as the run went on (computed by the server); slow at first, while calibrating
  const data = timeline.filter((t) => t.speed != null).map((t) => ({ rows: t.rows, speed: t.speed }));
  return (
    <ResponsiveContainer>
      <AreaChart data={data} margin={{ left: -6, right: 6, top: 6 }}>
        <CartesianGrid stroke={GRID} strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="rows" {...axis} tickFormatter={compact} />
        <YAxis {...axis} tickFormatter={compact} />
        <Tooltip contentStyle={tip} formatter={(v: any) => [`${Number(v).toLocaleString()} rows a second`, "speed"]} labelFormatter={(l) => `at row ${num(Number(l))}`} />
        <Area type="monotone" dataKey="speed" stroke={ACCENT} fill={ACCENT} fillOpacity={0.14} strokeWidth={2} isAnimationActive={false} />
      </AreaChart>
    </ResponsiveContainer>
  );
}
