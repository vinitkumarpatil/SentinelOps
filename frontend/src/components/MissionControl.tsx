"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Database,
  DollarSign,
  Flame,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Terminal,
  Wrench,
  XCircle,
  Zap,
} from "lucide-react";

import type {
  DecisionResponse,
  FaultType,
  IncidentStatus,
  MetricsOverviewResponse,
  RemediationPlan,
  RetrievedChunk,
  RootCauseReport,
  SimulateIncidentResponse,
  SSEEventPayload,
  TraceEvent,
} from "@/types/sentinelops";

const API_BASE_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(
  /\/+$/,
  "",
);

interface FaultScenarioCard {
  faultType: FaultType;
  label: string;
  service: string;
  description: string;
  accent: string;
}

const FAULT_SCENARIOS: FaultScenarioCard[] = [
  {
    faultType: "db_conn_pool_exhaustion",
    label: "DB Pool Exhaustion",
    service: "inventory-db",
    description: "Saturate PgBouncer connections with POOL_TIMEOUT stalls.",
    accent: "from-amber-500/20 to-orange-500/10 border-amber-500/40 hover:border-amber-400",
  },
  {
    faultType: "memory_leak",
    label: "Memory Leak",
    service: "payment-worker",
    description: "Monotonic heap growth driving GC thrash & OOM risk.",
    accent: "from-fuchsia-500/20 to-purple-500/10 border-fuchsia-500/40 hover:border-fuchsia-400",
  },
  {
    faultType: "upstream_gateway_502_spike",
    label: "Gateway 502 Spike",
    service: "checkout-api",
    description: "HTTP 502 surge from payment-gateway & retry storm.",
    accent: "from-rose-500/20 to-red-500/10 border-rose-500/40 hover:border-rose-400",
  },
  {
    faultType: "cache_stampede",
    label: "Cache Stampede",
    service: "checkout-api",
    description: "Hot catalog TTL expiration hammering CPU & Postgres.",
    accent: "from-cyan-500/20 to-blue-500/10 border-cyan-500/40 hover:border-cyan-400",
  },
];

interface PipelineStage {
  nodeName: string;
  label: string;
}

const PIPELINE_STAGES: PipelineStage[] = [
  { nodeName: "triage_node", label: "Triage" },
  { nodeName: "investigate_node", label: "Investigator" },
  { nodeName: "runbook_rag_node", label: "Runbook RAG" },
  { nodeName: "rca_and_plan_node", label: "RCA & Plan" },
  { nodeName: "human_approval_gate", label: "Approval Gate" },
  { nodeName: "execute_remediation_node", label: "Remediation" },
];

function statusBadgeClass(status: IncidentStatus | null): string {
  switch (status) {
    case "REMEDIATED":
      return "bg-emerald-500/15 text-emerald-300 border-emerald-500/40";
    case "AWAITING_APPROVAL":
      return "bg-amber-500/15 text-amber-300 border-amber-500/40";
    case "ESCALATED_TO_HUMAN":
      return "bg-sky-500/15 text-sky-300 border-sky-500/40";
    case "FAILED":
    case "BUDGET_EXHAUSTED":
      return "bg-rose-500/15 text-rose-300 border-rose-500/40";
    case "INVESTIGATING":
      return "bg-indigo-500/15 text-indigo-300 border-indigo-500/40";
    default:
      return "bg-slate-800/70 text-slate-300 border-slate-700";
  }
}

function riskBadgeClass(level: string): string {
  switch (level) {
    case "critical":
      return "bg-rose-500/20 text-rose-300 border-rose-500/40";
    case "high":
      return "bg-orange-500/20 text-orange-300 border-orange-500/40";
    case "medium":
      return "bg-amber-500/20 text-amber-300 border-amber-500/40";
    default:
      return "bg-emerald-500/20 text-emerald-300 border-emerald-500/40";
  }
}

export function MissionControl() {
  const [overview, setOverview] = useState<MetricsOverviewResponse | null>(null);
  const [activeIncident, setActiveIncident] = useState<SimulateIncidentResponse | null>(null);
  const [status, setStatus] = useState<IncidentStatus | null>(null);
  const [traceEvents, setTraceEvents] = useState<TraceEvent[]>([]);
  const [citations, setCitations] = useState<RetrievedChunk[]>([]);
  const [expandedCitationId, setExpandedCitationId] = useState<string | null>(null);
  const [report, setReport] = useState<RootCauseReport | null>(null);
  const [plan, setPlan] = useState<RemediationPlan | null>(null);
  const [showModal, setShowModal] = useState(false);
  const [comment, setComment] = useState("");
  const [isSimulating, setIsSimulating] = useState(false);
  const [isSubmittingDecision, setIsSubmittingDecision] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [liveTokens, setLiveTokens] = useState(0);
  const [liveLatencyMs, setLiveLatencyMs] = useState(0);
  const [liveCostUsd, setLiveCostUsd] = useState(0);
  const [finalMessage, setFinalMessage] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  const loadOverview = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE_URL}/api/metrics/overview`);
      if (!res.ok) return;
      const data = (await res.json()) as MetricsOverviewResponse;
      setOverview(data);
    } catch {
      // Backend may be offline during initial render.
    }
  }, []);

  useEffect(() => {
    void loadOverview();
    return () => {
      eventSourceRef.current?.close();
    };
  }, [loadOverview]);

  const attachEventStream = useCallback(
    (streamUrl: string) => {
      eventSourceRef.current?.close();
      const source = new EventSource(`${API_BASE_URL}${streamUrl}`);
      eventSourceRef.current = source;

      const handlePayload = (event: MessageEvent<string>) => {
        const payload = JSON.parse(event.data) as SSEEventPayload;
        setStatus(payload.status);
        setLiveTokens(payload.tokens_used);
        setLiveLatencyMs(payload.total_latency_ms);
        setLiveCostUsd(payload.estimated_cost_usd);

        if (payload.trace_event) {
          const incoming = payload.trace_event;
          setTraceEvents((prev) => [...prev, incoming]);
        }
        if (payload.citations.length > 0) {
          setCitations(payload.citations);
        }
        if (payload.root_cause_report) {
          setReport(payload.root_cause_report);
        }
        if (payload.remediation_plan) {
          setPlan(payload.remediation_plan);
        }
        if (payload.event_type === "hitl_pause") {
          setShowModal(true);
          void loadOverview();
        }
        if (payload.event_type === "completed") {
          setFinalMessage(payload.message);
          setShowModal(false);
          source.close();
          void loadOverview();
        }
        if (payload.event_type === "error") {
          setErrorBanner(payload.message || "Incident orchestration failed.");
          source.close();
          void loadOverview();
        }
      };

      for (const type of ["started", "trace", "citations", "hitl_pause", "completed", "error"]) {
        source.addEventListener(type, handlePayload as EventListener);
      }
      source.onerror = () => {
        source.close();
      };
    },
    [loadOverview],
  );

  const handleSimulate = async (faultType: FaultType) => {
    setErrorBanner(null);
    setFinalMessage(null);
    setTraceEvents([]);
    setCitations([]);
    setExpandedCitationId(null);
    setReport(null);
    setPlan(null);
    setShowModal(false);
    setComment("");
    setLiveTokens(0);
    setLiveLatencyMs(0);
    setLiveCostUsd(0);
    setIsSimulating(true);

    try {
      const res = await fetch(`${API_BASE_URL}/api/incidents/simulate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ fault_type: faultType }),
      });
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(`Simulation failed (${res.status}): ${detail}`);
      }
      const data = (await res.json()) as SimulateIncidentResponse;
      setActiveIncident(data);
      setStatus(data.status);
      attachEventStream(data.stream_url);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to trigger simulation.");
    } finally {
      setIsSimulating(false);
    }
  };

  const handleDecision = async (decision: "approve" | "reject") => {
    if (!activeIncident) return;
    setIsSubmittingDecision(true);
    setErrorBanner(null);
    try {
      const res = await fetch(
        `${API_BASE_URL}/api/incidents/${activeIncident.thread_id}/decision`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            decision,
            comment: comment.trim() || null,
            operator_id: "mission-control-ui",
          }),
        },
      );
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(`Decision submission failed (${res.status}): ${detail}`);
      }
      const result = (await res.json()) as DecisionResponse;
      setStatus(result.status);
      setFinalMessage(result.remediation_summary || `Incident ended with status ${result.status}.`);
      setTraceEvents(result.trace_events);
      setShowModal(false);
      void loadOverview();
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to submit decision.");
    } finally {
      setIsSubmittingDecision(false);
    }
  };

  const completedNodes = new Set(traceEvents.map((ev) => ev.node_name));

  return (
    <div className="min-h-screen pb-20">
      {/* Top Command Bar */}
      <header className="sticky top-0 z-20 border-b border-borderline bg-obsidian/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl items-center justify-between px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/40 bg-cyan-500/10 text-cyan-300 shadow-lg shadow-cyan-500/10">
              <ShieldAlert className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-white">
                SentinelOps <span className="text-cyan-400">Mission Control</span>
              </h1>
              <p className="text-xs text-slate-400">
                Autonomous Multi-Agent Incident Intelligence &amp; Self-Healing Platform
              </p>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {overview?.model_f1 !== null && overview?.model_f1 !== undefined && (
              <div className="hidden rounded-lg border border-borderline bg-panel px-3 py-1.5 text-xs md:flex md:items-center md:gap-2">
                <Activity className="h-3.5 w-3.5 text-emerald-400" />
                <span className="text-slate-400">ML F1</span>
                <span className="font-mono font-semibold text-emerald-300">
                  {overview.model_f1.toFixed(3)}
                </span>
              </div>
            )}
            <span
              className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium ${statusBadgeClass(status)}`}
            >
              {status === "INVESTIGATING" && <Loader2 className="h-3 w-3 animate-spin" />}
              {status || "STANDBY"}
            </span>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-6 py-6">
        {errorBanner && (
          <div className="flex items-center gap-3 rounded-xl border border-rose-500/40 bg-rose-500/10 px-4 py-3 text-sm text-rose-200">
            <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
            <span>{errorBanner}</span>
          </div>
        )}

        {finalMessage && (
          <div className="flex items-center gap-3 rounded-xl border border-emerald-500/40 bg-emerald-500/10 px-4 py-3 text-sm text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>{finalMessage}</span>
          </div>
        )}

        {/* Live Fault Injector Panel */}
        <section className="rounded-2xl border border-borderline bg-panel/90 p-5 shadow-xl">
          <div className="mb-4 flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Flame className="h-4 w-4 text-amber-400" />
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Live Fault Injector Panel
              </h2>
            </div>
            {activeIncident && (
              <span className="font-mono text-xs text-slate-400">
                Thread: <span className="text-cyan-300">{activeIncident.thread_id}</span>
              </span>
            )}
          </div>

          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {FAULT_SCENARIOS.map((scenario) => (
              <button
                key={scenario.faultType}
                type="button"
                disabled={isSimulating}
                onClick={() => void handleSimulate(scenario.faultType)}
                className={`group rounded-xl border bg-gradient-to-br p-4 text-left transition-all duration-150 disabled:opacity-50 ${scenario.accent}`}
              >
                <div className="mb-2 flex items-center justify-between">
                  <span className="text-sm font-semibold text-white">{scenario.label}</span>
                  <Zap className="h-4 w-4 text-slate-300 transition-transform group-hover:scale-110" />
                </div>
                <p className="mb-3 text-xs leading-relaxed text-slate-300">
                  {scenario.description}
                </p>
                <span className="inline-flex rounded-md border border-white/10 bg-obsidian/60 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                  {scenario.service}
                </span>
              </button>
            ))}
          </div>
        </section>

        {/* Execution Timeline + Cited Root Cause Report */}
        <div className="grid gap-6 lg:grid-cols-12">
          {/* Real-Time Agent Execution Timeline */}
          <section className="rounded-2xl border border-borderline bg-panel/90 p-5 shadow-xl lg:col-span-6">
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Terminal className="h-4 w-4 text-cyan-400" />
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                  Real-Time Agent Execution Timeline
                </h2>
              </div>
              {status === "AWAITING_APPROVAL" && plan && (
                <button
                  type="button"
                  onClick={() => setShowModal(true)}
                  className="rounded-lg border border-amber-500/50 bg-amber-500/20 px-3 py-1 text-xs font-semibold text-amber-200 hover:bg-amber-500/30"
                >
                  Review Approval
                </button>
              )}
            </div>

            {/* Stage Progress Pills */}
            <div className="mb-5 grid grid-cols-3 gap-2 sm:grid-cols-6">
              {PIPELINE_STAGES.map((stage) => {
                const done = completedNodes.has(stage.nodeName);
                const paused =
                  stage.nodeName === "human_approval_gate" && status === "AWAITING_APPROVAL";
                return (
                  <div
                    key={stage.nodeName}
                    className={`rounded-lg border px-2 py-2 text-center text-[11px] font-medium transition-colors ${
                      done
                        ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-200"
                        : paused
                          ? "animate-pulse border-amber-500/50 bg-amber-500/15 text-amber-200"
                          : "border-borderline bg-obsidian/50 text-slate-500"
                    }`}
                  >
                    {stage.label}
                  </div>
                );
              })}
            </div>

            {traceEvents.length === 0 ? (
              <div className="rounded-xl border border-dashed border-borderline bg-obsidian/40 px-4 py-10 text-center text-sm text-slate-500">
                Select a fault scenario above to trigger Stage 1 ML detection and stream live
                LangGraph execution events.
              </div>
            ) : (
              <ol className="space-y-3">
                {traceEvents.map((ev, idx) => (
                  <li
                    key={`${ev.node_name}-${ev.step_number}-${idx}`}
                    className="rounded-xl border border-borderline bg-panel-elevated/70 p-3.5"
                  >
                    <div className="mb-1 flex items-center justify-between gap-2">
                      <span className="font-mono text-xs font-semibold text-cyan-300">
                        {ev.node_name}
                      </span>
                      <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400">
                        <span>{ev.latency_ms.toFixed(1)} ms</span>
                        {ev.tokens_used > 0 && <span>{ev.tokens_used} tok</span>}
                      </div>
                    </div>
                    <p className="text-xs text-slate-300">{ev.summary}</p>
                    {ev.tool_called && (
                      <div className="mt-2 flex flex-wrap gap-1.5">
                        {ev.tool_called.split(",").map((tool) => (
                          <span
                            key={tool}
                            className="inline-flex items-center gap-1 rounded border border-indigo-500/30 bg-indigo-500/10 px-2 py-0.5 font-mono text-[10px] text-indigo-300"
                          >
                            <Wrench className="h-2.5 w-2.5" />
                            {tool.trim()}
                          </span>
                        ))}
                      </div>
                    )}
                  </li>
                ))}
              </ol>
            )}
          </section>

          {/* Cited Root Cause Report Card */}
          <section className="rounded-2xl border border-borderline bg-panel/90 p-5 shadow-xl lg:col-span-6">
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <BookOpen className="h-4 w-4 text-emerald-400" />
                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                  Cited Root Cause Report
                </h2>
              </div>
              {report && (
                <span className="rounded-full border border-emerald-500/40 bg-emerald-500/15 px-3 py-0.5 font-mono text-xs font-semibold text-emerald-300">
                  {(report.confidence_score * 100).toFixed(0)}% confidence
                </span>
              )}
            </div>

            {!report ? (
              <div className="rounded-xl border border-dashed border-borderline bg-obsidian/40 px-4 py-10 text-center text-sm text-slate-500">
                Root cause synthesis and clickable runbook citations will appear once the
                investigation reaches `rca_and_plan_node`.
              </div>
            ) : (
              <div className="space-y-4">
                <div className="rounded-xl border border-borderline bg-panel-elevated/80 p-4">
                  <p className="text-sm leading-relaxed text-white">{report.root_cause}</p>
                  <p className="mt-2 text-xs text-slate-400">
                    <span className="font-semibold text-slate-300">Blast radius:</span>{" "}
                    {report.blast_radius}
                  </p>
                </div>

                {/* Expandable Runbook Citations */}
                <div className="space-y-2">
                  <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                    Runbook Citations ({citations.length})
                  </h3>
                  {citations.map((chunk) => {
                    const isOpen = expandedCitationId === chunk.chunk_id;
                    return (
                      <div
                        key={chunk.chunk_id}
                        className="overflow-hidden rounded-xl border border-borderline bg-obsidian/60"
                      >
                        <button
                          type="button"
                          onClick={() => setExpandedCitationId(isOpen ? null : chunk.chunk_id)}
                          className="flex w-full items-center justify-between px-3.5 py-2.5 text-left hover:bg-panel-elevated/50"
                        >
                          <div className="min-w-0">
                            <span className="block truncate font-mono text-xs text-cyan-300">
                              {chunk.citation}
                            </span>
                            <span className="font-mono text-[10px] text-slate-500">
                              RRF {chunk.rrf_score.toFixed(4)} | Rerank{" "}
                              {chunk.rerank_score.toFixed(2)}
                            </span>
                          </div>
                          {isOpen ? (
                            <ChevronUp className="h-4 w-4 shrink-0 text-slate-400" />
                          ) : (
                            <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
                          )}
                        </button>
                        {isOpen && (
                          <pre className="whitespace-pre-wrap border-t border-borderline bg-obsidian p-3 font-mono text-[11px] leading-relaxed text-slate-300">
                            {chunk.content}
                          </pre>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
          </section>
        </div>

        {/* Recent Audit Log Strip */}
        <section className="rounded-2xl border border-borderline bg-panel/90 p-5 shadow-xl">
          <div className="mb-3 flex items-center gap-2">
            <Database className="h-4 w-4 text-sky-400" />
            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
              Recent Remediation Audit Log
            </h2>
          </div>
          {!overview || overview.recent_audit_logs.length === 0 ? (
            <p className="text-xs text-slate-500">
              No remediation audit records recorded yet. Approve or reject an incident plan to
              populate the immutable audit trail.
            </p>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="border-b border-borderline text-[11px] uppercase text-slate-400">
                  <tr>
                    <th className="py-2 pr-4">Action</th>
                    <th className="py-2 pr-4">Service</th>
                    <th className="py-2 pr-4">Status</th>
                    <th className="py-2 pr-4">Summary</th>
                    <th className="py-2">Timestamp</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-borderline/60 font-mono">
                  {overview.recent_audit_logs.slice(0, 6).map((row) => (
                    <tr key={row.audit_id} className="text-slate-300">
                      <td className="py-2 pr-4 text-cyan-300">{row.action_type}</td>
                      <td className="py-2 pr-4">{row.target_service}</td>
                      <td className="py-2 pr-4">
                        <span
                          className={`rounded border px-1.5 py-0.5 text-[10px] uppercase ${
                            row.status === "executed"
                              ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-300"
                              : "border-rose-500/40 bg-rose-500/15 text-rose-300"
                          }`}
                        >
                          {row.status}
                        </span>
                      </td>
                      <td className="py-2 pr-4 font-sans text-slate-300">{row.message}</td>
                      <td className="py-2 text-slate-500">
                        {new Date(row.timestamp).toLocaleTimeString()}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      </main>

      {/* Human-in-the-Loop Action Modal */}
      {showModal && plan && (
        <div className="fixed inset-0 z-40 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl border border-amber-500/40 bg-panel p-6 shadow-2xl">
            <div className="mb-4 flex items-start justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <ShieldCheck className="h-5 w-5 text-amber-400" />
                <div>
                  <h2 className="text-base font-semibold text-white">
                    Human-in-the-Loop Approval Required
                  </h2>
                  <p className="text-xs text-slate-400">
                    Graph paused via SQLite checkpoint before executing mutating MCP tool.
                  </p>
                </div>
              </div>
              <span
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-semibold uppercase ${riskBadgeClass(plan.risk_level)}`}
              >
                {plan.risk_level} risk
              </span>
            </div>

            <div className="space-y-3 rounded-xl border border-borderline bg-obsidian/70 p-4 text-xs">
              <div className="flex justify-between">
                <span className="text-slate-400">Proposed Action</span>
                <span className="font-mono font-semibold text-cyan-300">{plan.action_type}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Target Service</span>
                <span className="font-mono text-white">{plan.target_service}</span>
              </div>
              <div>
                <span className="mb-1 block text-slate-400">Parameters</span>
                <pre className="rounded-lg border border-borderline bg-panel p-2 font-mono text-[11px] text-slate-200">
                  {JSON.stringify(plan.parameters, null, 2)}
                </pre>
              </div>
              <div>
                <span className="mb-1 block text-slate-400">Rollback Plan</span>
                <p className="text-slate-200">{plan.rollback_plan}</p>
              </div>
            </div>

            <label className="mt-4 block">
              <span className="mb-1 block text-xs font-medium text-slate-300">
                Operator Comment (optional)
              </span>
              <textarea
                rows={2}
                value={comment}
                onChange={(e) => setComment(e.target.value)}
                placeholder="e.g., Confirmed pool exhaustion via pg_stat_activity."
                className="w-full rounded-xl border border-borderline bg-obsidian px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />
            </label>

            <div className="mt-5 flex items-center justify-end gap-3">
              <button
                type="button"
                disabled={isSubmittingDecision}
                onClick={() => void handleDecision("reject")}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-semibold text-rose-200 hover:bg-rose-500/25 disabled:opacity-50"
              >
                <XCircle className="h-4 w-4" />
                Reject &amp; Escalate
              </button>
              <button
                type="button"
                disabled={isSubmittingDecision}
                onClick={() => void handleDecision("approve")}
                className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/50 bg-emerald-500/20 px-4 py-2 text-xs font-semibold text-emerald-100 hover:bg-emerald-500/30 disabled:opacity-50"
              >
                {isSubmittingDecision ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : (
                  <CheckCircle2 className="h-4 w-4" />
                )}
                Approve &amp; Execute
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Observability Footer Strip */}
      <footer className="fixed bottom-0 left-0 right-0 z-20 border-t border-borderline bg-obsidian/95 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-6 py-2.5 font-mono text-xs text-slate-300">
          <div className="flex items-center gap-5">
            <span className="inline-flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5 text-cyan-400" />
              <span className="text-slate-500">Tokens:</span>{" "}
              <strong className="text-white">{liveTokens.toLocaleString()}</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <Clock className="h-3.5 w-3.5 text-amber-400" />
              <span className="text-slate-500">Latency:</span>{" "}
              <strong className="text-white">{liveLatencyMs.toFixed(1)} ms</strong>
            </span>
            <span className="inline-flex items-center gap-1.5">
              <DollarSign className="h-3.5 w-3.5 text-emerald-400" />
              <span className="text-slate-500">Est. Cost:</span>{" "}
              <strong className="text-emerald-300">${liveCostUsd.toFixed(5)}</strong>
            </span>
          </div>
          <div className="flex items-center gap-5 text-[11px] text-slate-400">
            <span>
              Traced: <strong className="text-slate-200">{overview?.total_incidents_traced ?? 0}</strong>
            </span>
            <span>
              Anomalies:{" "}
              <strong className="text-slate-200">{overview?.telemetry_anomaly_rows ?? 0}</strong>
            </span>
            <span>
              Cost / 1k:{" "}
              <strong className="text-emerald-300">
                ${(overview?.cost_per_1000_incidents_usd ?? 0).toFixed(2)}
              </strong>
            </span>
          </div>
        </div>
      </footer>
    </div>
  );
}
