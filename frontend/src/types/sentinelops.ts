export type FaultType =
  | "db_conn_pool_exhaustion"
  | "memory_leak"
  | "upstream_gateway_502_spike"
  | "cache_stampede";

export type ServiceName = "checkout-api" | "payment-worker" | "inventory-db";

export type Severity = "low" | "medium" | "high" | "critical";

export type IncidentStatus =
  | "INVESTIGATING"
  | "AWAITING_APPROVAL"
  | "REMEDIATED"
  | "ESCALATED_TO_HUMAN"
  | "BUDGET_EXHAUSTED"
  | "FAILED";

export interface FeatureContribution {
  feature_name: string;
  value: number;
  baseline_mean: number;
  z_score: number;
  abs_z_score: number;
}

export interface IncidentAlert {
  timestamp: string;
  affected_service: ServiceName;
  severity: Severity;
  anomaly_score: number;
  threshold: number;
  is_anomaly: boolean;
  top_contributing_features: FeatureContribution[];
}

export interface SimulateIncidentResponse {
  thread_id: string;
  status: IncidentStatus;
  fault_type: FaultType;
  alert: IncidentAlert;
  stream_url: string;
}

export interface TraceEvent {
  incident_id: string;
  node_name: string;
  latency_ms: number;
  tool_called: string | null;
  tokens_used: number;
  step_number: number;
  status: "completed" | "interrupted" | "skipped" | "error";
  summary: string;
  timestamp: string;
}

export interface RetrievedChunk {
  chunk_id: string;
  source_file: string;
  section_title: string;
  service_tags: string[];
  content: string;
  citation: string;
  rrf_score: number;
  rerank_score: number;
  dense_rank: number | null;
  bm25_rank: number | null;
}

export interface EvidenceItem {
  source_tool: string;
  summary: string;
  raw_snippet: string;
}

export interface RootCauseReport {
  root_cause: string;
  confidence_score: number;
  supporting_evidence: EvidenceItem[];
  runbook_citations: string[];
  blast_radius: string;
}

export interface RemediationPlan {
  action_type: "restart_pool" | "scale_replicas" | "flush_cache" | "rollback_deploy";
  target_service: ServiceName;
  parameters: Record<string, string | number | boolean>;
  risk_level: Severity;
  rollback_plan: string;
}

export interface SSEEventPayload {
  event_type: "started" | "trace" | "citations" | "hitl_pause" | "completed" | "error";
  thread_id: string;
  status: IncidentStatus;
  timestamp: string;
  trace_event: TraceEvent | null;
  citations: RetrievedChunk[];
  root_cause_report: RootCauseReport | null;
  remediation_plan: RemediationPlan | null;
  message: string | null;
  tokens_used: number;
  total_latency_ms: number;
  estimated_cost_usd: number;
}

export interface RemediationAuditRecord {
  audit_id: string;
  timestamp: string;
  action_type: string;
  target_service: string;
  parameters: Record<string, string | number | boolean>;
  status: "executed" | "rejected";
  token_provided: boolean;
  reason: string;
  message: string;
}

export interface MetricsOverviewResponse {
  total_incidents_traced: number;
  mean_latency_ms: number;
  p95_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  cost_per_1000_incidents_usd: number;
  telemetry_total_rows: number;
  telemetry_anomaly_rows: number;
  model_precision: number | null;
  model_recall: number | null;
  model_f1: number | null;
  recent_audit_logs: RemediationAuditRecord[];
}

export interface DecisionResponse {
  thread_id: string;
  status: IncidentStatus;
  remediation_summary: string | null;
  error_message: string | null;
  trace_events: TraceEvent[];
}
