/**
 * API client — all backend calls go through here.
 * Uses fetch (native) with consistent error handling.
 */

const BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const url = `${BASE_URL}${path}`;
  const response = await fetch(url, {
    headers: {
      "Content-Type": "application/json",
      // Dev mode: no real auth required
      Authorization: "Bearer dev-token",
      ...options.headers,
    },
    ...options,
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({ message: response.statusText }));
    throw new Error(error.message || `Request failed: ${response.status}`);
  }

  return response.json();
}

// ── Health ────────────────────────────────────────────────────────────────
export const healthApi = {
  get: () => request<{ status: string; data: Record<string, string> }>("/api/health"),
  providers: () => request<{ status: string; data: ProviderHealth[] }>("/api/health/providers"),
};

// ── Inference ─────────────────────────────────────────────────────────────
export const inferenceApi = {
  create: (body: InferenceRequestBody) =>
    request<InferenceResponse>("/api/inference", {
      method: "POST",
      body: JSON.stringify(body),
    }),
  history: (page = 1, pageSize = 20) =>
    request<InferenceHistoryItem[]>(`/api/inference/history?page=${page}&page_size=${pageSize}`),
  get: (id: string) => request<InferenceResponse>(`/api/inference/${id}`),
  trace: (id: string) =>
    request<{ status: string; data: ExecutionTraceNode[] }>(`/api/inference/${id}/trace`),
  estimateRouting: (body: { input_text: string; max_cost?: number }) =>
    request<{ status: string; data: RoutingEstimate }>("/api/inference/routing/estimate", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

// ── Documents ─────────────────────────────────────────────────────────────
export const documentsApi = {
  list: () => request<DocumentItem[]>("/api/documents"),
  get: (id: string) => request<DocumentItem>(`/api/documents/${id}`),
  delete: (id: string) =>
    request<{ status: string }>(`/api/documents/${id}`, { method: "DELETE" }),
  upload: async (file: File): Promise<DocumentItem> => {
    const formData = new FormData();
    formData.append("file", file);
    const url = `${BASE_URL}/api/documents/upload`;
    const response = await fetch(url, {
      method: "POST",
      headers: { Authorization: "Bearer dev-token" },
      body: formData,
    });
    if (!response.ok) {
      const error = await response.json().catch(() => ({ message: response.statusText }));
      throw new Error(error.message || `Upload failed: ${response.status}`);
    }
    return response.json();
  },
  search: (body: { query: string; document_ids?: string[]; top_k?: number }) =>
    request<DocumentSearchResponse>("/api/documents/search", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

// ── Analytics ─────────────────────────────────────────────────────────────
export const analyticsApi = {
  overview: () => request<{ status: string; data: OverviewMetrics }>("/api/analytics/overview"),
  timeseries: (metric: string, days = 7) =>
    request<{ status: string; data: TimeSeriesPoint[] }>(
      `/api/analytics/timeseries?metric=${metric}&days=${days}`
    ),
  benchmarks: () => request<{ status: string; data: BenchmarkRun[] }>("/api/analytics/benchmarks"),
  benchmarksCompare: () =>
    request<{ status: string; data: BenchmarkComparison }>("/api/analytics/benchmarks/compare"),
  runBenchmark: (body: BenchmarkRunRequest) =>
    request<{ status: string; data: BenchmarkRun }>("/api/analytics/benchmarks/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),
};

// ── Models ─────────────────────────────────────────────────────────────────
export const modelsApi = {
  list: () => request<ModelProvider[]>("/api/models"),
  health: () => request<ProviderHealth[]>("/api/models/health"),
  update: (id: string, body: Partial<ModelProvider>) =>
    request<ModelProvider>(`/api/models/${id}`, {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
};

// ── Settings ──────────────────────────────────────────────────────────────
export const settingsApi = {
  get: () => request<SystemSettings>("/api/settings"),
  update: (body: Partial<SystemSettings>) =>
    request<SystemSettings>("/api/settings", {
      method: "PATCH",
      body: JSON.stringify(body),
    }),
};

// ── Types ─────────────────────────────────────────────────────────────────
export interface InferenceRequestBody {
  input_text: string;
  conversation_id?: string;
  document_ids?: string[];
  max_cost?: number;
  max_tokens?: number;
  force_strategy?: string;
}

export interface ExecutionTraceNode {
  node_name: string;
  node_status: string;
  duration_ms: number | null;
  input_metadata?: Record<string, unknown>;
  output_metadata?: Record<string, unknown>;
  error_message?: string | null;
  sequence_number: number;
}

export interface InferenceResponse {
  request_id: string;
  status: string;
  final_response: string | null;
  complexity: string | null;
  selected_strategy: string | null;
  selected_model: string | null;
  confidence_score: number | null;
  requires_retrieval: boolean;
  requires_tools: boolean;
  escalation_count: number;
  total_tokens: number | null;
  estimated_cost: number | null;
  actual_cost: number | null;
  total_latency_ms: number | null;
  execution_trace: ExecutionTraceNode[];
  created_at: string;
  error_message: string | null;
}

export interface InferenceHistoryItem {
  id: string;
  input_text: string;
  complexity: string | null;
  selected_strategy: string | null;
  selected_model: string | null;
  status: string;
  confidence_score: number | null;
  total_latency_ms: number | null;
  estimated_cost: number | null;
  created_at: string;
}

export interface RoutingEstimate {
  complexity: string;
  probabilities: Record<string, number>;
  estimated_tokens: number;
  requires_retrieval: boolean;
  requires_tools: boolean;
  requires_verification: boolean;
  reasoning: string[];
  strategy: string;
  primary_provider: string;
  routing_rationale: string[];
}

export interface ProviderHealth {
  provider_name: string;
  model_name: string;
  status: string;
  latency_ms: number | null;
  error: string | null;
  checked_at: string;
}

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  processing_status: string;
  chunk_count: number;
  file_size_bytes: number | null;
  created_at: string;
}

export interface DocumentChunk {
  document_id: string;
  filename: string;
  chunk_text: string;
  relevance_score: number;
  chunk_index: number;
}

export interface DocumentSearchResponse {
  query: string;
  chunks: DocumentChunk[];
  total_found: number;
}

export interface OverviewMetrics {
  total_requests: number;
  successful_requests: number;
  average_latency_ms: number | null;
  average_cost: number | null;
  average_confidence: number | null;
  escalation_rate: number | null;
  complexity_distribution: Record<string, number>;
  strategy_distribution: Record<string, number>;
  provider_distribution: Record<string, number>;
}

export interface TimeSeriesPoint {
  timestamp: string;
  value: number;
}

export interface BenchmarkRun {
  id: string;
  benchmark_name: string;
  execution_mode: string;
  dataset_name: string;
  total_requests: number;
  successful_requests: number;
  average_latency_ms: number | null;
  p95_latency_ms: number | null;
  average_cost: number | null;
  total_tokens: number | null;
  average_confidence: number | null;
  quality_score: number | null;
  escalation_rate: number | null;
  failure_rate: number | null;
  status: string;
  created_at: string;
}

export interface BenchmarkComparison {
  fixed: BenchmarkRun | null;
  adaptive: BenchmarkRun | null;
  cost_savings_pct: number | null;
  latency_diff_pct: number | null;
}

export interface BenchmarkRunRequest {
  dataset_name?: string;
  execution_mode: string;
  fixed_model?: string;
  max_requests?: number;
}

export interface ModelProvider {
  id: string;
  provider_name: string;
  model_name: string;
  model_type: string;
  capabilities: Record<string, boolean> | null;
  enabled: boolean;
  avg_latency_ms: number | null;
  total_requests: number;
  total_tokens: number;
  total_cost: number;
  status?: string;
  created_at: string;
}

export interface SystemSettings {
  confidence_threshold: number;
  max_token_budget: number;
  max_cost_per_request: number;
  max_execution_time_seconds: number;
  max_escalation_attempts: number;
  default_model: string | null;
  embedding_model: string;
  rag_enabled: boolean;
  rag_top_k: number;
}
