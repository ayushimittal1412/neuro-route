"use client";

import { useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { analyticsApi, type BenchmarkRun } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatLatency, formatCost, formatConfidence } from "@/lib/utils";
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, Cell,
} from "recharts";
import { Play, BarChart3, Loader2 } from "lucide-react";

const CHART_STYLE = {
  contentStyle: { background: "hsl(222,47%,10%)", border: "1px solid hsl(217,32%,20%)", borderRadius: 6 },
  labelStyle: { color: "hsl(210,40%,95%)", fontSize: 11 },
  itemStyle: { fontSize: 11 },
};

function BenchmarkCard({ run }: { run: BenchmarkRun }) {
  return (
    <Card>
      <CardHeader className="pb-3">
        <div className="flex items-center justify-between">
          <div>
            <CardTitle className="text-sm">{run.benchmark_name}</CardTitle>
            <p className="text-xs text-muted-foreground mt-0.5">{run.dataset_name}</p>
          </div>
          <Badge variant={run.execution_mode === "adaptive" ? "info" : "purple"}>
            {run.execution_mode}
          </Badge>
        </div>
      </CardHeader>
      <CardContent>
        <div className="grid grid-cols-3 gap-3 text-xs">
          <div>
            <p className="text-muted-foreground">Requests</p>
            <p className="font-medium">{run.successful_requests}/{run.total_requests}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Avg Latency</p>
            <p className="font-medium">{formatLatency(run.average_latency_ms)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">P95 Latency</p>
            <p className="font-medium">{formatLatency(run.p95_latency_ms)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Avg Cost</p>
            <p className="font-medium">{formatCost(run.average_cost)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Confidence</p>
            <p className="font-medium">{formatConfidence(run.average_confidence)}</p>
          </div>
          <div>
            <p className="text-muted-foreground">Quality</p>
            <p className="font-medium">{run.quality_score != null ? `${(run.quality_score * 100).toFixed(0)}%` : "—"}</p>
          </div>
        </div>
        {run.failure_rate != null && run.failure_rate > 0 && (
          <p className="text-xs text-red-400 mt-2">
            Failure rate: {(run.failure_rate * 100).toFixed(1)}%
          </p>
        )}
      </CardContent>
    </Card>
  );
}

export default function AnalyticsPage() {
  const qc = useQueryClient();
  const [runMode, setRunMode] = useState<"fixed" | "adaptive">("adaptive");
  const [maxRequests, setMaxRequests] = useState(10);

  const { data: benchmarks, isLoading } = useQuery({
    queryKey: ["benchmarks"],
    queryFn: () => analyticsApi.benchmarks(),
  });

  const { data: comparison } = useQuery({
    queryKey: ["benchmarks-compare"],
    queryFn: () => analyticsApi.benchmarksCompare(),
  });

  const runMutation = useMutation({
    mutationFn: () =>
      analyticsApi.runBenchmark({
        execution_mode: runMode,
        max_requests: maxRequests,
        dataset_name: "default",
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["benchmarks"] });
      qc.invalidateQueries({ queryKey: ["benchmarks-compare"] });
    },
  });

  const compData = comparison?.data;
  const hasComparison = compData?.fixed && compData?.adaptive;

  const comparisonChartData = hasComparison
    ? [
        {
          metric: "Avg Latency (ms)",
          Fixed: compData!.fixed!.average_latency_ms ?? 0,
          Adaptive: compData!.adaptive!.average_latency_ms ?? 0,
        },
        {
          metric: "Quality (%)",
          Fixed: (compData!.fixed!.quality_score ?? 0) * 100,
          Adaptive: (compData!.adaptive!.quality_score ?? 0) * 100,
        },
        {
          metric: "Confidence (%)",
          Fixed: (compData!.fixed!.average_confidence ?? 0) * 100,
          Adaptive: (compData!.adaptive!.average_confidence ?? 0) * 100,
        },
      ]
    : [];

  return (
    <div className="flex flex-col min-h-screen">
      <Topbar title="Analytics & Benchmarks" />
      <div className="flex-1 p-6 space-y-6">

        {/* Benchmark runner */}
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Play className="h-4 w-4" /> Run Benchmark
            </CardTitle>
          </CardHeader>
          <CardContent>
            <div className="flex items-end gap-4">
              <div>
                <p className="text-xs text-muted-foreground mb-1.5">Mode</p>
                <div className="flex gap-2">
                  {(["fixed", "adaptive"] as const).map((mode) => (
                    <button
                      key={mode}
                      onClick={() => setRunMode(mode)}
                      className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors ${
                        runMode === mode
                          ? "bg-primary text-primary-foreground"
                          : "bg-secondary text-muted-foreground hover:text-foreground"
                      }`}
                    >
                      {mode.charAt(0).toUpperCase() + mode.slice(1)}
                    </button>
                  ))}
                </div>
              </div>
              <div>
                <p className="text-xs text-muted-foreground mb-1.5">Max Requests</p>
                <select
                  value={maxRequests}
                  onChange={(e) => setMaxRequests(Number(e.target.value))}
                  className="bg-secondary border border-border rounded-md px-2 py-1.5 text-xs"
                >
                  {[5, 10, 15].map((n) => (
                    <option key={n} value={n}>{n}</option>
                  ))}
                </select>
              </div>
              <Button
                onClick={() => runMutation.mutate()}
                disabled={runMutation.isPending}
                size="sm"
              >
                {runMutation.isPending ? (
                  <><Loader2 className="h-3.5 w-3.5 mr-1.5 animate-spin" /> Running…</>
                ) : (
                  <><Play className="h-3.5 w-3.5 mr-1.5" /> Start Benchmark</>
                )}
              </Button>
            </div>
            {runMutation.isPending && (
              <p className="text-xs text-muted-foreground mt-2">
                Running {maxRequests} requests through {runMode} pipeline…
              </p>
            )}
            {runMutation.isSuccess && (
              <p className="text-xs text-emerald-400 mt-2">Benchmark complete.</p>
            )}
          </CardContent>
        </Card>

        {/* Comparison */}
        {hasComparison && (
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <BarChart3 className="h-4 w-4" /> Fixed vs Adaptive Comparison
              </CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="grid grid-cols-3 gap-4 text-xs">
                <div className="text-center p-3 rounded-lg bg-secondary/50">
                  <p className="text-muted-foreground mb-1">Cost Savings</p>
                  <p className={`text-lg font-bold ${(compData?.cost_savings_pct ?? 0) > 0 ? "text-emerald-400" : "text-red-400"}`}>
                    {compData?.cost_savings_pct != null ? `${compData.cost_savings_pct > 0 ? "+" : ""}${compData.cost_savings_pct.toFixed(1)}%` : "—"}
                  </p>
                  <p className="text-muted-foreground text-[10px]">adaptive vs fixed</p>
                </div>
                <div className="text-center p-3 rounded-lg bg-secondary/50">
                  <p className="text-muted-foreground mb-1">Latency Δ</p>
                  <p className="text-lg font-bold">
                    {compData?.latency_diff_pct != null ? `${compData.latency_diff_pct > 0 ? "+" : ""}${compData.latency_diff_pct.toFixed(1)}%` : "—"}
                  </p>
                  <p className="text-muted-foreground text-[10px]">adaptive vs fixed</p>
                </div>
                <div className="text-center p-3 rounded-lg bg-secondary/50">
                  <p className="text-muted-foreground mb-1">Fixed Tokens</p>
                  <p className="text-lg font-bold">{compData?.fixed?.total_tokens?.toLocaleString() ?? "—"}</p>
                  <p className="text-muted-foreground text-[10px]">vs {compData?.adaptive?.total_tokens?.toLocaleString() ?? "—"} adaptive</p>
                </div>
              </div>

              {comparisonChartData.length > 0 && (
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={comparisonChartData} barGap={4}>
                    <XAxis dataKey="metric" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip {...CHART_STYLE} />
                    <Legend iconSize={8} wrapperStyle={{ fontSize: 11 }} />
                    <Bar dataKey="Fixed" fill="hsl(265,83%,68%)" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Adaptive" fill="hsl(217,91%,60%)" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              )}
            </CardContent>
          </Card>
        )}

        {/* Benchmark history */}
        <div>
          <h3 className="text-sm font-medium mb-3">Benchmark History</h3>
          {isLoading ? (
            <p className="text-muted-foreground text-sm animate-pulse">Loading…</p>
          ) : !benchmarks?.data || benchmarks.data.length === 0 ? (
            <Card>
              <CardContent className="py-10 text-center text-muted-foreground">
                <BarChart3 className="h-8 w-8 mx-auto mb-2 opacity-30" />
                <p className="text-sm">No benchmarks run yet. Use the runner above to compare pipelines.</p>
              </CardContent>
            </Card>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
              {benchmarks.data.map((run) => <BenchmarkCard key={run.id} run={run} />)}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
