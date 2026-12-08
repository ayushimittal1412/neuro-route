"use client";

import { useQuery } from "@tanstack/react-query";
import { analyticsApi, healthApi, type OverviewMetrics } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { formatLatency, formatCost, formatConfidence } from "@/lib/utils";
import {
  BarChart, Bar, LineChart, Line, PieChart, Pie, Cell,
  XAxis, YAxis, Tooltip, ResponsiveContainer, Legend,
} from "recharts";
import { Activity, Zap, DollarSign, Shield, TrendingUp, AlertTriangle, Cpu, Circle } from "lucide-react";

const COLORS = ["hsl(217,91%,60%)", "hsl(265,83%,68%)", "hsl(160,60%,45%)", "hsl(43,96%,56%)"];

function MetricCard({
  title, value, subtitle, icon: Icon, color = "text-primary",
}: {
  title: string; value: string; subtitle?: string; icon: React.ElementType; color?: string;
}) {
  return (
    <Card>
      <CardContent className="p-5">
        <div className="flex items-start justify-between">
          <div>
            <p className="text-xs text-muted-foreground mb-1">{title}</p>
            <p className={`text-2xl font-bold ${color}`}>{value}</p>
            {subtitle && <p className="text-xs text-muted-foreground mt-1">{subtitle}</p>}
          </div>
          <div className="p-2 rounded-lg bg-primary/10">
            <Icon className="h-4 w-4 text-primary" />
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

export default function DashboardPage() {
  const { data: overview, isLoading } = useQuery({
    queryKey: ["analytics-overview"],
    queryFn: () => analyticsApi.overview(),
    refetchInterval: 15000,
  });

  const { data: timeseries } = useQuery({
    queryKey: ["timeseries-requests"],
    queryFn: () => analyticsApi.timeseries("requests", 7),
  });

  const { data: latencyTs } = useQuery({
    queryKey: ["timeseries-latency"],
    queryFn: () => analyticsApi.timeseries("latency", 7),
  });

  const { data: providers } = useQuery({
    queryKey: ["provider-health"],
    queryFn: healthApi.providers,
    refetchInterval: 30000,
  });

  const metrics = overview?.data;

  const complexityData = metrics
    ? Object.entries(metrics.complexity_distribution).map(([name, value]) => ({ name, value }))
    : [];

  const strategyData = metrics
    ? Object.entries(metrics.strategy_distribution).map(([name, value]) => ({ name: name.replace("_", " "), value }))
    : [];

  if (isLoading) {
    return (
      <div className="flex flex-col h-screen">
        <Topbar title="Overview Dashboard" />
        <div className="flex-1 flex items-center justify-center">
          <div className="text-muted-foreground text-sm animate-pulse">Loading metrics…</div>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col min-h-screen">
      <Topbar title="Overview Dashboard" />
      <div className="flex-1 p-6 space-y-6">

        {/* KPI Row */}
        <div className="grid grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
          <MetricCard
            title="Total Requests"
            value={String(metrics?.total_requests ?? 0)}
            icon={Activity}
          />
          <MetricCard
            title="Successful"
            value={String(metrics?.successful_requests ?? 0)}
            subtitle={metrics?.total_requests ? `${((metrics.successful_requests / metrics.total_requests) * 100).toFixed(0)}% success` : undefined}
            icon={TrendingUp}
            color="text-emerald-400"
          />
          <MetricCard
            title="Avg Latency"
            value={formatLatency(metrics?.average_latency_ms)}
            icon={Zap}
            color="text-blue-400"
          />
          <MetricCard
            title="Avg Cost"
            value={formatCost(metrics?.average_cost)}
            subtitle="est. per request"
            icon={DollarSign}
            color="text-amber-400"
          />
          <MetricCard
            title="Avg Confidence"
            value={formatConfidence(metrics?.average_confidence)}
            icon={Shield}
            color="text-purple-400"
          />
          <MetricCard
            title="Escalation Rate"
            value={metrics?.escalation_rate != null ? `${(metrics.escalation_rate * 100).toFixed(1)}%` : "—"}
            icon={AlertTriangle}
            color="text-red-400"
          />
        </div>

        {/* Charts Row 1 */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <Card>
            <CardHeader>
              <CardTitle>Request Volume (7d)</CardTitle>
            </CardHeader>
            <CardContent>
              {timeseries?.data && timeseries.data.length > 0 ? (
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={timeseries.data}>
                    <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} tickFormatter={(v) => v.slice(5)} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip
                      contentStyle={{ background: "hsl(222,47%,10%)", border: "1px solid hsl(217,32%,20%)", borderRadius: 6 }}
                      labelStyle={{ color: "hsl(210,40%,95%)", fontSize: 11 }}
                      itemStyle={{ color: "hsl(217,91%,60%)", fontSize: 11 }}
                    />
                    <Bar dataKey="value" fill="hsl(217,91%,60%)" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-[200px] flex items-center justify-center text-muted-foreground text-sm">
                  No requests yet. Try the Playground.
                </div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle>Latency Trend (7d)</CardTitle>
            </CardHeader>
            <CardContent>
              {latencyTs?.data && latencyTs.data.length > 0 ? (
                <ResponsiveContainer width="100%" height={200}>
                  <LineChart data={latencyTs.data}>
                    <XAxis dataKey="timestamp" tick={{ fontSize: 10 }} tickFormatter={(v) => v.slice(5)} />
                    <YAxis tick={{ fontSize: 10 }} tickFormatter={(v) => `${v}ms`} />
                    <Tooltip
                      contentStyle={{ background: "hsl(222,47%,10%)", border: "1px solid hsl(217,32%,20%)", borderRadius: 6 }}
                      formatter={(v: number) => [`${v}ms`, "Avg Latency"]}
                    />
                    <Line type="monotone" dataKey="value" stroke="hsl(265,83%,68%)" strokeWidth={2} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-[200px] flex items-center justify-center text-muted-foreground text-sm">
                  No latency data yet.
                </div>
              )}
            </CardContent>
          </Card>
        </div>

        {/* Charts Row 2 */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          <Card>
            <CardHeader><CardTitle>Complexity Distribution</CardTitle></CardHeader>
            <CardContent>
              {complexityData.length > 0 ? (
                <ResponsiveContainer width="100%" height={180}>
                  <PieChart>
                    <Pie data={complexityData} dataKey="value" nameKey="name" cx="50%" cy="50%" outerRadius={70} label={({ name, percent }) => `${name} ${(percent * 100).toFixed(0)}%`} labelLine={false} fontSize={11}>
                      {complexityData.map((_, i) => <Cell key={i} fill={COLORS[i % COLORS.length]} />)}
                    </Pie>
                    <Tooltip contentStyle={{ background: "hsl(222,47%,10%)", border: "1px solid hsl(217,32%,20%)", borderRadius: 6 }} />
                  </PieChart>
                </ResponsiveContainer>
              ) : (
                <div className="h-[180px] flex items-center justify-center text-muted-foreground text-sm">No data yet</div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader><CardTitle>Routing Strategies</CardTitle></CardHeader>
            <CardContent>
              {strategyData.length > 0 ? (
                <div className="space-y-2">
                  {strategyData.slice(0, 6).map(({ name, value }, i) => (
                    <div key={name} className="flex items-center gap-2">
                      <div className="w-2 h-2 rounded-full" style={{ background: COLORS[i % COLORS.length] }} />
                      <span className="text-xs text-muted-foreground flex-1 truncate">{name}</span>
                      <span className="text-xs font-medium">{value}</span>
                    </div>
                  ))}
                </div>
              ) : (
                <div className="h-[180px] flex items-center justify-center text-muted-foreground text-sm">No data yet</div>
              )}
            </CardContent>
          </Card>

          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Cpu className="h-4 w-4" /> Provider Status
              </CardTitle>
            </CardHeader>
            <CardContent>
              <div className="space-y-3">
                {providers?.data?.map((p) => (
                  <div key={p.provider_name} className="flex items-center justify-between">
                    <div>
                      <p className="text-sm font-medium">{p.provider_name}</p>
                      <p className="text-xs text-muted-foreground">{p.model_name}</p>
                    </div>
                    <div className="flex items-center gap-1.5">
                      <Circle className={`h-2 w-2 fill-current ${p.status === "available" ? "text-emerald-400" : "text-red-400"}`} />
                      <Badge variant={p.status === "available" ? "success" : "error"} className="text-[10px]">
                        {p.status}
                      </Badge>
                    </div>
                  </div>
                ))}
                {(!providers?.data || providers.data.length === 0) && (
                  <p className="text-sm text-muted-foreground">Checking providers…</p>
                )}
              </div>
            </CardContent>
          </Card>
        </div>
      </div>
    </div>
  );
}
