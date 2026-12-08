"use client";

import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { modelsApi, type ModelProvider } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatLatency, formatCost } from "@/lib/utils";
import { Circle, RefreshCw, Cpu, ToggleLeft, ToggleRight } from "lucide-react";

function CapabilityBadges({ caps }: { caps: Record<string, boolean> | null }) {
  if (!caps) return null;
  return (
    <div className="flex flex-wrap gap-1">
      {Object.entries(caps)
        .filter(([, v]) => v)
        .map(([key]) => (
          <Badge key={key} variant="outline" className="text-[10px]">
            {key}
          </Badge>
        ))}
    </div>
  );
}

export default function ModelsPage() {
  const qc = useQueryClient();

  const { data: models, isLoading, refetch } = useQuery({
    queryKey: ["models"],
    queryFn: modelsApi.list,
    refetchInterval: 30000,
  });

  const toggleMutation = useMutation({
    mutationFn: ({ id, enabled }: { id: string; enabled: boolean }) =>
      modelsApi.update(id, { enabled }),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["models"] }),
  });

  if (isLoading) {
    return (
      <div className="flex flex-col h-screen">
        <Topbar title="Model Management" />
        <div className="flex-1 flex items-center justify-center">
          <p className="text-muted-foreground text-sm animate-pulse">Loading providers…</p>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col min-h-screen">
      <Topbar title="Model Management" />
      <div className="flex-1 p-6 space-y-6">

        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold">AI Providers</h2>
            <p className="text-xs text-muted-foreground">Manage model providers and routing preferences</p>
          </div>
          <Button variant="outline" size="sm" onClick={() => refetch()}>
            <RefreshCw className="h-3.5 w-3.5 mr-1.5" /> Refresh Status
          </Button>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {models?.map((model) => (
            <Card key={model.id} className={!model.enabled ? "opacity-60" : ""}>
              <CardHeader className="pb-3">
                <div className="flex items-start justify-between">
                  <div className="flex items-center gap-2.5">
                    <div className="p-2 rounded-lg bg-primary/10">
                      <Cpu className="h-4 w-4 text-primary" />
                    </div>
                    <div>
                      <CardTitle className="text-sm">{model.provider_name}</CardTitle>
                      <p className="text-xs text-muted-foreground font-mono mt-0.5">{model.model_name}</p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2">
                    <div className="flex items-center gap-1.5">
                      <Circle className={`h-2 w-2 fill-current ${
                        model.status === "available" ? "text-emerald-400" :
                        model.status === "unavailable" ? "text-red-400" : "text-amber-400"
                      }`} />
                      <span className="text-xs text-muted-foreground">{model.status ?? "unknown"}</span>
                    </div>
                    <button
                      onClick={() => toggleMutation.mutate({ id: model.id, enabled: !model.enabled })}
                      className="text-muted-foreground hover:text-foreground transition-colors"
                      title={model.enabled ? "Disable" : "Enable"}
                    >
                      {model.enabled
                        ? <ToggleRight className="h-5 w-5 text-primary" />
                        : <ToggleLeft className="h-5 w-5" />
                      }
                    </button>
                  </div>
                </div>
              </CardHeader>
              <CardContent className="space-y-3">
                <div className="grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <p className="text-muted-foreground mb-0.5">Requests</p>
                    <p className="font-medium">{model.total_requests.toLocaleString()}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground mb-0.5">Avg Latency</p>
                    <p className="font-medium">{formatLatency(model.avg_latency_ms)}</p>
                  </div>
                  <div>
                    <p className="text-muted-foreground mb-0.5">Total Cost</p>
                    <p className="font-medium">{formatCost(model.total_cost)}</p>
                  </div>
                </div>

                <div>
                  <p className="text-xs text-muted-foreground mb-1">Capabilities</p>
                  <CapabilityBadges caps={model.capabilities} />
                </div>

                <div className="flex items-center gap-2">
                  <Badge variant={model.model_type === "llm" ? "info" : "purple"} className="text-[10px]">
                    {model.model_type}
                  </Badge>
                  {model.total_tokens > 0 && (
                    <span className="text-xs text-muted-foreground">
                      {(model.total_tokens / 1000).toFixed(1)}K tokens
                    </span>
                  )}
                </div>
              </CardContent>
            </Card>
          ))}

          {(!models || models.length === 0) && (
            <div className="col-span-2 text-center py-12 text-muted-foreground">
              <Cpu className="h-8 w-8 mx-auto mb-2 opacity-30" />
              <p className="text-sm">No model providers configured.</p>
            </div>
          )}
        </div>

        {/* Provider setup notes */}
        <Card className="bg-secondary/20">
          <CardContent className="p-4">
            <p className="text-xs font-medium mb-2">Configuration Notes</p>
            <ul className="text-xs text-muted-foreground space-y-1">
              <li>• <strong className="text-foreground">Gemini:</strong> Set <code className="bg-background px-1 rounded">GEMINI_API_KEY</code> in backend <code>.env</code> to enable.</li>
              <li>• <strong className="text-foreground">Ollama:</strong> Install Ollama and run <code className="bg-background px-1 rounded">ollama pull llama3.2:3b</code>.</li>
              <li>• API keys are never stored in the frontend or database.</li>
            </ul>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
