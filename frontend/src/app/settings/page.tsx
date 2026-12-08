"use client";

import { useState, useEffect } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { settingsApi, type SystemSettings } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Button } from "@/components/ui/button";
import { Save, Settings as SettingsIcon, Loader2 } from "lucide-react";

function SettingRow({
  label,
  description,
  children,
}: {
  label: string;
  description?: string;
  children: React.ReactNode;
}) {
  return (
    <div className="flex items-center justify-between py-3 border-b border-border last:border-0">
      <div className="max-w-xs">
        <p className="text-sm font-medium">{label}</p>
        {description && <p className="text-xs text-muted-foreground mt-0.5">{description}</p>}
      </div>
      <div className="ml-4">{children}</div>
    </div>
  );
}

export default function SettingsPage() {
  const qc = useQueryClient();
  const [form, setForm] = useState<Partial<SystemSettings>>({});
  const [saved, setSaved] = useState(false);

  const { data: settings, isLoading } = useQuery({
    queryKey: ["settings"],
    queryFn: settingsApi.get,
  });

  useEffect(() => {
    if (settings) setForm(settings);
  }, [settings]);

  const mutation = useMutation({
    mutationFn: (data: Partial<SystemSettings>) => settingsApi.update(data),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["settings"] });
      setSaved(true);
      setTimeout(() => setSaved(false), 2000);
    },
  });

  const handleSave = () => mutation.mutate(form);

  const update = <K extends keyof SystemSettings>(key: K, value: SystemSettings[K]) => {
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  if (isLoading) {
    return (
      <div className="flex flex-col h-screen">
        <Topbar title="Settings" />
        <div className="flex-1 flex items-center justify-center">
          <Loader2 className="h-6 w-6 animate-spin text-muted-foreground" />
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col min-h-screen">
      <Topbar title="Settings" />
      <div className="flex-1 p-6 space-y-6 max-w-2xl">

        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-semibold">System Configuration</h2>
            <p className="text-xs text-muted-foreground">Adjust inference behaviour, budget, and routing</p>
          </div>
          <Button onClick={handleSave} disabled={mutation.isPending} size="sm">
            {mutation.isPending ? (
              <Loader2 className="h-3.5 w-3.5 mr-1.5 animate-spin" />
            ) : (
              <Save className="h-3.5 w-3.5 mr-1.5" />
            )}
            {saved ? "Saved!" : "Save Changes"}
          </Button>
        </div>

        {/* Confidence & Routing */}
        <Card>
          <CardHeader><CardTitle className="flex items-center gap-2"><SettingsIcon className="h-4 w-4" /> Routing & Confidence</CardTitle></CardHeader>
          <CardContent>
            <SettingRow
              label="Confidence Threshold"
              description="Responses below this score trigger escalation"
            >
              <div className="flex items-center gap-2">
                <input
                  type="range" min="0.3" max="0.95" step="0.05"
                  value={form.confidence_threshold ?? 0.7}
                  onChange={(e) => update("confidence_threshold", parseFloat(e.target.value))}
                  className="w-24"
                />
                <span className="text-sm font-medium w-10 text-right">
                  {((form.confidence_threshold ?? 0.7) * 100).toFixed(0)}%
                </span>
              </div>
            </SettingRow>
            <SettingRow
              label="Max Escalation Attempts"
              description="Stop escalating after this many tries"
            >
              <input
                type="number" min="0" max="5"
                value={form.max_escalation_attempts ?? 2}
                onChange={(e) => update("max_escalation_attempts", parseInt(e.target.value))}
                className="w-16 bg-secondary border border-border rounded px-2 py-1 text-sm text-center"
              />
            </SettingRow>
          </CardContent>
        </Card>

        {/* Budget */}
        <Card>
          <CardHeader><CardTitle>Budget Limits</CardTitle></CardHeader>
          <CardContent>
            <SettingRow
              label="Max Cost per Request"
              description="Requests exceeding this are rejected or downgraded"
            >
              <div className="flex items-center gap-1">
                <span className="text-sm text-muted-foreground">$</span>
                <input
                  type="number" min="0.001" step="0.01"
                  value={form.max_cost_per_request ?? 0.1}
                  onChange={(e) => update("max_cost_per_request", parseFloat(e.target.value))}
                  className="w-20 bg-secondary border border-border rounded px-2 py-1 text-sm"
                />
              </div>
            </SettingRow>
            <SettingRow
              label="Max Token Budget"
              description="Total tokens allowed per inference call"
            >
              <input
                type="number" min="100" step="100"
                value={form.max_token_budget ?? 8000}
                onChange={(e) => update("max_token_budget", parseInt(e.target.value))}
                className="w-24 bg-secondary border border-border rounded px-2 py-1 text-sm"
              />
            </SettingRow>
            <SettingRow
              label="Max Execution Time"
              description="Total seconds before timing out"
            >
              <div className="flex items-center gap-1">
                <input
                  type="number" min="5" max="300"
                  value={form.max_execution_time_seconds ?? 60}
                  onChange={(e) => update("max_execution_time_seconds", parseInt(e.target.value))}
                  className="w-16 bg-secondary border border-border rounded px-2 py-1 text-sm"
                />
                <span className="text-sm text-muted-foreground">s</span>
              </div>
            </SettingRow>
          </CardContent>
        </Card>

        {/* RAG */}
        <Card>
          <CardHeader><CardTitle>Retrieval (RAG)</CardTitle></CardHeader>
          <CardContent>
            <SettingRow label="Enable RAG" description="Allow document retrieval for queries">
              <label className="relative inline-flex items-center cursor-pointer">
                <input
                  type="checkbox"
                  checked={form.rag_enabled ?? true}
                  onChange={(e) => update("rag_enabled", e.target.checked)}
                  className="sr-only peer"
                />
                <div className="w-9 h-5 bg-secondary rounded-full peer peer-checked:bg-primary transition-colors" />
                <div className={`absolute left-0.5 top-0.5 h-4 w-4 bg-white rounded-full transition-transform ${form.rag_enabled ? "translate-x-4" : ""}`} />
              </label>
            </SettingRow>
            <SettingRow label="Top-K Chunks" description="Number of document chunks to retrieve">
              <input
                type="number" min="1" max="20"
                value={form.rag_top_k ?? 5}
                onChange={(e) => update("rag_top_k", parseInt(e.target.value))}
                className="w-16 bg-secondary border border-border rounded px-2 py-1 text-sm text-center"
              />
            </SettingRow>
            <SettingRow label="Embedding Model" description="Local model for vector embeddings">
              <span className="text-xs text-muted-foreground font-mono">
                {form.embedding_model ?? "all-MiniLM-L6-v2"}
              </span>
            </SettingRow>
          </CardContent>
        </Card>

        <p className="text-xs text-muted-foreground">
          Provider API keys are configured in the backend <code>.env</code> file and are never stored here.
        </p>
      </div>
    </div>
  );
}
