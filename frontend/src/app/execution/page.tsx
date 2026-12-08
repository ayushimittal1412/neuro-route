"use client";

import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { inferenceApi, type InferenceResponse, type ExecutionTraceNode } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { formatLatency, getComplexityColor, truncate } from "@/lib/utils";
import { ChevronRight, Circle } from "lucide-react";

function NodeCard({ node, selected, onClick }: {
  node: ExecutionTraceNode;
  selected: boolean;
  onClick: () => void;
}) {
  const statusColors: Record<string, string> = {
    success: "bg-emerald-500/20 border-emerald-500/40 text-emerald-400",
    error: "bg-red-500/20 border-red-500/40 text-red-400",
    skipped: "bg-muted border-border text-muted-foreground",
    running: "bg-blue-500/20 border-blue-500/40 text-blue-400",
    pending: "bg-muted border-border text-muted-foreground",
  };

  const dotColors: Record<string, string> = {
    success: "text-emerald-400",
    error: "text-red-400",
    skipped: "text-muted-foreground",
    running: "text-blue-400",
    pending: "text-muted-foreground",
  };

  const colorClass = statusColors[node.node_status] || statusColors.pending;
  const dotColor = dotColors[node.node_status] || dotColors.pending;

  return (
    <button
      onClick={onClick}
      className={`w-full text-left rounded-lg border p-3 transition-colors ${
        selected ? "ring-1 ring-primary" : ""
      } ${colorClass}`}
    >
      <div className="flex items-center gap-2 mb-1">
        <Circle className={`h-2 w-2 fill-current ${dotColor}`} />
        <span className="text-xs font-medium">{node.node_name.replace(/_/g, " ")}</span>
        <span className="ml-auto text-xs opacity-70">{node.duration_ms != null ? `${node.duration_ms}ms` : "—"}</span>
      </div>
      {node.error_message && (
        <p className="text-xs opacity-75 truncate">{node.error_message}</p>
      )}
    </button>
  );
}

function NodeDetail({ node }: { node: ExecutionTraceNode }) {
  return (
    <div className="space-y-4">
      <div className="flex items-center gap-2">
        <span className="text-sm font-semibold">{node.node_name.replace(/_/g, " ")}</span>
        <Badge variant={
          node.node_status === "success" ? "success" :
          node.node_status === "error" ? "error" :
          node.node_status === "skipped" ? "outline" : "info"
        } className="text-[10px]">
          {node.node_status}
        </Badge>
      </div>

      <div className="grid grid-cols-2 gap-3 text-xs">
        <div>
          <p className="text-muted-foreground mb-1">Duration</p>
          <p className="font-medium">{node.duration_ms != null ? `${node.duration_ms}ms` : "—"}</p>
        </div>
        <div>
          <p className="text-muted-foreground mb-1">Sequence</p>
          <p className="font-medium">#{node.sequence_number}</p>
        </div>
      </div>

      {node.input_metadata && Object.keys(node.input_metadata).length > 0 && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Input</p>
          <pre className="text-xs bg-background border border-border rounded p-2 overflow-auto max-h-40">
            {JSON.stringify(node.input_metadata, null, 2)}
          </pre>
        </div>
      )}

      {node.output_metadata && Object.keys(node.output_metadata).length > 0 && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Output</p>
          <pre className="text-xs bg-background border border-border rounded p-2 overflow-auto max-h-40">
            {JSON.stringify(node.output_metadata, null, 2)}
          </pre>
        </div>
      )}

      {node.error_message && (
        <div>
          <p className="text-xs text-muted-foreground mb-1">Error</p>
          <p className="text-xs text-red-400 bg-red-500/10 border border-red-500/20 rounded p-2">
            {node.error_message}
          </p>
        </div>
      )}
    </div>
  );
}

export default function ExecutionGraphPage() {
  const [selectedRequestId, setSelectedRequestId] = useState<string | null>(null);
  const [selectedNodeIdx, setSelectedNodeIdx] = useState<number | null>(null);

  const { data: history } = useQuery({
    queryKey: ["inference-history"],
    queryFn: () => inferenceApi.history(1, 20),
  });

  const { data: selectedRequest } = useQuery({
    queryKey: ["inference", selectedRequestId],
    queryFn: () => inferenceApi.get(selectedRequestId!),
    enabled: !!selectedRequestId,
  });

  const nodes = selectedRequest?.execution_trace ?? [];
  const selectedNode = selectedNodeIdx != null ? nodes[selectedNodeIdx] : null;

  return (
    <div className="flex flex-col h-screen">
      <Topbar title="Execution Graph" />
      <div className="flex flex-1 overflow-hidden">

        {/* Request list */}
        <div className="w-64 border-r border-border p-4 overflow-y-auto flex-shrink-0">
          <p className="text-xs font-medium text-muted-foreground mb-3 uppercase tracking-wider">Recent Requests</p>
          {!history || history.length === 0 ? (
            <p className="text-xs text-muted-foreground">No requests yet. Use the Playground.</p>
          ) : (
            <div className="space-y-1.5">
              {history.map((req) => (
                <button
                  key={req.id}
                  onClick={() => { setSelectedRequestId(req.id); setSelectedNodeIdx(null); }}
                  className={`w-full text-left rounded-md p-2.5 border transition-colors ${
                    selectedRequestId === req.id
                      ? "border-primary/50 bg-primary/10"
                      : "border-border hover:bg-secondary"
                  }`}
                >
                  <p className="text-xs font-medium truncate mb-0.5">{truncate(req.input_text, 40)}</p>
                  <div className="flex items-center gap-1.5">
                    <span className={`text-[10px] font-medium ${getComplexityColor(req.complexity)}`}>
                      {req.complexity ?? "—"}
                    </span>
                    <span className="text-[10px] text-muted-foreground">·</span>
                    <span className="text-[10px] text-muted-foreground">{formatLatency(req.total_latency_ms)}</span>
                  </div>
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Graph / trace view */}
        <div className="flex-1 p-6 overflow-y-auto">
          {!selectedRequestId ? (
            <div className="flex items-center justify-center h-full">
              <div className="text-center">
                <p className="text-muted-foreground text-sm">Select a request to view its execution graph.</p>
              </div>
            </div>
          ) : (
            <div>
              {selectedRequest && (
                <div className="mb-4 flex items-center gap-3">
                  <Badge variant={selectedRequest.status === "success" ? "success" : "error"}>
                    {selectedRequest.status}
                  </Badge>
                  <span className={`text-sm font-medium ${getComplexityColor(selectedRequest.complexity)}`}>
                    {selectedRequest.complexity}
                  </span>
                  <span className="text-sm text-muted-foreground">→</span>
                  <span className="text-sm text-blue-400">{selectedRequest.selected_strategy}</span>
                  <span className="text-sm text-muted-foreground ml-auto">{formatLatency(selectedRequest.total_latency_ms)}</span>
                </div>
              )}

              {/* Linear trace visualization */}
              <div className="flex flex-wrap gap-2 mb-6">
                {nodes.map((node, i) => (
                  <div key={i} className="flex items-center gap-2">
                    <NodeCard
                      node={node}
                      selected={selectedNodeIdx === i}
                      onClick={() => setSelectedNodeIdx(selectedNodeIdx === i ? null : i)}
                    />
                    {i < nodes.length - 1 && (
                      <ChevronRight className="h-3 w-3 text-muted-foreground flex-shrink-0" />
                    )}
                  </div>
                ))}
              </div>

              {nodes.length === 0 && (
                <p className="text-sm text-muted-foreground">No execution trace available for this request.</p>
              )}
            </div>
          )}
        </div>

        {/* Node detail panel */}
        {selectedNode && (
          <div className="w-72 border-l border-border p-4 overflow-y-auto flex-shrink-0">
            <p className="text-xs font-medium text-muted-foreground mb-3 uppercase tracking-wider">Node Detail</p>
            <NodeDetail node={selectedNode} />
          </div>
        )}
      </div>
    </div>
  );
}
