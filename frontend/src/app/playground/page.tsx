"use client";

import { useState, useRef } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { inferenceApi, documentsApi, type InferenceResponse } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { formatLatency, formatCost, formatConfidence, getComplexityColor, getConfidenceColor } from "@/lib/utils";
import { Send, Paperclip, Zap, Brain, Wrench, Shield, Clock, DollarSign, ChevronDown, ChevronUp, RotateCcw } from "lucide-react";

const EXAMPLE_PROMPTS = [
  "What is machine learning?",
  "What is 4587 multiplied by 923?",
  "Explain the bias-variance trade-off in machine learning.",
  "Compare microservices and monolithic architectures for a high-traffic financial platform.",
  "Explain how gradient descent works step by step.",
  "What is the CAP theorem and its implications for distributed systems?",
  "Debug this Python code: def fib(n): return fib(n-1)+fib(n-2) if n>1 else n — why is it slow for n=40?",
  "What is a Python decorator?",
];

interface Message {
  id: string;
  role: "user" | "assistant";
  content: string;
  metadata?: InferenceResponse;
}

function ExecutionPanel({ result }: { result: InferenceResponse }) {
  const [expanded, setExpanded] = useState(false);

  const confidenceColor = getConfidenceColor(result.confidence_score);
  const complexityColor = getComplexityColor(result.complexity);

  return (
    <div className="rounded-lg border border-border bg-secondary/30 p-4 space-y-3 text-sm">
      {/* Quick stats */}
      <div className="grid grid-cols-2 gap-x-6 gap-y-2">
        <div className="flex items-center gap-2">
          <Brain className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground text-xs">Complexity</span>
          <span className={`font-medium text-xs ${complexityColor}`}>{result.complexity ?? "—"}</span>
        </div>
        <div className="flex items-center gap-2">
          <Zap className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground text-xs">Strategy</span>
          <span className="font-medium text-xs text-blue-400">{result.selected_strategy ?? "—"}</span>
        </div>
        <div className="flex items-center gap-2">
          <Shield className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground text-xs">Confidence</span>
          <span className={`font-medium text-xs ${confidenceColor}`}>{formatConfidence(result.confidence_score)}</span>
        </div>
        <div className="flex items-center gap-2">
          <Clock className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground text-xs">Latency</span>
          <span className="font-medium text-xs">{formatLatency(result.total_latency_ms)}</span>
        </div>
        <div className="flex items-center gap-2">
          <DollarSign className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-muted-foreground text-xs">Cost</span>
          <span className="font-medium text-xs">{formatCost(result.estimated_cost)} est.</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="text-muted-foreground text-xs">Tokens</span>
          <span className="font-medium text-xs">{result.total_tokens ?? "—"}</span>
        </div>
      </div>

      {/* Badges */}
      <div className="flex flex-wrap gap-1.5">
        {result.requires_retrieval && <Badge variant="info" className="text-[10px]">RAG</Badge>}
        {result.requires_tools && <Badge variant="purple" className="text-[10px]">Tools</Badge>}
        {result.escalation_count > 0 && <Badge variant="warning" className="text-[10px]">Escalated ×{result.escalation_count}</Badge>}
        <Badge variant={result.status === "success" ? "success" : "error"} className="text-[10px]">
          {result.status}
        </Badge>
      </div>

      {/* Execution trace toggle */}
      {result.execution_trace.length > 0 && (
        <div>
          <button
            onClick={() => setExpanded(!expanded)}
            className="flex items-center gap-1 text-xs text-muted-foreground hover:text-foreground transition-colors"
          >
            {expanded ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />}
            Execution trace ({result.execution_trace.length} nodes)
          </button>
          {expanded && (
            <div className="mt-2 space-y-1">
              {result.execution_trace.map((node) => (
                <div
                  key={node.sequence_number}
                  className="flex items-center gap-2 text-xs py-0.5"
                >
                  <span className={`w-1.5 h-1.5 rounded-full flex-shrink-0 ${
                    node.node_status === "success" ? "bg-emerald-400" :
                    node.node_status === "error" ? "bg-red-400" :
                    node.node_status === "skipped" ? "bg-muted-foreground" : "bg-amber-400"
                  }`} />
                  <span className="text-muted-foreground w-32 truncate">{node.node_name}</span>
                  <span className="text-xs">{node.duration_ms != null ? `${node.duration_ms}ms` : "—"}</span>
                  {node.error_message && (
                    <span className="text-red-400 truncate max-w-[200px]">{node.error_message}</span>
                  )}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function PlaygroundPage() {
  const [input, setInput] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [uploadedDocIds, setUploadedDocIds] = useState<string[]>([]);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const { data: docs } = useQuery({
    queryKey: ["documents"],
    queryFn: documentsApi.list,
  });

  const mutation = useMutation({
    mutationFn: inferenceApi.create,
    onSuccess: (data, variables) => {
      const assistantMessage: Message = {
        id: data.request_id,
        role: "assistant",
        content: data.final_response || data.error_message || "No response generated.",
        metadata: data,
      };
      setMessages((prev) => [...prev, assistantMessage]);
    },
    onError: (err: Error) => {
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now().toString(),
          role: "assistant",
          content: `Error: ${err.message}`,
        },
      ]);
    },
  });

  const handleSubmit = () => {
    const text = input.trim();
    if (!text || mutation.isPending) return;

    const userMessage: Message = {
      id: Date.now().toString(),
      role: "user",
      content: text,
    };
    setMessages((prev) => [...prev, userMessage]);
    setInput("");

    mutation.mutate({
      input_text: text,
      document_ids: uploadedDocIds.length > 0 ? uploadedDocIds : undefined,
    });
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    try {
      const doc = await documentsApi.upload(file);
      setUploadedDocIds((prev) => [...prev, doc.id]);
      setMessages((prev) => [
        ...prev,
        {
          id: Date.now().toString(),
          role: "assistant",
          content: `📄 Uploaded **${doc.filename}** (${doc.chunk_count} chunks indexed). You can now ask questions about it.`,
        },
      ]);
    } catch (err) {
      alert(`Upload failed: ${err}`);
    }
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <div className="flex flex-col h-screen">
      <Topbar title="AI Playground" />

      <div className="flex flex-1 overflow-hidden">
        {/* Chat area */}
        <div className="flex-1 flex flex-col overflow-hidden">
          {/* Messages */}
          <div className="flex-1 overflow-y-auto p-6 space-y-6">
            {messages.length === 0 && (
              <div className="text-center py-16">
                <div className="inline-flex h-14 w-14 items-center justify-center rounded-full bg-primary/10 mb-4">
                  <Zap className="h-7 w-7 text-primary" />
                </div>
                <h2 className="text-lg font-semibold mb-2">NeuroRoute Playground</h2>
                <p className="text-sm text-muted-foreground mb-6 max-w-sm mx-auto">
                  Ask anything. The system analyzes each request and routes it to the optimal AI model.
                </p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-w-xl mx-auto">
                  {EXAMPLE_PROMPTS.slice(0, 4).map((prompt) => (
                    <button
                      key={prompt}
                      onClick={() => setInput(prompt)}
                      className="text-left text-xs p-3 rounded-lg border border-border hover:bg-secondary transition-colors text-muted-foreground hover:text-foreground"
                    >
                      {prompt}
                    </button>
                  ))}
                </div>
              </div>
            )}

            {messages.map((msg) => (
              <div key={msg.id} className={`flex ${msg.role === "user" ? "justify-end" : "justify-start"}`}>
                <div className={`max-w-2xl space-y-2 ${msg.role === "user" ? "items-end" : "items-start"} flex flex-col`}>
                  <div className={`rounded-lg px-4 py-3 text-sm ${
                    msg.role === "user"
                      ? "bg-primary text-primary-foreground"
                      : "bg-secondary/50 border border-border text-foreground"
                  }`}>
                    <pre className="whitespace-pre-wrap font-sans">{msg.content}</pre>
                  </div>
                  {msg.metadata && <ExecutionPanel result={msg.metadata} />}
                </div>
              </div>
            ))}

            {mutation.isPending && (
              <div className="flex justify-start">
                <div className="bg-secondary/50 border border-border rounded-lg px-4 py-3">
                  <div className="flex items-center gap-2 text-sm text-muted-foreground">
                    <div className="flex gap-1">
                      <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: "0ms" }} />
                      <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: "150ms" }} />
                      <span className="h-1.5 w-1.5 rounded-full bg-primary animate-bounce" style={{ animationDelay: "300ms" }} />
                    </div>
                    Processing…
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Input area */}
          <div className="border-t border-border p-4">
            {uploadedDocIds.length > 0 && (
              <div className="flex items-center gap-2 mb-2">
                <span className="text-xs text-muted-foreground">Attached docs:</span>
                {uploadedDocIds.map((id) => {
                  const doc = docs?.find((d) => d.id === id);
                  return (
                    <Badge key={id} variant="info" className="text-[10px]">
                      {doc?.filename ?? id.slice(0, 8)}
                    </Badge>
                  );
                })}
              </div>
            )}
            <div className="flex gap-2">
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleFileUpload}
                accept=".pdf,.txt,.docx,.md"
                className="hidden"
              />
              <button
                onClick={() => fileInputRef.current?.click()}
                className="flex-shrink-0 p-2 rounded-lg border border-border hover:bg-secondary transition-colors text-muted-foreground hover:text-foreground"
                title="Upload document"
              >
                <Paperclip className="h-4 w-4" />
              </button>
              <textarea
                ref={textareaRef}
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={handleKeyDown}
                placeholder="Ask anything… (Shift+Enter for newline)"
                rows={2}
                className="flex-1 resize-none rounded-lg border border-border bg-secondary/30 px-3 py-2 text-sm placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <Button
                onClick={handleSubmit}
                disabled={!input.trim() || mutation.isPending}
                size="icon"
                className="flex-shrink-0 h-auto py-2 px-3"
              >
                <Send className="h-4 w-4" />
              </Button>
              {messages.length > 0 && (
                <button
                  onClick={() => { setMessages([]); setUploadedDocIds([]); }}
                  className="flex-shrink-0 p-2 rounded-lg border border-border hover:bg-secondary transition-colors text-muted-foreground hover:text-foreground"
                  title="Clear conversation"
                >
                  <RotateCcw className="h-4 w-4" />
                </button>
              )}
            </div>
          </div>
        </div>

        {/* Right sidebar: examples */}
        <div className="w-56 border-l border-border p-4 overflow-y-auto hidden lg:block">
          <p className="text-xs font-medium text-muted-foreground mb-3 uppercase tracking-wider">Examples</p>
          <div className="space-y-1.5">
            {EXAMPLE_PROMPTS.map((prompt) => (
              <button
                key={prompt}
                onClick={() => setInput(prompt)}
                className="w-full text-left text-xs p-2.5 rounded-md border border-border hover:bg-secondary transition-colors text-muted-foreground hover:text-foreground leading-relaxed"
              >
                {prompt}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}
