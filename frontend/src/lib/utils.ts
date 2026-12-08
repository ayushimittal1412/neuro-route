import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function formatLatency(ms: number | null | undefined): string {
  if (ms == null) return "—";
  if (ms < 1000) return `${ms}ms`;
  return `${(ms / 1000).toFixed(1)}s`;
}

export function formatCost(cost: number | null | undefined): string {
  if (cost == null) return "—";
  if (cost === 0) return "$0.00 (local)";
  return `$${cost.toFixed(6)}`;
}

export function formatConfidence(score: number | null | undefined): string {
  if (score == null) return "—";
  return `${(score * 100).toFixed(1)}%`;
}

export function getComplexityColor(complexity: string | null | undefined): string {
  switch (complexity?.toUpperCase()) {
    case "LOW": return "text-emerald-400";
    case "MEDIUM": return "text-amber-400";
    case "HIGH": return "text-red-400";
    default: return "text-muted-foreground";
  }
}

export function getConfidenceColor(score: number | null | undefined): string {
  if (score == null) return "text-muted-foreground";
  if (score >= 0.75) return "text-emerald-400";
  if (score >= 0.5) return "text-amber-400";
  return "text-red-400";
}

export function getStatusColor(status: string): string {
  switch (status) {
    case "success": return "text-emerald-400";
    case "error": return "text-red-400";
    case "running": return "text-blue-400";
    case "pending": return "text-muted-foreground";
    default: return "text-muted-foreground";
  }
}

export function truncate(str: string, maxLength: number): string {
  if (str.length <= maxLength) return str;
  return str.slice(0, maxLength) + "…";
}
