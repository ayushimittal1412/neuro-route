"use client";

import { useQuery } from "@tanstack/react-query";
import { healthApi } from "@/lib/api";
import { cn } from "@/lib/utils";
import { Circle } from "lucide-react";

export function Topbar({ title }: { title: string }) {
  const { data: health } = useQuery({
    queryKey: ["health"],
    queryFn: healthApi.get,
    refetchInterval: 30000,
  });

  const { data: providers } = useQuery({
    queryKey: ["provider-health"],
    queryFn: healthApi.providers,
    refetchInterval: 60000,
  });

  const availableCount = providers?.data?.filter((p) => p.status === "available").length ?? 0;
  const totalProviders = providers?.data?.length ?? 0;

  return (
    <header className="sticky top-0 z-30 flex h-14 items-center justify-between border-b border-border bg-background/80 backdrop-blur px-6">
      <h1 className="text-sm font-semibold text-foreground">{title}</h1>
      <div className="flex items-center gap-4">
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <Circle
            className={cn(
              "h-2 w-2 fill-current",
              health ? "text-emerald-400" : "text-muted-foreground"
            )}
          />
          <span>API {health ? "online" : "offline"}</span>
        </div>
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <Circle
            className={cn(
              "h-2 w-2 fill-current",
              availableCount > 0 ? "text-emerald-400" : "text-amber-400"
            )}
          />
          <span>
            {availableCount}/{totalProviders} providers
          </span>
        </div>
      </div>
    </header>
  );
}
