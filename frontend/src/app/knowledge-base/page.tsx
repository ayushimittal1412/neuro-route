"use client";

import { useState, useCallback } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import { documentsApi, type DocumentItem, type DocumentChunk } from "@/lib/api";
import { Topbar } from "@/components/shared/topbar";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { useDropzone } from "react-dropzone";
import { Upload, FileText, Trash2, Search, Loader2, BookOpen } from "lucide-react";

function DocumentCard({
  doc,
  onDelete,
}: {
  doc: DocumentItem;
  onDelete: (id: string) => void;
}) {
  const statusVariant: Record<string, "success" | "warning" | "error" | "info"> = {
    ready: "success",
    processing: "warning",
    error: "error",
    pending: "info",
  };

  const extColors: Record<string, string> = {
    pdf: "text-red-400",
    txt: "text-blue-400",
    docx: "text-blue-500",
    md: "text-purple-400",
  };

  const size = doc.file_size_bytes
    ? doc.file_size_bytes < 1024
      ? `${doc.file_size_bytes}B`
      : doc.file_size_bytes < 1024 * 1024
      ? `${(doc.file_size_bytes / 1024).toFixed(1)}KB`
      : `${(doc.file_size_bytes / 1024 / 1024).toFixed(1)}MB`
    : "—";

  return (
    <Card>
      <CardContent className="p-4">
        <div className="flex items-start justify-between gap-2">
          <div className="flex items-start gap-3 min-w-0">
            <FileText className={`h-5 w-5 mt-0.5 flex-shrink-0 ${extColors[doc.file_type] ?? "text-muted-foreground"}`} />
            <div className="min-w-0">
              <p className="text-sm font-medium truncate">{doc.filename}</p>
              <div className="flex items-center gap-2 mt-0.5">
                <span className="text-xs text-muted-foreground">{size}</span>
                <span className="text-xs text-muted-foreground">·</span>
                <span className="text-xs text-muted-foreground">{doc.chunk_count} chunks</span>
                <span className="text-xs text-muted-foreground">·</span>
                <span className="text-xs text-muted-foreground">
                  {new Date(doc.created_at).toLocaleDateString()}
                </span>
              </div>
            </div>
          </div>
          <div className="flex items-center gap-2 flex-shrink-0">
            <Badge variant={statusVariant[doc.processing_status] ?? "outline"} className="text-[10px]">
              {doc.processing_status}
            </Badge>
            <button
              onClick={() => onDelete(doc.id)}
              className="text-muted-foreground hover:text-red-400 transition-colors"
              title="Delete document"
            >
              <Trash2 className="h-4 w-4" />
            </button>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

function ChunkResult({ chunk }: { chunk: DocumentChunk }) {
  return (
    <div className="rounded-lg border border-border p-3 space-y-1.5">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <FileText className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="text-xs font-medium">{chunk.filename}</span>
          <span className="text-xs text-muted-foreground">chunk #{chunk.chunk_index}</span>
        </div>
        <span className="text-xs text-primary font-medium">
          {(chunk.relevance_score * 100).toFixed(1)}% match
        </span>
      </div>
      <p className="text-xs text-muted-foreground leading-relaxed line-clamp-4">{chunk.chunk_text}</p>
    </div>
  );
}

export default function KnowledgeBasePage() {
  const qc = useQueryClient();
  const [searchQuery, setSearchQuery] = useState("");
  const [searchResults, setSearchResults] = useState<DocumentChunk[] | null>(null);
  const [searching, setSearching] = useState(false);

  const { data: docs, isLoading } = useQuery({
    queryKey: ["documents"],
    queryFn: documentsApi.list,
  });

  const uploadMutation = useMutation({
    mutationFn: (file: File) => documentsApi.upload(file),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["documents"] }),
  });

  const deleteMutation = useMutation({
    mutationFn: (id: string) => documentsApi.delete(id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["documents"] }),
  });

  const onDrop = useCallback(
    (acceptedFiles: File[]) => {
      acceptedFiles.forEach((file) => uploadMutation.mutate(file));
    },
    [uploadMutation]
  );

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      "application/pdf": [".pdf"],
      "text/plain": [".txt"],
      "application/vnd.openxmlformats-officedocument.wordprocessingml.document": [".docx"],
      "text/markdown": [".md"],
    },
    maxSize: 50 * 1024 * 1024,
  });

  const handleSearch = async () => {
    if (!searchQuery.trim()) return;
    setSearching(true);
    try {
      const results = await documentsApi.search({ query: searchQuery, top_k: 5 });
      setSearchResults(results.chunks);
    } catch {
      setSearchResults([]);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="flex flex-col min-h-screen">
      <Topbar title="Knowledge Base" />
      <div className="flex-1 p-6 space-y-6">

        {/* Upload zone */}
        <Card>
          <CardContent className="p-0">
            <div
              {...getRootProps()}
              className={`rounded-lg p-8 border-2 border-dashed transition-colors cursor-pointer text-center ${
                isDragActive ? "border-primary bg-primary/5" : "border-border hover:border-primary/50"
              }`}
            >
              <input {...getInputProps()} />
              {uploadMutation.isPending ? (
                <div className="flex flex-col items-center gap-2">
                  <Loader2 className="h-8 w-8 text-primary animate-spin" />
                  <p className="text-sm text-muted-foreground">Uploading and indexing…</p>
                </div>
              ) : (
                <>
                  <Upload className="h-8 w-8 text-muted-foreground mx-auto mb-2" />
                  <p className="text-sm font-medium mb-1">
                    {isDragActive ? "Drop files here" : "Upload documents"}
                  </p>
                  <p className="text-xs text-muted-foreground">
                    PDF, TXT, DOCX, Markdown · Max 50MB
                  </p>
                </>
              )}
            </div>
          </CardContent>
        </Card>

        {/* Test retrieval */}
        <Card>
          <CardHeader><CardTitle className="flex items-center gap-2"><Search className="h-4 w-4" /> Test Retrieval</CardTitle></CardHeader>
          <CardContent className="space-y-3">
            <div className="flex gap-2">
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleSearch()}
                placeholder="Search your documents…"
                className="flex-1 bg-secondary border border-border rounded-md px-3 py-2 text-sm placeholder:text-muted-foreground focus:outline-none focus:ring-1 focus:ring-primary"
              />
              <Button onClick={handleSearch} disabled={searching} size="sm">
                {searching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Search className="h-3.5 w-3.5" />}
              </Button>
            </div>
            {searchResults !== null && (
              <div className="space-y-2">
                {searchResults.length === 0 ? (
                  <p className="text-xs text-muted-foreground">No relevant chunks found.</p>
                ) : (
                  searchResults.map((chunk, i) => <ChunkResult key={i} chunk={chunk} />)
                )}
              </div>
            )}
          </CardContent>
        </Card>

        {/* Document list */}
        <div>
          <h3 className="text-sm font-medium mb-3">
            Documents {docs && docs.length > 0 && <span className="text-muted-foreground">({docs.length})</span>}
          </h3>
          {isLoading ? (
            <p className="text-muted-foreground text-sm animate-pulse">Loading…</p>
          ) : !docs || docs.length === 0 ? (
            <Card>
              <CardContent className="py-10 text-center text-muted-foreground">
                <BookOpen className="h-8 w-8 mx-auto mb-2 opacity-30" />
                <p className="text-sm">No documents uploaded yet.</p>
              </CardContent>
            </Card>
          ) : (
            <div className="space-y-2">
              {docs.map((doc) => (
                <DocumentCard
                  key={doc.id}
                  doc={doc}
                  onDelete={(id) => {
                    if (confirm(`Delete "${doc.filename}"?`)) deleteMutation.mutate(id);
                  }}
                />
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
