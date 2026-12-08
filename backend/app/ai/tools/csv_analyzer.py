"""CSV analysis tool — reads uploaded CSV files and performs statistical analysis."""
import time
import io
import re
from pathlib import Path
from app.core.config import get_settings

settings = get_settings()


class CSVAnalyzerTool:
    async def execute(self, query: str) -> dict:
        start = time.monotonic()
        try:
            import pandas as pd

            # Look for uploaded CSV files in the upload directory
            upload_dir = Path(settings.upload_dir)
            csv_files = list(upload_dir.glob("*.csv")) if upload_dir.exists() else []

            if not csv_files:
                return {
                    "output": "No CSV files found. Please upload a CSV file first.",
                    "success": False,
                    "duration_ms": int((time.monotonic() - start) * 1000),
                }

            # Use the most recently uploaded CSV
            csv_file = max(csv_files, key=lambda f: f.stat().st_mtime)
            df = pd.read_csv(csv_file)

            # Build analysis output
            output_parts = [f"File: {csv_file.name}", f"Shape: {df.shape[0]} rows × {df.shape[1]} columns"]

            # Numeric summary
            numeric_cols = df.select_dtypes(include="number").columns.tolist()
            if numeric_cols:
                desc = df[numeric_cols].describe()
                output_parts.append(f"\nNumeric columns: {', '.join(numeric_cols)}")
                output_parts.append(str(desc.round(2)))

            # Detect query intent
            query_lower = query.lower()
            if "max" in query_lower or "highest" in query_lower or "top" in query_lower:
                for col in numeric_cols:
                    idx = df[col].idxmax()
                    output_parts.append(f"\nHighest {col}: {df[col].max()} (row {idx})")

            if "min" in query_lower or "lowest" in query_lower:
                for col in numeric_cols:
                    output_parts.append(f"Lowest {col}: {df[col].min()}")

            if "average" in query_lower or "mean" in query_lower:
                for col in numeric_cols:
                    output_parts.append(f"Mean {col}: {df[col].mean():.2f}")

            if "total" in query_lower or "sum" in query_lower:
                for col in numeric_cols:
                    output_parts.append(f"Sum {col}: {df[col].sum():.2f}")

            return {
                "output": "\n".join(output_parts),
                "success": True,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "metadata": {"rows": df.shape[0], "cols": df.shape[1], "file": csv_file.name},
            }
        except Exception as e:
            return {
                "output": f"CSV analysis error: {str(e)}",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
            }
