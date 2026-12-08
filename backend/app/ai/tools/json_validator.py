"""JSON parsing and validation tool."""
import json
import re
import time


class JSONValidatorTool:
    async def execute(self, query: str) -> dict:
        start = time.monotonic()
        try:
            # Extract JSON from query
            json_match = re.search(r'\{.*\}|\[.*\]', query, re.DOTALL)
            if not json_match:
                return {
                    "output": "No JSON content found in the query.",
                    "success": False,
                    "duration_ms": int((time.monotonic() - start) * 1000),
                }

            json_str = json_match.group()
            parsed = json.loads(json_str)

            # Analyze structure
            if isinstance(parsed, dict):
                output = (
                    f"Valid JSON object.\n"
                    f"Keys: {list(parsed.keys())}\n"
                    f"Depth: {_json_depth(parsed)}\n"
                    f"Total fields: {_count_fields(parsed)}"
                )
            elif isinstance(parsed, list):
                output = (
                    f"Valid JSON array.\n"
                    f"Length: {len(parsed)}\n"
                    f"Item type: {type(parsed[0]).__name__ if parsed else 'empty'}"
                )
            else:
                output = f"Valid JSON scalar: {parsed}"

            return {
                "output": output,
                "success": True,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "metadata": {"valid": True, "type": type(parsed).__name__},
            }
        except json.JSONDecodeError as e:
            return {
                "output": f"Invalid JSON: {str(e)}",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
                "metadata": {"valid": False, "error": str(e)},
            }
        except Exception as e:
            return {
                "output": f"JSON validation error: {str(e)}",
                "success": False,
                "duration_ms": int((time.monotonic() - start) * 1000),
            }


def _json_depth(obj, depth=0) -> int:
    if isinstance(obj, dict):
        return max((_json_depth(v, depth + 1) for v in obj.values()), default=depth)
    if isinstance(obj, list):
        return max((_json_depth(v, depth + 1) for v in obj), default=depth)
    return depth


def _count_fields(obj) -> int:
    if isinstance(obj, dict):
        return len(obj) + sum(_count_fields(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_fields(v) for v in obj)
    return 0
