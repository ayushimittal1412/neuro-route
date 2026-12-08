"""Centralized exception types and FastAPI exception handlers."""
from fastapi import Request, HTTPException
from fastapi.responses import JSONResponse


class NeuroRouteError(Exception):
    """Base error for all application errors."""
    def __init__(self, message: str, error_code: str = "INTERNAL_ERROR", status_code: int = 500):
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        super().__init__(message)


class ProviderUnavailableError(NeuroRouteError):
    def __init__(self, provider: str):
        super().__init__(
            message=f"Provider '{provider}' is currently unavailable.",
            error_code="PROVIDER_UNAVAILABLE",
            status_code=503,
        )


class BudgetExceededError(NeuroRouteError):
    def __init__(self, detail: str = "Request exceeds configured budget."):
        super().__init__(
            message=detail,
            error_code="BUDGET_EXCEEDED",
            status_code=402,
        )


class DocumentNotFoundError(NeuroRouteError):
    def __init__(self, doc_id: str):
        super().__init__(
            message=f"Document '{doc_id}' not found.",
            error_code="DOCUMENT_NOT_FOUND",
            status_code=404,
        )


class ValidationError(NeuroRouteError):
    def __init__(self, detail: str):
        super().__init__(
            message=detail,
            error_code="VALIDATION_ERROR",
            status_code=422,
        )


class MaxEscalationError(NeuroRouteError):
    def __init__(self):
        super().__init__(
            message="Maximum escalation attempts reached without sufficient confidence.",
            error_code="MAX_ESCALATION_REACHED",
            status_code=200,  # Still a valid response — just uncertain
        )


def _error_response(error_code: str, message: str, status_code: int) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "error",
            "error_code": error_code,
            "message": message,
        },
    )


async def neuroroute_exception_handler(request: Request, exc: NeuroRouteError) -> JSONResponse:
    return _error_response(exc.error_code, exc.message, exc.status_code)


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return _error_response("HTTP_ERROR", exc.detail, exc.status_code)


async def generic_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Never leak internal details in production
    return _error_response("INTERNAL_ERROR", "An unexpected error occurred.", 500)
