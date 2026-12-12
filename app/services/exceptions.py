class ServiceError(Exception):
    """Base domain exception for service-layer errors."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class NotFoundError(ServiceError):
    """Raised when a requested resource does not exist."""


class ForbiddenError(ServiceError):
    """Raised when a customer attempts to access another customer's resource."""


class ConflictError(ServiceError):
    """Raised when an operation violates current resource state or eligibility."""


class ValidationError(ServiceError):
    """Raised when input values fail business validation."""


class UpstreamServiceError(ServiceError):
    """Raised when a downstream service call fails."""
