"""FastAPI dependency for tenant authentication.

Usage in routes:
    @app.post("/v1/ingest")
    async def ingest(
        request: IngestRequest,
        tenant: TenantInfo = Depends(require_tenant),
    ):
        # tenant is authenticated and budget-checked
        collection = tenant.collection_name
        ...

When RAG_REQUIRE_AUTH=false (default for local dev), auth is bypassed
and a default tenant is used. This makes development easy while still
testing the auth path in CI/staging.
"""

from __future__ import annotations

from fastapi import Header, HTTPException

from rag_platform.auth.tenant import TenantInfo, TenantManager
from rag_platform.config import settings

# Global tenant manager -- singleton
_manager: TenantManager | None = None


def get_tenant_manager() -> TenantManager:
    """Get or create the global TenantManager."""
    global _manager
    if _manager is None:
        _manager = TenantManager()
    return _manager


# Default tenant for unauthenticated local development
_DEFAULT_TENANT = TenantInfo(
    tenant_id="default",
    api_key="dev-key",
    collection_prefix="default",
    max_requests_per_day=999_999,
)


async def require_tenant(
    x_api_key: str = Header(default=""),
) -> TenantInfo:
    """FastAPI dependency that authenticates the request.

    Reads the X-API-Key header, validates it against the tenant
    registry, and checks the budget.

    When auth is disabled (local dev), returns a default tenant.
    """
    if not settings.require_auth:
        return _DEFAULT_TENANT

    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="Missing X-API-Key header.",
        )

    manager = get_tenant_manager()

    # Authenticate
    tenant = manager.authenticate(x_api_key)
    if tenant is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid API key.",
        )

    # Check budget
    if tenant.is_over_budget:
        raise HTTPException(
            status_code=429,
            detail=(
                f"Daily request limit ({tenant.max_requests_per_day}) "
                f"exceeded for tenant '{tenant.tenant_id}'."
            ),
        )

    # Track usage
    manager.track_request(x_api_key)

    return tenant
