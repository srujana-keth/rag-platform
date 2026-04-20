"""Multi-tenant management for RAG-as-a-Service.

In a real SaaS RAG product, each customer (tenant) needs:
  1. Isolation: their documents are separate from other tenants
  2. Authentication: API key to identify the tenant
  3. Budget limits: cap on API calls to control costs
  4. Usage tracking: know how much each tenant is using

Implementation approach:
  - Each tenant gets a unique API key (header: X-API-Key)
  - Tenant data is stored in a namespaced Qdrant collection
    (e.g., "tenant_acme_docs" instead of shared "rag_documents")
  - Per-tenant request counters enforce budget limits
  - In-memory store for now; production would use Redis or a DB

This is a common pattern in multi-tenant AI platforms like
Pinecone (namespaces), Weaviate (tenants), and OpenAI (org IDs).
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime


@dataclass
class TenantInfo:
    """Represents a registered tenant."""

    tenant_id: str
    api_key: str
    collection_prefix: str
    max_requests_per_day: int = 1000
    requests_today: int = 0
    last_reset: datetime = field(default_factory=lambda: datetime.now(UTC))
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, str] = field(default_factory=dict)

    @property
    def collection_name(self) -> str:
        """Qdrant collection name scoped to this tenant."""
        return f"tenant_{self.collection_prefix}_docs"

    @property
    def is_over_budget(self) -> bool:
        """Check if tenant has exceeded daily request limit."""
        return self.requests_today >= self.max_requests_per_day

    def increment_usage(self) -> None:
        """Track a request. Resets counter if day has changed."""
        now = datetime.now(UTC)
        if now.date() > self.last_reset.date():
            self.requests_today = 0
            self.last_reset = now
        self.requests_today += 1


class TenantManager:
    """Manages tenant registration, lookup, and budget enforcement.

    In-memory implementation suitable for development and testing.
    Production would back this with Redis or PostgreSQL.
    """

    def __init__(self) -> None:
        self._tenants: dict[str, TenantInfo] = {}
        self._key_index: dict[str, str] = {}  # api_key -> tenant_id

    def register(
        self,
        tenant_id: str,
        max_requests_per_day: int = 1000,
        metadata: dict[str, str] | None = None,
    ) -> TenantInfo:
        """Register a new tenant and generate an API key.

        Args:
            tenant_id: Unique identifier for the tenant (e.g., "acme-corp").
            max_requests_per_day: Daily request budget.
            metadata: Optional tenant metadata.

        Returns:
            TenantInfo with the generated API key.

        Raises:
            ValueError: If tenant_id is already registered.
        """
        if tenant_id in self._tenants:
            raise ValueError(f"Tenant '{tenant_id}' already exists.")

        api_key = f"rp_{secrets.token_urlsafe(32)}"
        # Clean prefix for collection names (alphanumeric + underscore)
        prefix = "".join(c if c.isalnum() else "_" for c in tenant_id.lower())

        tenant = TenantInfo(
            tenant_id=tenant_id,
            api_key=api_key,
            collection_prefix=prefix,
            max_requests_per_day=max_requests_per_day,
            metadata=metadata or {},
        )

        self._tenants[tenant_id] = tenant
        self._key_index[api_key] = tenant_id
        return tenant

    def authenticate(self, api_key: str) -> TenantInfo | None:
        """Look up a tenant by API key.

        Returns:
            TenantInfo if the key is valid, None otherwise.
        """
        tenant_id = self._key_index.get(api_key)
        if tenant_id is None:
            return None
        return self._tenants.get(tenant_id)

    def get_tenant(self, tenant_id: str) -> TenantInfo | None:
        """Look up a tenant by ID."""
        return self._tenants.get(tenant_id)

    def list_tenants(self) -> list[TenantInfo]:
        """List all registered tenants."""
        return list(self._tenants.values())

    def check_budget(self, api_key: str) -> tuple[bool, str]:
        """Check if a tenant has budget remaining.

        Returns:
            (allowed, message) tuple.
        """
        tenant = self.authenticate(api_key)
        if tenant is None:
            return False, "Invalid API key."
        if tenant.is_over_budget:
            return False, (
                f"Daily limit of {tenant.max_requests_per_day} "
                f"requests exceeded for tenant '{tenant.tenant_id}'."
            )
        return True, "OK"

    def track_request(self, api_key: str) -> None:
        """Increment usage counter for the tenant."""
        tenant = self.authenticate(api_key)
        if tenant is not None:
            tenant.increment_usage()

    @property
    def tenant_count(self) -> int:
        """Number of registered tenants."""
        return len(self._tenants)
