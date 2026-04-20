# ADR-0004: Multi-Tenant Isolation via API Keys and Collection Namespacing

## Status

Accepted

## Context

RAG-as-a-Service needs to serve multiple customers (tenants) with strict data isolation. Each tenant's documents and queries must be completely separate. We also need per-tenant usage tracking and budget enforcement to control costs.

## Decision

Implement tenant isolation using:

1. **API key authentication**: Each tenant gets a unique `rp_*` API key passed via `X-API-Key` header
2. **Collection namespacing**: Each tenant's data lives in a Qdrant collection named `tenant_{prefix}_docs`
3. **Per-tenant budgets**: Daily request limits tracked in-memory, reset at midnight UTC
4. **Bypass for local dev**: When `REQUIRE_AUTH=false` (default), auth is skipped

### Why API keys over JWT/OAuth?

- Simpler for machine-to-machine (M2M) API access (RAG APIs are called by applications, not browsers)
- No token refresh complexity
- Standard pattern: OpenAI, Anthropic, Pinecone all use API keys
- Can layer OAuth/JWT on top later for user-facing features

### Why collection-level isolation over row-level?

- **Stronger isolation**: No risk of cross-tenant data leaks via query bugs
- **Simpler queries**: No need to filter by tenant_id on every query
- **Independent scaling**: Can move a large tenant to dedicated infrastructure
- **Tradeoff**: More collections to manage (acceptable at <1000 tenants)

### Why in-memory store?

- Sufficient for development and testing
- Production path: swap TenantManager backend to Redis/PostgreSQL
- Clean abstraction makes this a config change, not a rewrite

## Consequences

- **Better**: Complete data isolation between tenants
- **Better**: Per-tenant cost control via budget limits
- **Better**: Easy local development with auth bypass
- **Tradeoff**: In-memory state is lost on restart (production needs persistent backing store)
- **Tradeoff**: Collection-per-tenant doesn't scale past ~1000 tenants (but sufficient for early stage)
