"""Tests for multi-tenant auth and budget management."""

import pytest

from rag_platform.auth.tenant import TenantInfo, TenantManager


@pytest.mark.unit
class TestTenantInfo:
    """Test TenantInfo dataclass."""

    def test_collection_name_scoped(self) -> None:
        tenant = TenantInfo(
            tenant_id="acme",
            api_key="key123",
            collection_prefix="acme",
        )
        assert tenant.collection_name == "tenant_acme_docs"

    def test_not_over_budget_initially(self) -> None:
        tenant = TenantInfo(
            tenant_id="test",
            api_key="key",
            collection_prefix="test",
            max_requests_per_day=100,
        )
        assert not tenant.is_over_budget

    def test_over_budget_after_exceeding_limit(self) -> None:
        tenant = TenantInfo(
            tenant_id="test",
            api_key="key",
            collection_prefix="test",
            max_requests_per_day=3,
        )
        for _ in range(3):
            tenant.increment_usage()
        assert tenant.is_over_budget

    def test_increment_tracks_usage(self) -> None:
        tenant = TenantInfo(
            tenant_id="test",
            api_key="key",
            collection_prefix="test",
        )
        assert tenant.requests_today == 0
        tenant.increment_usage()
        assert tenant.requests_today == 1
        tenant.increment_usage()
        assert tenant.requests_today == 2


@pytest.mark.unit
class TestTenantManager:
    """Test TenantManager registration and auth."""

    def setup_method(self) -> None:
        self.manager = TenantManager()

    def test_register_creates_tenant(self) -> None:
        tenant = self.manager.register("acme-corp")
        assert tenant.tenant_id == "acme-corp"
        assert tenant.api_key.startswith("rp_")
        assert self.manager.tenant_count == 1

    def test_register_duplicate_raises(self) -> None:
        self.manager.register("acme-corp")
        with pytest.raises(ValueError, match="already exists"):
            self.manager.register("acme-corp")

    def test_authenticate_valid_key(self) -> None:
        tenant = self.manager.register("acme-corp")
        found = self.manager.authenticate(tenant.api_key)
        assert found is not None
        assert found.tenant_id == "acme-corp"

    def test_authenticate_invalid_key(self) -> None:
        self.manager.register("acme-corp")
        found = self.manager.authenticate("invalid-key")
        assert found is None

    def test_get_tenant_by_id(self) -> None:
        self.manager.register("acme-corp")
        tenant = self.manager.get_tenant("acme-corp")
        assert tenant is not None
        assert tenant.tenant_id == "acme-corp"

    def test_list_tenants(self) -> None:
        self.manager.register("tenant-a")
        self.manager.register("tenant-b")
        tenants = self.manager.list_tenants()
        assert len(tenants) == 2
        ids = {t.tenant_id for t in tenants}
        assert ids == {"tenant-a", "tenant-b"}

    def test_check_budget_valid(self) -> None:
        tenant = self.manager.register("acme-corp", max_requests_per_day=100)
        allowed, msg = self.manager.check_budget(tenant.api_key)
        assert allowed
        assert msg == "OK"

    def test_check_budget_exceeded(self) -> None:
        tenant = self.manager.register("acme-corp", max_requests_per_day=2)
        tenant.increment_usage()
        tenant.increment_usage()
        allowed, msg = self.manager.check_budget(tenant.api_key)
        assert not allowed
        assert "exceeded" in msg

    def test_check_budget_invalid_key(self) -> None:
        allowed, msg = self.manager.check_budget("bad-key")
        assert not allowed
        assert "Invalid" in msg

    def test_track_request(self) -> None:
        tenant = self.manager.register("acme-corp")
        assert tenant.requests_today == 0
        self.manager.track_request(tenant.api_key)
        assert tenant.requests_today == 1

    def test_collection_prefix_sanitized(self) -> None:
        """Special chars in tenant_id should be sanitized in collection prefix."""
        tenant = self.manager.register("Acme-Corp.AI")
        assert "_" in tenant.collection_prefix or tenant.collection_prefix.isalnum()
        # Prefix should be lowercase
        assert tenant.collection_prefix == tenant.collection_prefix.lower()

    def test_register_with_metadata(self) -> None:
        tenant = self.manager.register(
            "acme-corp",
            metadata={"plan": "enterprise"},
        )
        assert tenant.metadata["plan"] == "enterprise"
