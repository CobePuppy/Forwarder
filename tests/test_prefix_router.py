from __future__ import annotations

import asyncio

import pytest

from forwarder import ForwarderConfig, InstanceConfig, PrefixRouter, RoutingConfig, SmartHotspotRouter


@pytest.fixture
def router() -> PrefixRouter:
    cfg = ForwarderConfig(
        listen_port=9000,
        routing=RoutingConfig(route_strategy="prefix_hash", prefix_max_chars=128),
        instances=[
            InstanceConfig(name="a", base_url="http://127.0.0.1:8000", api_key="EMPTY"),
            InstanceConfig(name="b", base_url="http://127.0.0.1:8001", api_key="EMPTY"),
        ],
    )
    return PrefixRouter(cfg)


@pytest.fixture
def hotspot_router() -> PrefixRouter:
    cfg = ForwarderConfig(
        listen_port=9000,
        routing=RoutingConfig(
            route_strategy="smart_hotspot",
            prefix_max_chars=128,
            hotspot_threshold=3,
            hotspot_window_sec=60,
        ),
        instances=[
            InstanceConfig(name="a", base_url="http://127.0.0.1:8000", api_key="EMPTY"),
            InstanceConfig(name="b", base_url="http://127.0.0.1:8001", api_key="EMPTY"),
        ],
    )
    return PrefixRouter(cfg)


@pytest.mark.asyncio
async def test_same_prefix_goes_to_same_backend(router: PrefixRouter) -> None:
    payload = {
        "routing": {"route_strategy": "prefix_hash", "prefix_key": "rag_doc_A"},
        "messages": [{"role": "user", "content": "question 1"}],
    }
    first = await router.decide(payload)
    second = await router.decide(payload)
    assert first.backend_index == second.backend_index
    assert first.prefix_source == "routing.prefix_key"


@pytest.mark.asyncio
async def test_round_robin_alternates_backends(router: PrefixRouter) -> None:
    payload = {
        "routing": {"route_strategy": "round_robin", "prefix_key": "same"},
        "messages": [{"role": "user", "content": "question"}],
    }
    first = await router.decide(payload)
    second = await router.decide(payload)
    assert first.backend_index != second.backend_index


@pytest.mark.asyncio
async def test_least_inflight_avoids_busy_backend(router: PrefixRouter) -> None:
    payload = {
        "routing": {"route_strategy": "least_inflight", "prefix_key": "same"},
        "messages": [{"role": "user", "content": "question"}],
    }
    busy = await router.decide(payload, reserve=True)
    next_choice = await router.decide(payload)

    assert next_choice.backend_index != busy.backend_index
    assert next_choice.least_inflight_at_decision == 0

    await router.release_backend(busy.target_backend.name)


@pytest.mark.asyncio
async def test_prefix_load_balance_falls_back_when_preferred_backend_is_busy(
    router: PrefixRouter,
) -> None:
    payload = {
        "routing": {"route_strategy": "prefix_load_balance", "prefix_key": "hot_prefix"},
        "messages": [{"role": "user", "content": "question"}],
    }
    first = await router.decide(payload, reserve=True)
    second = await router.decide(payload, reserve=True)
    fallback = await router.decide(payload)

    assert first.backend_index == second.backend_index
    assert fallback.backend_index != first.backend_index
    assert fallback.preferred_backend_index == first.backend_index
    assert fallback.load_balance_fallback is True

    await router.release_backend(first.target_backend.name)
    await router.release_backend(second.target_backend.name)


@pytest.mark.asyncio
async def test_smart_hotspot_uses_prefix_hash_before_threshold(hotspot_router: PrefixRouter) -> None:
    payload = {
        "routing": {"route_strategy": "smart_hotspot", "prefix_key": "warm_prefix"},
        "messages": [{"role": "user", "content": "question"}],
    }
    first = await hotspot_router.decide(payload)
    second = await hotspot_router.decide(payload)

    assert first.backend_index == second.backend_index
    assert second.hotspot is False
    assert second.hotspot_window_count == 2
    assert second.smart_hotspot_mode == "prefix_hash"


@pytest.mark.asyncio
async def test_smart_hotspot_switches_hot_prefix_to_least_inflight(
    hotspot_router: PrefixRouter,
) -> None:
    payload = {
        "routing": {"route_strategy": "smart_hotspot", "prefix_key": "hot_prefix"},
        "messages": [{"role": "user", "content": "question"}],
    }
    first = await hotspot_router.decide(payload, reserve=True)
    second = await hotspot_router.decide(payload, reserve=True)
    hot = await hotspot_router.decide(payload)

    assert first.backend_index == second.backend_index
    assert hot.hotspot is True
    assert hot.hotspot_window_count == 3
    assert hot.preferred_backend_index == first.backend_index
    assert hot.backend_index != first.backend_index
    assert hot.smart_hotspot_mode == "least_inflight"

    await hotspot_router.release_backend(first.target_backend.name)
    await hotspot_router.release_backend(second.target_backend.name)


@pytest.mark.asyncio
async def test_smart_hotspot_cools_down_after_window_expires() -> None:
    cfg = ForwarderConfig(
        listen_port=9000,
        routing=RoutingConfig(
            route_strategy="smart_hotspot",
            prefix_max_chars=128,
            hotspot_threshold=2,
            hotspot_window_sec=0.05,
        ),
        instances=[
            InstanceConfig(name="a", base_url="http://127.0.0.1:8000", api_key="EMPTY"),
            InstanceConfig(name="b", base_url="http://127.0.0.1:8001", api_key="EMPTY"),
        ],
    )
    router = PrefixRouter(cfg)
    payload = {
        "routing": {"route_strategy": "smart_hotspot", "prefix_key": "cooling_prefix"},
        "messages": [{"role": "user", "content": "question"}],
    }

    first = await router.decide(payload)
    hot = await router.decide(payload)
    await asyncio.sleep(0.07)
    cooled = await router.decide(payload)

    assert first.hotspot is False
    assert hot.hotspot is True
    assert cooled.hotspot is False
    assert cooled.hotspot_window_count == 1
    assert cooled.smart_hotspot_mode == "prefix_hash"


@pytest.mark.asyncio
async def test_smart_hotspot_cleanup_removes_idle_prefixes() -> None:
    router = SmartHotspotRouter(
        threshold=2,
        window_sec=0.01,
        cleanup_interval_sec=0.01,
        idle_ttl_sec=0.02,
    )
    await router.record("old_prefix")
    await asyncio.sleep(0.04)
    cleaned = await router.cleanup_expired()
    stats = await router.stats()

    assert cleaned == 1
    assert stats["tracked_prefixes"] == 0


def test_prefix_fallback_to_system_message(router: PrefixRouter) -> None:
    payload = {
        "messages": [
            {"role": "system", "content": "shared system prompt"},
            {"role": "user", "content": "question"},
        ]
    }
    prefix, source = router.extract_prefix_key(payload)
    assert prefix == "shared system prompt"
    assert source == "messages.system"
