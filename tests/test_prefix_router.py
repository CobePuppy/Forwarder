from __future__ import annotations

import pytest

from forwarder import ForwarderConfig, InstanceConfig, PrefixRouter, RoutingConfig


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
