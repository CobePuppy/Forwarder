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
