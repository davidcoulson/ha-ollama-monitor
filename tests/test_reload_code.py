"""The reload_code action is wired in from the shared hot_reload helper."""

from __future__ import annotations

import sys

from pytest_homeassistant_custom_component.common import MockConfigEntry

from custom_components.ollama_monitor.const import DOMAIN
from homeassistant.config_entries import ConfigEntryState
from homeassistant.core import HomeAssistant


async def test_reload_code_leaves_the_entry_loaded(
    hass: HomeAssistant, init_integration: MockConfigEntry
) -> None:
    assert hass.services.has_service(DOMAIN, "reload_code")
    old = sys.modules[f"custom_components.{DOMAIN}"]

    await hass.services.async_call(DOMAIN, "reload_code", {}, blocking=True)
    await hass.async_block_till_done()

    assert init_integration.state is ConfigEntryState.LOADED
    assert sys.modules[f"custom_components.{DOMAIN}"] is not old
    assert hass.services.has_service(DOMAIN, "reload_code")
