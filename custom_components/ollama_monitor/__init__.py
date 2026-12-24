"""Monitor an Ollama server from Home Assistant."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

from homeassistant import config_entries
from homeassistant.config_entries import ConfigEntry, ConfigEntryState
from homeassistant.const import CONF_URL, Platform
from homeassistant.core import Event, HomeAssistant, ServiceCall, callback
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import (
    config_validation as cv,
    device_registry as dr,
    issue_registry as ir,
)
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import async_get_platforms
from homeassistant.helpers.service import async_register_admin_service
from homeassistant.helpers.typing import ConfigType
from homeassistant.loader import (
    BASE_PRELOAD_PLATFORMS,
    DATA_CUSTOM_COMPONENTS,
    DATA_INTEGRATIONS,
    async_get_custom_components,
)

try:
    from homeassistant.helpers.translation import async_invalidate_translations
except ImportError:  # pragma: no cover - Home Assistant before 2026.11
    from homeassistant.helpers.translation import _async_get_translations_cache

    def async_invalidate_translations(
        hass: HomeAssistant, integrations: set[str]
    ) -> None:
        """Forget names read from translations, so the next use rereads the files."""
        data = _async_get_translations_cache(hass).cache_data
        for loaded in data.loaded.values():
            loaded.difference_update(integrations)
        for categories in data.cache.values():
            for components in categories.values():
                for domain in integrations:
                    components.pop(domain, None)


from .api import OllamaClient
from .const import CONF_CHECK_UPDATES, DEFAULT_CHECK_UPDATES, DOMAIN, ISSUE_UNREACHABLE
from .coordinator import (
    OllamaConfigEntry,
    OllamaCoordinator,
    OllamaRuntimeData,
    ReleaseCoordinator,
)
from .entity import model_identifier, server_device_info, server_identifier
from .services import async_setup_services

PLATFORMS: list[Platform] = [
    Platform.BINARY_SENSOR,
    Platform.BUTTON,
    Platform.EVENT,
    Platform.SENSOR,
    Platform.UPDATE,
]

CONFIG_SCHEMA = cv.config_entry_only_config_schema(DOMAIN)


def _import_code(package: str) -> None:
    """Import the new code in the import executor, not the event loop.

    After an unload HA still lists "<domain>.<platform>" as loaded, so it
    would import the new modules in the event loop (and warn about it);
    once they are in sys.modules its own import is a cache hit.
    """
    module = importlib.import_module(package)
    # The new module's list, plus what HA preloads with a package (diagnostics, ...).
    for name in (*module.PLATFORMS, *BASE_PRELOAD_PLATFORMS):
        if importlib.util.find_spec(f"{package}.{name}") is not None:
            importlib.import_module(f"{package}.{name}")


def _syntax_error() -> str | None:
    """Return the first .py file of the package that does not compile.

    Formatted "file line N: message".
    """
    root = Path(__file__).parent
    for path in sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts):
        try:
            compile(path.read_bytes(), str(path), "exec")
        except (SyntaxError, ValueError) as err:
            line = getattr(err, "lineno", None)
            return f"{path.relative_to(root)} line {line}: {getattr(err, 'msg', err)}"
    return None


def _forget_code(
    hass: HomeAssistant, package: str, domain: str
) -> list[tuple[dict[str, Any], str, object]]:
    """Drop a package's modules so the next setup imports them from disk again.

    Home Assistant keeps its own copy of each imported integration module
    (hass.data["components"], keyed "<domain>" and "<domain>.<platform>") next
    to sys.modules; both have to go. Returns what was dropped, for _restore_code.
    """
    dropped: list[tuple[dict[str, Any], str, object]] = []
    for cache, root in (
        (sys.modules, package),
        (hass.data.get("components", {}), domain),
        (hass.data.get("missing_platforms", {}), domain),
    ):
        names = [n for n in cache if n == root or n.startswith(root + ".")]
        dropped.extend((cache, name, cache.pop(name)) for name in names)
    importlib.invalidate_caches()  # a file added since the last import may not be found
    return dropped


def _restore_code(
    hass: HomeAssistant,
    package: str,
    domain: str,
    dropped: list[tuple[dict[str, Any], str, object]],
) -> None:
    """Swap the new modules out and the ones _forget_code dropped back in."""
    _forget_code(hass, package, domain)
    for cache, name, module in dropped:
        cache[name] = module
    # The import set custom_components.<domain> to the new package; `from
    # custom_components import <domain>` reads that attribute, not sys.modules.
    parent, _, child = package.rpartition(".")
    setattr(sys.modules[parent], child, sys.modules[package])


_RELOADING = f"{DOMAIN}_hot_reload_running"
_BLOCKED = f"{DOMAIN}_hot_reload_blocked"  # a rollback left new code running: restart


def _register_reload_code(hass: HomeAssistant) -> None:  # noqa: PLR0915
    """Dev: <domain>.reload_code loads the Python files from disk without a restart.

    A syntax error is found before anything is unloaded; an error while importing or
    setting up puts the previous code back (in memory only: a module imported lazily
    later loads the new file). The same code is in every integration with ha-hot-reload,
    which fires the same hot_reload event.
    """

    async def _async_setup_component() -> None:
        component = sys.modules[__name__]
        # Registers the integration's services again; False is how async_setup says it
        # failed.
        if (
            hasattr(component, "async_setup")
            and await component.async_setup(hass, {}) is False
        ):
            raise HomeAssistantError(f"{DOMAIN}'s async_setup returned False")

    async def _reload_code(call: ServiceCall) -> None:
        try:
            await _async_reload_once()
        except Exception as err:
            _fire(call, ok=False, error=str(err))
            raise
        _fire(call, ok=True)

    def _fire(call: ServiceCall, *, ok: bool, error: str | None = None) -> None:
        # This module as it is now: the new code after a reload, the old one after a
        # rollback.
        running = getattr(sys.modules.get(__name__), "_CODE_VERSION", _CODE_VERSION)
        # This handler's own module is the code that was running when the action was
        # called.
        data = {
            "domain": DOMAIN,
            "ok": ok,
            "version": running,
            "previous_version": _CODE_VERSION,
            "error": error,
        }
        hass.bus.async_fire("hot_reload", data, context=call.context)

    async def _async_reload_once() -> None:
        # A plain hass.data key, so it outlives the module swap: two overlapping reloads
        # would snapshot each other's half-imported code.
        if hass.data.get(_RELOADING):
            raise HomeAssistantError(f"{DOMAIN} is already reloading its code")
        if hass.data.get(_BLOCKED):
            raise HomeAssistantError(
                f"{DOMAIN}'s last rollback left the new code running; "
                "restart Home Assistant"
            )
        hass.data[_RELOADING] = True
        try:
            await _async_reload_code()
            # Only once every entry runs the new code, and with its handlers: a rollback
            # or a later entry's failure must leave the repair standing.
            new = sys.modules[__name__]
            new._clear_restart_repairs(hass)  # noqa: SLF001
            hass.data.setdefault(_DATA, {})["sweeping"] = True
            await new._async_clear_if_same_code(hass)  # noqa: SLF001
        finally:
            hass.data.pop(_RELOADING, None)
            hass.data.get(_DATA, {}).pop("sweeping", None)
        # A repair raised while reloading was left to this check, whatever runs now.
        if hass.data.get(_DATA, {}).pop("recheck", False):
            await sys.modules[__name__]._async_clear_if_same_code(hass)  # noqa: SLF001

    async def _async_reload_code() -> None:
        # Checked before anything is unloaded, so a typo costs nothing.
        if problem := await hass.async_add_executor_job(_syntax_error):
            raise HomeAssistantError(
                f"{DOMAIN} was not reloaded: {problem}. The running code is unchanged"
            )
        # Dropped so the next line scans the folder again.
        hass.data.pop(DATA_CUSTOM_COMPONENTS, None)
        integration = (await async_get_custom_components(hass)).get(DOMAIN)
        if integration is None:
            raise HomeAssistantError(
                f"{DOMAIN} was not reloaded: Home Assistant does not accept the "
                "files on disk; see the log. The running code is unchanged"
            )
        # Disabled and ignored entries are never set up, so they are not ours to reload.
        entries = hass.config_entries.async_entries(
            DOMAIN, include_ignore=False, include_disabled=False
        )
        unloaded: list[ConfigEntry[Any]] = []
        try:
            for entry in entries:
                # Kept from before the unload: a destroyed platform leaves Home
                # Assistant's list.
                platforms = [
                    p
                    for p in async_get_platforms(hass, DOMAIN)
                    if p.config_entry is entry
                ]
                if not await hass.config_entries.async_unload(entry.entry_id):
                    # Its platforms are torn down one by one and some may be gone
                    # already; only a restart makes that entry whole again.
                    raise HomeAssistantError(  # noqa: TRY301
                        f"{DOMAIN}: {entry.title} did not unload "
                        "and may be partly torn down"
                    )
                # Home Assistant swallows an entity's removal error and still reports
                # success.
                if any(p.entities for p in platforms):
                    hass.data[_BLOCKED] = (
                        True  # old entities live on: only a restart helps
                    )
                    raise HomeAssistantError(  # noqa: TRY301
                        f"{DOMAIN}: {entry.title} unloaded but left entities behind"
                    )
                unloaded.append(entry)
        except Exception as err:
            hass.data[_BLOCKED] = (
                True  # an entry may be partly torn down: only a restart helps
            )
            # The old code is still in place: bring back what this call already
            # unloaded.
            down = await _async_set_up(unloaded)
            note = f"; {down} did not set up again either" if down else ""
            raise HomeAssistantError(f"{err}{note}; restart Home Assistant") from err
        # In case async_unload_entry does not call _unload_entry_done.
        _stop_listening(hass)
        previous = _forget_code(hass, __name__, DOMAIN)
        # Home Assistant's record lists the files as at startup and caches entity
        # names: replaced in one step (others look it up meanwhile); a rollback
        # restores it.
        records = hass.data[DATA_INTEGRATIONS]
        previous.append((records, DOMAIN, records[DOMAIN]))
        records[DOMAIN] = integration
        async_invalidate_translations(hass, {DOMAIN})
        # Importing config_flow registers the new flow class; a rollback puts this one
        # back.
        old_flow = config_entries.HANDLERS.get(DOMAIN)
        try:
            await hass.async_add_import_executor_job(_import_code, __name__)
            await _async_setup_component()
            for entry in entries:
                # Looked up again: the entry may have been removed or set up meanwhile.
                current = hass.config_entries.async_get_entry(entry.entry_id)
                if current is not None and current.state is ConfigEntryState.NOT_LOADED:
                    await hass.config_entries.async_setup(entry.entry_id)
        except Exception as err:
            await _async_roll_back(previous, old_flow)
            raise HomeAssistantError(
                f"{DOMAIN}'s new code did not load ({err}), so the previous code is "
                f"running again. Fix it and call {DOMAIN}.reload_code again"
            ) from err
        entries = [
            e for e in entries if hass.config_entries.async_get_entry(e.entry_id)
        ]  # not removed
        # A setup error is the new code's fault; a retry (the device is offline) is not.
        if broken := [
            e.title for e in entries if e.state is ConfigEntryState.SETUP_ERROR
        ]:
            await _async_roll_back(previous, old_flow)
            raise HomeAssistantError(
                f"{DOMAIN}'s new code did not set up {broken}, so the previous code "
                "is running again; see the log"
            )
        if waiting := [
            e.title for e in entries if e.state is not ConfigEntryState.LOADED
        ]:
            raise HomeAssistantError(
                f"{DOMAIN} is not set up yet for {waiting}; see the log"
            )

    async def _async_set_up(entries: list[ConfigEntry[Any]]) -> list[str]:
        """Set each entry up, whatever happens to the others.

        Returns the titles that are down. Retrying (the device is offline) finishes by
        itself, so it does not count as down.
        """
        ok = (ConfigEntryState.LOADED, ConfigEntryState.SETUP_RETRY)
        down = []
        for entry in entries:
            with contextlib.suppress(Exception):  # the state below says what happened
                await hass.config_entries.async_setup(entry.entry_id)
            if entry.state not in ok:
                down.append(entry.title)
        return down

    async def _async_roll_back(  # noqa: PLR0912
        previous: list[tuple[dict[str, Any], str, object]],
        old_flow: type[config_entries.ConfigFlow] | None,
    ) -> None:
        """Put the code that ran before back and set the entries up on it."""
        # Listed again: an entry removed meanwhile is gone, one added meanwhile runs the
        # new code.
        entries = hass.config_entries.async_entries(
            DOMAIN, include_ignore=False, include_disabled=False
        )
        # A retrying entry is cancelled and reset by its unload, so it needs setting up
        # again.
        running = (ConfigEntryState.LOADED, ConfigEntryState.SETUP_RETRY)
        was_running = {e.entry_id for e in entries if e.state in running}
        unloaded: list[ConfigEntry[Any]] = []
        stuck: dict[str, str] = {}  # entry_id -> title: still running the new code
        cleanup_failed: set[str] = set()  # entry_ids whose platforms may outlive a swap
        for entry in entries:  # every entry, even after one that will not unload
            platforms = [
                p for p in async_get_platforms(hass, DOMAIN) if p.config_entry is entry
            ]
            if entry.state in (
                ConfigEntryState.SETUP_ERROR,
                ConfigEntryState.SETUP_RETRY,
            ):
                # Home Assistant never unloads a failed setup, but the new code may have
                # set some platforms up before it failed (a retry is reset the same
                # way): their entities would outlive the rollback.
                for platform in platforms:
                    try:
                        cleaned = await hass.config_entries.async_forward_entry_unload(
                            entry, platform.domain
                        )
                    except Exception:
                        cleaned = False
                    # Older Home Assistant reports a platform that never loaded (it
                    # still lists it) as a failed unload: that is a failure only when
                    # something of it lives on (entities, or a pending retry). Entities
                    # left after an apparent success count too: a removal error is
                    # swallowed.
                    live = platform.entities or getattr(
                        platform, "_async_cancel_retry_setup", None
                    )
                    if platform.entities or (not cleaned and live):
                        cleanup_failed.add(entry.entry_id)
            try:
                ok = await hass.config_entries.async_unload(entry.entry_id)
            except Exception:  # e.g. OperationNotAllowed for FAILED_UNLOAD
                ok = False
            if ok:
                unloaded.append(entry)
                # Home Assistant swallows an entity's removal error and still reports
                # success.
                if any(p.entities for p in platforms):
                    cleanup_failed.add(entry.entry_id)
            else:
                stuck[entry.entry_id] = entry.title
        for entry in entries:  # entities may outlive a swap
            if entry.entry_id in cleanup_failed:
                stuck[entry.entry_id] = entry.title
        if stuck:
            hass.data[_BLOCKED] = True  # a second call would swap modules under it
            # The new code is still partly running, so swapping modules under it is
            # unsafe. Keep it, and bring back the entries that had been running on it.
            down = await _async_set_up(
                [
                    e
                    for e in unloaded
                    if e.entry_id in was_running and e.entry_id not in stuck
                ]
            )
            note = f"; {down} did not set up again" if down else ""
            # The entry setups above ran the candidate's _register_reload_code: put a
            # guard in its place.
            async_register_admin_service(
                hass, DOMAIN, "reload_code", _refuse_after_stuck_rollback
            )
            raise HomeAssistantError(
                f"{DOMAIN}'s new code failed and {list(stuck.values())} did not "
                "unload, so the previous code was not put back and the new code is "
                f"still running{note}; restart Home Assistant"
            )
        _stop_listening(hass)  # the candidate's setups may have started their own
        _restore_code(hass, __name__, DOMAIN, previous)
        if old_flow is None:
            config_entries.HANDLERS.pop(DOMAIN, None)
        else:
            config_entries.HANDLERS[DOMAIN] = old_flow
        await _async_setup_component()
        # Retrying (the device is offline) finishes by itself; anything else needs a
        # restart.
        if failed := await _async_set_up(entries):
            raise HomeAssistantError(
                f"{DOMAIN}'s new code failed, and the previous code did not set up "
                f"{failed} again either; restart Home Assistant"
            )

    async def _refuse_after_stuck_rollback(call: ServiceCall) -> None:
        raise HomeAssistantError(
            f"{DOMAIN}'s last rollback left the new code running; "
            "restart Home Assistant"
        )

    async_register_admin_service(hass, DOMAIN, "reload_code", _reload_code)


_CODE_VERSION: str = json.loads((Path(__file__).parent / "manifest.json").read_text())[
    "version"
]
# Our own hass.data key, so the integration's stays untouched.
_DATA = f"{DOMAIN}_hot_reload"


def _requirements() -> list[Any] | None:
    """Return the manifest's requirements on disk; None when it cannot be read."""
    try:
        manifest = json.loads((Path(__file__).parent / "manifest.json").read_text())
        return list(manifest.get("requirements", []))
    except OSError, ValueError, AttributeError, TypeError:
        return None


def _code_signature() -> str | None:
    """Return the sha256 of the package's .py files and the manifest's requirements."""
    try:
        root = Path(__file__).parent
        digest = hashlib.sha256()
        for path in sorted(
            p for p in root.rglob("*.py") if "__pycache__" not in p.parts
        ):
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
        manifest = json.loads((root / "manifest.json").read_text())
        # New requirements are installed only when an integration first loads.
        digest.update(json.dumps(manifest.get("requirements", [])).encode())
    except OSError, ValueError, AttributeError:  # unreadable or malformed manifest
        return None
    return digest.hexdigest()


# The code this import is. Home Assistant imports integrations in an executor, so
# reading the files here does not block the event loop; reload_code imports a fresh
# copy, hashed again.
_RUNNING_CODE: str | None = _code_signature()
_REQUIREMENTS: list[Any] | None = _requirements()


def _clear_restart_repairs(
    hass: HomeAssistant,
    *,
    any_version: bool = False,
    among: set[tuple[str, str]] | None = None,
) -> None:
    """Drop Marketplace's "Restart required" repairs for this integration.

    Without ``any_version``, only the repair for the version that is running: a repair
    for an update downloaded after this code was imported still waits for a reload.
    With ``among``, only the repairs with those keys: the ones that existed when a
    check began.
    """
    # New requirements are installed only by a restart, so a repair for them stays.
    if hass.data.get(_DATA, {}).get("requirements") != _REQUIREMENTS:
        return
    for (domain, issue_id), issue in list(ir.async_get(hass).issues.items()):
        if (
            domain == "marketplace"
            and issue_id.startswith("restart_required_")
            and issue.issue_domain == DOMAIN
            and (among is None or (domain, issue_id) in among)
            and (
                any_version
                or issue_id.rsplit("/", 1)[-1].removeprefix("v") == _CODE_VERSION
            )
        ):
            ir.async_delete_issue(hass, domain, issue_id)


async def _async_clear_if_same_code(hass: HomeAssistant) -> None:
    """If the Python on disk is the code running, there is nothing to restart for."""
    reloaded = hass.data.get(_DATA, {}).get(
        "sweeping", False
    )  # reload_code's own check
    if hass.data.get(_RELOADING) and not reloaded:
        hass.data.setdefault(_DATA, {})["recheck"] = True  # checked once it is done
        return
    # A repair raised during the check is judged by its own check.
    seen = set(ir.async_get(hass).issues)

    def read() -> tuple[str | None, list[Any] | None]:
        return _code_signature(), _requirements()

    signature, requirements = await hass.async_add_executor_job(read)
    # A reload may have started meanwhile: it clears, or rolls back and keeps it.
    reloaded = hass.data.get(_DATA, {}).get("sweeping", False)
    if hass.data.get(_RELOADING) and not reloaded:
        hass.data.setdefault(_DATA, {})["recheck"] = True
        return
    # The requirements installed are the first ones this process saw, not the reloaded
    # code's.
    if (
        _RUNNING_CODE is None
        or signature != _RUNNING_CODE
        or requirements != hass.data.get(_DATA, {}).get("requirements")
    ):
        return
    _clear_restart_repairs(hass, any_version=True, among=seen)


async def _async_setup_entry_done(hass: HomeAssistant) -> None:
    """Clear Marketplace's restart repairs at the end of a successful entry setup."""
    data = hass.data.setdefault(_DATA, {})
    # Installed by this process: outlives a reload.
    data.setdefault("requirements", _REQUIREMENTS)
    if "unsub" not in data:  # one listener for the integration, however many entries

        async def _on_issue(event: Event[Any]) -> None:
            if (
                event.data.get("action") in ("create", "update")
                and event.data.get("domain") == "marketplace"
                and str(event.data.get("issue_id", "")).startswith("restart_required_")
            ):
                await _async_clear_if_same_code(hass)

        # Listen before the sweep below, so a repair raised in between is not missed.
        data["unsub"] = hass.bus.async_listen(
            ir.EVENT_REPAIRS_ISSUE_REGISTRY_UPDATED, _on_issue
        )
    if not hass.data.get(_RELOADING):  # a reload clears after the last entry is up
        _clear_restart_repairs(hass)
    await _async_clear_if_same_code(hass)


def _unload_entry_done(hass: HomeAssistant, entry: ConfigEntry[Any]) -> None:
    """Call after a successful unload: the last entry stops the listener."""
    if not any(
        e is not entry and e.state is ConfigEntryState.LOADED
        for e in hass.config_entries.async_entries(DOMAIN)
    ):
        _stop_listening(hass)


def _stop_listening(hass: HomeAssistant) -> None:
    if unsub := hass.data.get(_DATA, {}).pop("unsub", None):
        unsub()


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the integration's actions."""
    async_setup_services(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: OllamaConfigEntry) -> bool:
    """Set up Ollama Monitor from a config entry."""
    _register_reload_code(hass)
    client = OllamaClient(async_get_clientsession(hass), entry.data[CONF_URL])
    coordinator = OllamaCoordinator(hass, entry, client)
    release_coordinator = (
        ReleaseCoordinator(hass, entry)
        if entry.options.get(CONF_CHECK_UPDATES, DEFAULT_CHECK_UPDATES)
        else None
    )
    entry.runtime_data = OllamaRuntimeData(client, coordinator, release_coordinator)

    await coordinator.async_config_entry_first_refresh()
    if release_coordinator is not None:
        # GitHub being unreachable must not block monitoring the local server.
        entry.async_create_background_task(
            hass, release_coordinator.async_refresh(), f"{DOMAIN} release check"
        )

    dr.async_get(hass).async_get_or_create(
        config_entry_id=entry.entry_id, **server_device_info(entry)
    )
    async_sync_devices(hass, entry)
    entry.async_on_unload(
        coordinator.async_add_listener(lambda: async_sync_devices(hass, entry))
    )

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
    await _async_setup_entry_done(hass)
    return True


@callback
def async_sync_devices(hass: HomeAssistant, entry: OllamaConfigEntry) -> None:
    """Keep the server version current and remove devices of vanished models."""
    coordinator = entry.runtime_data.coordinator
    if not coordinator.last_update_success or coordinator.data is None:
        return
    registry = dr.async_get(hass)
    if (
        server := registry.async_get_device_by_identifier(
            server_identifier(entry), entry.entry_id
        )
    ) and server.sw_version != coordinator.data.version:
        registry.async_update_device(server.id, sw_version=coordinator.data.version)

    current = {model_identifier(entry, name) for name in coordinator.data.models}
    for child in dr.async_child_entries_for_config_entry(registry, entry.entry_id):
        if not child.identifiers & current:
            registry.async_remove_device(child.id)
    # Model devices of versions before 0.3 are full devices; current ones are
    # converted to child devices when their entities are added.
    server_id = server_identifier(entry)
    for device in dr.async_entries_for_config_entry(registry, entry.entry_id):
        if server_id in device.identifiers or device.identifiers & current:
            continue
        registry.async_update_device(device.id, remove_config_entry_id=entry.entry_id)


async def async_unload_entry(hass: HomeAssistant, entry: OllamaConfigEntry) -> bool:
    """Unload a config entry."""
    if ok := await hass.config_entries.async_unload_platforms(entry, PLATFORMS):
        _unload_entry_done(hass, entry)
    return ok


async def async_remove_entry(hass: HomeAssistant, entry: OllamaConfigEntry) -> None:
    """Remove the stored activity history of a deleted entry."""
    await OllamaCoordinator.async_remove_store_for(hass, entry.entry_id)
    ir.async_delete_issue(hass, DOMAIN, f"{ISSUE_UNREACHABLE}_{entry.entry_id}")


async def async_remove_config_entry_device(
    hass: HomeAssistant, entry: OllamaConfigEntry, device: dr.AnyDeviceEntry
) -> bool:
    """Allow deleting model devices that are no longer on the server."""
    if server_identifier(entry) in device.identifiers:
        return False
    # No model inventory while the entry is not loaded, so nothing can be removed.
    if entry.state is not ConfigEntryState.LOADED:
        return False
    data = entry.runtime_data.coordinator.data
    return not any(
        model_identifier(entry, name) in device.identifiers for name in data.models
    )
