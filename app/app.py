###########################
## application           ##
###########################

## This the app for a shiny application called Pythagoras
## It provides:
##    Creating sections for cards (i.e. a grouping structure)
##    Dynamically creating the card instances for a current section
##    Reactively connecting card outputs to subsequent card inputs
##    Invoking the shiny app either in Positron or in Python via the last lines 


import importlib
import json
import logging
import os
import re
import sys
import tempfile
import threading
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

# Ensure local modules and packages are resolved from the app directory.
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import cards  # noqa: F401
from card_catalogue import discover_cards, rebuild_catalogue
from cards import sys_bookmark
from faicons import icon_svg as icon
from jsonschema import validate
from module import Module
from reactive_timer import invalidate_later
from shiny import App, reactive, render, req, ui
from shiny.types import SilentException

log = logging.getLogger("pythagoras")
if not log.handlers:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S"
    ))
    log.addHandler(h)
log.propagate = False
log.setLevel(logging.DEBUG)


jslog = logging.getLogger("<Javascript>")
h = logging.StreamHandler(sys.stdout)
h.setFormatter(logging.Formatter(
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s", datefmt="%H:%M:%S"
))
jslog.addHandler(h)
jslog.propagate = False
jslog.setLevel(logging.DEBUG)
if Module.log_handler not in jslog.handlers:
    jslog.addHandler(Module.log_handler)

config = Module.config
CONFIG_PATH = ROOT / "default.pythagoras.json"
SCHEMA_PATH = ROOT / "pythagoras.schema.json"
CONFIG_WRITE_LOCK = threading.Lock()
SECTION_NAME_PATTERN = re.compile(r"^[A-Za-z0-9]+(?: [A-Za-z0-9]+)*$")
RESERVED_SECTION_NAMES = frozenset({"start"})
SECTION_ID_PREFIX = "section_"
TEST_SHOW_START_ENV = "PYTHAGORAS_TEST_SHOW_START"
TEST_CONFIG_PATH_ENV = "PYTHAGORAS_TEST_CONFIG_PATH"
START_SECTION_ID = "start"
SECTIONS_NAV_ID = "sections"
SETTINGS_QUERY_PARAMETER = "_pythagoras_settings"
UI_QUERY_PARAMETER = "_pythagoras_ui"


@dataclass
class CardNode:
    card: Module
    upstream: reactive.Value
    output: Callable[[], object]


def required_sections(order: Sequence[str], current: str) -> tuple[str, ...]:
    """Return the workflow prefix required to evaluate the current section."""
    return tuple(order[:order.index(current) + 1])


def wire_card_nodes(
    order: tuple[str, ...],
    nodes: dict[str, CardNode],
) -> None:
    """Connect card outputs to subsequent inputs without reading any data."""
    source = None
    for namespace in order:
        node = nodes.get(namespace)
        if node is None:
            continue
        node.upstream.set(None if source is None else source.output)
        source = node


def first_committed_data_name(order, nodes):
    """Read committed imports in live workflow order, never provisional names."""
    for namespace in order:
        node = nodes.get(namespace)
        if node is None or node.card.name != 'data_import':
            continue
        getter = getattr(node.card, 'committed_data_name', None)
        name = getter() if callable(getter) else None
        if name:
            return name
    return None


def update_card_activity(
    order: Sequence[str], current: str, nodes: dict[str, CardNode],
) -> None:
    """Resume the selected workflow prefix and suspend later sections."""
    active = set(required_sections(order, current))
    for node in nodes.values():
        if node.card.section in active:
            node.card.resume()
        else:
            node.card.suspend()


def configuration_from_card_state(
    base_config: Mapping[str, object],
    *,
    section_order: Sequence[str] | None = None,
    visited_sections: Sequence[str],
    section_orders: Mapping[str, Sequence[str]],
    card_modules: Mapping[str, str],
    card_states: Mapping[str, Mapping[str, object]] | None = None,
    show_start: bool | None = None,
) -> dict[str, object]:
    """Return a configuration containing the current non-empty section layout."""
    candidate = deepcopy(dict(base_config))
    visited = set(visited_sections)
    layout = candidate.get("layout")
    if not isinstance(layout, list):
        raise TypeError("Configuration layout must be a list")
    configured_groups = {}
    for group in layout:
        if not isinstance(group, dict):
            raise TypeError("Each configuration layout entry must be an object")
        configured_groups[group.get("section")] = group
    ordered_sections = (
        list(section_order)
        if section_order is not None
        else [group["section"] for group in layout]
    )
    saved_layout = []
    for section in ordered_sections:
        group = deepcopy(configured_groups.get(section, {
            "section": section,
            "cards": [],
        }))
        if section in visited:
            if section not in section_orders:
                raise ValueError(f"Card order is not ready for section {section!r}")
            group["cards"] = []
            for namespace in section_orders[section]:
                if namespace not in card_modules:
                    continue
                card_definition = {"module": card_modules[namespace]}
                state = (card_states or {}).get(namespace)
                if state is not None:
                    card_definition["state"] = deepcopy(dict(state))
                group["cards"].append(card_definition)
        cards_in_section = group.get("cards")
        if not isinstance(cards_in_section, list):
            raise TypeError(f"Cards for section {section!r} must be a list")
        if cards_in_section:
            saved_layout.append(group)
    if not saved_layout:
        raise ValueError("At least one non-empty section is required")
    candidate["layout"] = saved_layout
    if show_start is not None:
        if not isinstance(show_start, bool):
            raise TypeError("show_start must be a boolean")
        settings = candidate.get("settings")
        if not isinstance(settings, dict):
            raise TypeError("Configuration settings must be an object")
        settings["show_start"] = show_start
    return candidate


def configuration_from_section_state(
    base_config: Mapping[str, object],
    *,
    section_order: Sequence[str],
    section_definitions: Mapping[str, Mapping[str, object]],
    visited_sections: Sequence[str],
    section_orders: Mapping[str, Sequence[str]],
    card_modules: Mapping[str, str],
    card_states: Mapping[str, Mapping[str, object]] | None = None,
    show_start: bool,
    section_style: str | None = None,
    restore_last_active_section: bool | None = None,
) -> dict[str, object]:
    """Serialize live ID-keyed sections, including their current names."""
    candidate = deepcopy(dict(base_config))
    visited = set(visited_sections)
    saved_layout: list[dict[str, object]] = []
    for section_id in section_order:
        definition = section_definitions.get(section_id)
        if definition is None:
            raise ValueError(f"Unknown section ID {section_id!r}")
        group = deepcopy(dict(definition))
        name = group.get("section")
        if not isinstance(name, str) or not name:
            raise TypeError(f"Section {section_id!r} has no valid name")
        if section_id in visited:
            if section_id not in section_orders:
                raise ValueError(f"Card order is not ready for section {name!r}")
            group["cards"] = []
            for namespace in section_orders[section_id]:
                if namespace not in card_modules:
                    continue
                card_definition = {"module": card_modules[namespace]}
                state = (card_states or {}).get(namespace)
                if state is not None:
                    card_definition["state"] = deepcopy(dict(state))
                group["cards"].append(card_definition)
        cards_in_section = group.get("cards")
        if not isinstance(cards_in_section, list):
            raise TypeError(f"Cards for section {name!r} must be a list")
        if cards_in_section:
            saved_layout.append(group)
    if not saved_layout:
        raise ValueError("At least one non-empty section is required")
    if not isinstance(show_start, bool):
        raise TypeError("show_start must be a boolean")
    settings = candidate.get("settings")
    if not isinstance(settings, dict):
        raise TypeError("Configuration settings must be an object")
    if section_style is not None:
        if section_style not in {"tab", "accordion"}:
            raise ValueError("Unknown section style")
        settings["section_style"] = section_style
    if restore_last_active_section is not None:
        if not isinstance(restore_last_active_section, bool):
            raise TypeError("restore_last_active_section must be a boolean")
        settings["restore_last_active_section"] = restore_last_active_section
    settings["show_start"] = show_start
    candidate["layout"] = saved_layout
    return candidate


def validated_section_name(
    value: object,
    existing_sections: Sequence[str],
) -> str:
    """Return a canonical, schema-safe and unique section name."""
    if not isinstance(value, str):
        raise TypeError("Section name must be text")
    name = " ".join(value.split())
    if not name:
        raise ValueError("Section name is required")
    if not SECTION_NAME_PATTERN.fullmatch(name):
        raise ValueError("Use letters, numbers and single spaces only")
    if name.casefold() in RESERVED_SECTION_NAMES:
        raise ValueError(f"{name!r} is reserved")
    normalized = Module.section_normalise(name).casefold()
    for existing in existing_sections:
        if name.casefold() == existing.casefold():
            raise ValueError(f"Section {name!r} already exists")
        if Module.section_normalise(existing).casefold() == normalized:
            raise ValueError(
                f"Section {name!r} conflicts with existing section {existing!r}"
            )
    return name


def inserted_section_order(
    sections: Sequence[str],
    *,
    current: str,
    new: str,
    position: str,
) -> tuple[str, ...]:
    """Insert a section immediately before or after the current section."""
    order = list(sections)
    if current not in order:
        raise ValueError(f"Current section {current!r} does not exist")
    if position not in {"before", "after"}:
        raise ValueError("Section position must be 'before' or 'after'")
    index = order.index(current) + (position == "after")
    order.insert(index, new)
    return tuple(order)


def json_configuration(candidate: Mapping[str, object]) -> dict[str, object]:
    """Return a strict JSON round-trip of a configuration candidate."""
    encoded = json.dumps(candidate, ensure_ascii=False, allow_nan=False)
    decoded = json.loads(encoded)
    if not isinstance(decoded, dict):
        raise TypeError("A configuration must be a JSON object")
    return decoded


def write_validated_configuration(
    candidate: Mapping[str, object],
    *,
    config_path: Path = CONFIG_PATH,
    schema_path: Path = SCHEMA_PATH,
) -> None:
    """Validate and atomically persist a complete Pythagoras configuration."""
    config_path = Path(config_path)
    schema_path = Path(schema_path)
    temporary_path: Path | None = None
    with CONFIG_WRITE_LOCK:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        serializable = json_configuration(candidate)
        validate(instance=serializable, schema=schema)
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=config_path.parent,
                prefix=f".{config_path.name}.",
                suffix=".tmp",
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                json.dump(
                    serializable,
                    temporary,
                    indent=2,
                    ensure_ascii=False,
                    allow_nan=False,
                )
                temporary.write("\n")
                temporary.flush()
                os.fsync(temporary.fileno())
            if config_path.exists():
                temporary_path.chmod(config_path.stat().st_mode & 0o7777)
            os.replace(temporary_path, config_path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


def validate_configuration(candidate: Mapping[str, object]) -> None:
    """Validate a complete, strictly JSON-compatible configuration."""
    # jsonschema intentionally ignores Python value types below a schema node
    # with no further constraints.  Card state is deliberately opaque, so use
    # a strict JSON round-trip to reject sets, datetimes, NaN, infinity, etc.
    decoded = json_configuration(candidate)
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validate(instance=decoded, schema=schema)

#TODO Temporary - remove once all json files are translated
def _migrate_card_names(candidate: dict[str, object]) -> None:
    """Upgrade renamed card identities in an owned configuration copy."""
    for group in candidate.get("layout", []):
        for card in group.get("cards", []):
            if card.get("module") == "system_log":
                card["module"] = "sys_log"
                log.warning("Renamed configuration card system_log to sys_log")


def load_default_configuration() -> dict[str, object]:
    """Read and validate the default configuration afresh."""
    candidate = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not isinstance(candidate, dict):
        raise TypeError("The default configuration must be an object")
    validate_configuration(candidate)
    _migrate_card_names(candidate) #TODO Temporary - remove once all json files are translated
    return candidate


def data_import_state(
    candidate: Mapping[str, object],
) -> Mapping[str, object] | None:
    """Return the first saved data-import state in a configuration."""
    for group in candidate.get("layout", []):
        if not isinstance(group, Mapping):
            continue
        for card in group.get("cards", []):
            if not isinstance(card, Mapping):
                continue
            if card.get("module") != "data_import":
                continue
            state = card.get("state")
            return state if isinstance(state, Mapping) else None
    return None


def restore_configuration(
    base: Mapping[str, object],
    saved: Mapping[str, object],
) -> dict[str, object]:
    """Migrate a validated bookmark and fill newly introduced defaults."""
    candidate = deepcopy(dict(saved))
    _migrate_card_names(candidate)
    defaults = base.get("settings", {})
    settings = candidate.setdefault("settings", {})
    if not isinstance(settings, dict) or not isinstance(defaults, Mapping):
        raise TypeError("Configuration settings must be an object")
    for name, value in defaults.items():
        if name not in settings:
            settings[name] = deepcopy(value)
            log.warning(
                "Bookmark has no value for new application setting %s; "
                "using its default",
                name,
            )
    if candidate.get("version") != 2:
        log.warning(
            "Loading configuration version %r as version 2",
            candidate.get("version"),
        )
    candidate["version"] = 2
    active_section = candidate.get("active_section")
    section_names = {
        group.get("section")
        for group in candidate.get("layout", [])
        if isinstance(group, Mapping)
    }
    if active_section is not None and active_section not in section_names:
        log.warning(
            "Bookmark active section %r is no longer present; using the first section",
            active_section,
        )
        candidate.pop("active_section", None)
    if (
        not settings.get("restore_last_active_section", False)
        or "active_section" not in candidate
    ):
        candidate["active_section"] = candidate["layout"][0]["section"]
    if "_runtime_mode" in base:
        candidate["_runtime_mode"] = base["_runtime_mode"]
    return candidate


def restore_data_import_only(
    base: Mapping[str, object],
    saved: Mapping[str, object],
) -> dict[str, object]:
    """Backward-compatible name for the complete version-2 restore."""
    return restore_configuration(base, saved)


def configuration_ui_shell(candidate: Mapping[str, object]) -> dict[str, object]:
    """Return the state-free portion needed to construct the initial page."""
    shell = {
        "version": 2,
        "settings": deepcopy(dict(candidate.get("settings", {}))),
        "layout": [],
    }
    active_section = candidate.get("active_section")
    if isinstance(active_section, str):
        shell["active_section"] = active_section
    for group in candidate.get("layout", []):
        shell["layout"].append({
            "section": group["section"],
            "cards": [
                {"module": card["module"]}
                for card in group.get("cards", [])
            ],
        })
    return shell


def configuration_write_path() -> Path:
    """Return the real config path, or an isolated path in Shiny test mode."""
    if os.environ.get("SHINY_TESTMODE") == "1":
        override = os.environ.get(TEST_CONFIG_PATH_ENV)
        if override:
            return Path(override)
    return CONFIG_PATH

def welcome():
    """Read and safely embed the body of the generated welcome document."""
    html_file = Path("www/markdown/welcome.html")
    if html_file.exists():
        try:
            text = html_file.read_text(encoding="utf-8")
            return ui.HTML(text)
        except Exception:  # noqa: BLE001
            log.error(f"Error reading {html_file} file")
            return ""
    else:
        log.error(f"File {html_file} not found")
        return ""


def show_start_enabled(configuration: Mapping[str, object] | None = None) -> bool:
    """Return the configured Start-page state, with a test-only override."""
    configuration = configuration or config
    configured = bool(
        configuration.get("settings", {}).get("show_start", False)
    )
    if os.environ.get("SHINY_TESTMODE") != "1":
        return configured
    override = os.environ.get(TEST_SHOW_START_ENV)
    if override is None:
        return configured
    normalized = override.strip().casefold()
    if normalized in {"true", "1", "yes"}:
        return True
    if normalized in {"false", "0", "no"}:
        return False
    raise ValueError(
        f"{TEST_SHOW_START_ENV} must be true or false, not {override!r}"
    )


def sections() -> list[str]:
    """
    return a list of section names
    """
    return [section["section"] for section in config["layout"]
]


def configured_section_id(index: int) -> str:
    """Return the stable per-session ID for a configured section."""
    return f"{SECTION_ID_PREFIX}{index}"


def section_contents(section_id: str, name: str, *, empty: bool):
    """Create a section's empty-state region and sortable card container."""
    return ui.TagList(
        ui.div(
            ui.tags.p("This section has no cards."),
            ui.tags.button(
                "Add a card",
                type="button",
                class_="btn btn-primary btn-sm section-add-card",
                data_section_id=section_id,
            ),
            ui.tags.span(
                " or delete the section using its title control.",
                class_="text-muted ms-2",
            ),
            id=f"{section_id}-empty-state",
            class_="section-empty-state text-center py-4",
            hidden=None if empty else True,
            data_section_id=section_id,
        ),
        ui.div(
            id=f"{section_id}-cards-container",
            class_="cards-grid",
            data_section_id=section_id,
        ),
    )


def section_panel(
    section_id: str,
    name: str,
    *,
    group_style: str,
    empty: bool = False,
):
    """Create a tab or accordion panel for one section."""
    contents = section_contents(section_id, name, empty=empty)
    if group_style == "tab":
        return ui.nav_panel(name, contents, value=section_id)
    if group_style == "accordion":
        return ui.accordion_panel(name, contents, value=section_id)
    raise ValueError(f"Unsupported section style {group_style!r}")


def start_panel(*, group_style: str = "tab"):
    """Create the optional Start panel using the configured section style."""
    panel = {"tab": ui.nav_panel, "accordion": ui.accordion_panel}[group_style]
    return panel(
        "Welcome",
        ui.div(
            welcome(),
            id="Start-cards-container",
            class_="",
        ),
        value=START_SECTION_ID,
    )


def create_sections(configuration: Mapping[str, object] | None = None):
    configuration = configuration or config
    group_style = configuration.get("settings", {}).get("section_style")
    panels = []
    if group_style == "tab":
        if show_start_enabled(configuration):
            panels.append(start_panel())
        for index, group in enumerate(configuration["layout"]):
            panels.append(section_panel(
                configured_section_id(index),
                group["section"],
                group_style=group_style,
                empty=not group["cards"],
            ))
    elif group_style == "accordion":
        panels.append(
            ui.nav_panel(
                "",
                ui.accordion(
                    *([start_panel(group_style=group_style)]
                      if show_start_enabled(configuration) else []),
                    *[
                        section_panel(
                            configured_section_id(index),
                            group["section"],
                            group_style=group_style,
                            empty=not group["cards"],
                        )
                        for index, group in enumerate(configuration["layout"])
                    ],
                    multiple=False,
                    id="Accordion",
                    open=[
                        configured_section_id(index)
                        for index, group in enumerate(configuration["layout"])
                        if group["section"] == configuration.get("active_section")
                    ] or None,
                ),
                value=SECTIONS_NAV_ID,
            )
        )
    return panels


def configuration_for_ui_request(request) -> dict[str, object]:
    """Resolve system settings before constructing session navigation UI."""
    try:
        candidate = load_default_configuration()
        forced_mode = None
        if os.environ.get("SHINY_TESTMODE") == "1":
            forced_mode = os.environ.get("PYTHAGORAS_TEST_RUNTIME_MODE")
        local_request = (
            forced_mode == "local"
            or (
                forced_mode is None
                and not Module.IS_SHINYLIVE
                and request.url.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
        candidate["_runtime_mode"] = (
            "local" if local_request else ("shinylive" if Module.IS_SHINYLIVE else "server")
        )
        encoded_ui = request.query_params.get(UI_QUERY_PARAMETER)
        if encoded_ui:
            saved_ui = json.loads(encoded_ui)
            if not isinstance(saved_ui, dict):
                raise TypeError("Bookmark UI configuration must be an object")
            validate_configuration(saved_ui)
            return restore_configuration(candidate, saved_ui)
        encoded_settings = request.query_params.get(SETTINGS_QUERY_PARAMETER)
        if encoded_settings:
            settings = json.loads(encoded_settings)
            if not isinstance(settings, dict):
                raise TypeError("System settings must be an object")
            candidate["settings"] = settings
            validate_configuration(candidate)
            return candidate
        if local_request:
            saved = sys_bookmark.latest_local_bookmark(validator=validate_configuration)
            if isinstance(saved, Mapping):
                candidate = restore_configuration(candidate, saved)
    except Exception:
        log.exception("Could not apply bookmarked settings to the initial UI")
        return deepcopy(config)
    return candidate


def application_ui(configuration: Mapping[str, object]):
    """Build the page using the resolved per-request system settings."""
    settings_json = json.dumps(configuration.get("settings", {}))
    ui_configuration_json = json.dumps(configuration_ui_shell(configuration))
    selected_section = next(
        (
            configured_section_id(index)
            for index, group in enumerate(configuration.get("layout", []))
            if group.get("section") == configuration.get("active_section")
        ),
        None,
    )
    navbar_selected = (
        SECTIONS_NAV_ID
        if configuration.get("settings", {}).get("section_style") == "accordion"
        else selected_section
    )
    return ui.page_fillable(
        ui.head_content(
            ui.tags.meta(
                name="pythagoras-settings",
                content=settings_json,
            ),
            ui.tags.meta(
                name="pythagoras-ui-configuration",
                content=ui_configuration_json,
            ),
            ui.tags.meta(
                name="pythagoras-runtime-mode",
                content=str(configuration.get("_runtime_mode", "server")),
            ),
            ui.tags.link(rel="icon", type="image/x-icon", href="favicon.ico"),
            [ui.include_js(script, method="inline") for script in dict.fromkeys(Module.script_list)],
            [ui.include_css(css, method="inline") for css in dict.fromkeys(Module.css_list)],
            [ui.tags.script(type="module", src=script) for script in dict.fromkeys(Module.mjs_list)],
        ),
        ui.busy_indicators.options(spinner_type="bars2"),
        ui.busy_indicators.use(),
        ui.page_navbar(
            *create_sections(configuration),
            ui.nav_spacer(),
            ui.nav_control(ui.input_action_button(
                id="ApplicationGuide", label=None, icon=icon("eye"),
                class_="btn rounded-pill btn-sm",
                style="border: 0px; box-shadow: none; display: block;",
                aria_label="Take a guided tour of the application",
            )),
            ui.nav_control(ui.input_action_button(
                id="ManageCardSection", label=None, icon=icon("wrench", title="Manage card or section", a11y="sem"),
                class_="btn rounded-pill btn-sm fa-xl",
                style="border: 0px; box-shadow: none; display: block;",
            )),
            ui.nav_control(ui.input_action_button(
                id="SaveConfiguration", label=None, icon=icon("bookmark", title="Manage bookmarks", a11y="sem"),
                class_="btn rounded-pill btn-sm fa-xl",
                style="border: 0px; box-shadow: none; display: block;",
            )),
            ui.nav_control(ui.input_action_button(
                id="AppInfo", label=None, icon=icon("circle-info", title="About Pythagoras", a11y="sem"),
                class_="btn rounded-pill btn-sm fa-xl",
                style="border: 0px; box-shadow: none; display: block;",
            )),
            ui.nav_control(ui.input_action_button(
                id="FullScreen", label=None, icon=icon("expand", title="Toggle full screen", a11y="sem"),
                class_="btn rounded-pill btn-sm fa-xl",
                style="border: 0px; box-shadow: none; display: block;",
            )),
            ui.nav_control(ui.input_action_button(
                id="Quit", label=None, icon=icon("stop", title="Quit session", a11y="sem"),
                class_="btn rounded-pill btn-sm fa-xl",
                style="border: 0px; box-shadow: none; display: block;",
            )),
            id="Navbar",
            selected=navbar_selected,
            title=ui.tooltip(
                ui.TagList(
                    ui.tags.img(src="favicon.ico", style="height:2em; margin-right:0.5em;"),
                    ui.span("Pythagoras", class_="text-primary"),
                ),
                '"All is number."',
                placement="bottom",
            ),
            fillable=False,
        ),
    )

def application():
    """
    Create a shiny app.
    This involves creating UI (app_ui) and SERVER (server) functions and
    passing these to shiny.app.
    """
    app_ui = lambda request: application_ui(
        configuration_for_ui_request(request)
    )

    # main server function for the app
    def server(input, output, session):
        CatalogueRevision = reactive.Value(0)
        CatalogueMessage = reactive.Value('')
        Module.ModSession = session
        ActiveConfiguration = reactive.Value(None)
        card_nodes: dict[str, CardNode] = {}
        section_definitions = {
            configured_section_id(index): deepcopy(group)
            for index, group in enumerate(config.get("layout", []))
        }
        SectionOrder = reactive.value(tuple(section_definitions))
        SectionsVisited = reactive.value(())
        TopologyVersion = reactive.value(0)
        ShowStart = reactive.value(show_start_enabled())
        PendingSectionStyle = reactive.value(
            str(config.get("settings", {}).get("section_style", "tab"))
        )
        RestoreLastActiveSection = reactive.value(False)
        next_section_number = len(section_definitions)

        def apply_configuration_layout(candidate: Mapping[str, object]) -> None:
            """Make the live section model match the page built for a bookmark."""
            nonlocal next_section_number
            section_definitions.clear()
            section_definitions.update({
                configured_section_id(index): deepcopy(group)
                for index, group in enumerate(candidate.get("layout", []))
            })
            RestoreLastActiveSection.set(
                bool(candidate.get("settings", {}).get("restore_last_active_section", False))
            )
            SectionOrder.set(tuple(section_definitions))
            SectionsVisited.set(())
            next_section_number = len(section_definitions)

        def section_name(section_id: str) -> str:
            return section_definitions[section_id]["section"]

        def new_section_id() -> str:
            nonlocal next_section_number
            while True:
                candidate = configured_section_id(next_section_number)
                next_section_number += 1
                if candidate not in section_definitions:
                    return candidate

        def bump_topology():
            with reactive.isolate():
                version = TopologyVersion.get()
            TopologyVersion.set(version + 1)

        def ordered_visited(values: Sequence[str]) -> tuple[str, ...]:
            visited = set(values)
            with reactive.isolate():
                order = SectionOrder.get()
            return tuple(section for section in order if section in visited)

        def unregister_card(namespace: str):
            card_nodes.pop(namespace, None)
            bump_topology()

        def active_settings() -> Mapping[str, object]:
            active = ActiveConfiguration()
            req(isinstance(active, Mapping))
            settings = active.get("settings")
            req(isinstance(settings, Mapping))
            return settings

        def section_style() -> str:
            value = active_settings().get("section_style")
            req(value in {"tab", "accordion"})
            return str(value)

        @reactive.effect
        def initialise_configuration():
            """Resolve the startup bookmark before any analysis card is built."""
            startup_value = input.BookmarkStartup()
            req(isinstance(startup_value, Mapping))
            req(startup_value.get("ready") is True)
            mode = Module.runtime_mode(session)
            selected = None
            try:
                base_configuration = load_default_configuration()
                if startup_value.get("source") == "staged":
                    selected = startup_value.get("configuration")
                elif mode == "local":
                    selected = sys_bookmark.latest_local_bookmark(validator=validate_configuration)
                elif startup_value.get("source") == "indexeddb":
                    selected = startup_value.get("configuration")
                if selected is not None:
                    if not isinstance(selected, Mapping):
                        raise TypeError("The saved configuration is not an object")
                    # Shiny represents browser arrays as tuples when a custom input value reaches Python.
                    # Round-trip through JSON to recover the list-based configuration representation.
                    selected = json.loads(json.dumps(selected))
                    validate_configuration(selected)
                    restored = restore_configuration(base_configuration, selected)
                    apply_configuration_layout(restored)
                    ShowStart.set(show_start_enabled(restored))
                    PendingSectionStyle.set(str(restored["settings"].get("section_style", "tab")))
                    ActiveConfiguration.set(restored)
                    log.info("🔖 Restored version-2 bookmark configuration")
                    return
            except Exception as error:
                log.exception("Could not restore the startup bookmark")
                ui.notification_show(
                    f"The saved bookmark could not be restored: {error}",
                    type="warning",
                    duration=None,
                )
            try:
                fallback = load_default_configuration()
            except Exception:
                log.exception("Could not reread the default configuration")
                fallback = deepcopy(config)
            ShowStart.set(show_start_enabled(fallback))
            PendingSectionStyle.set(str(fallback.get("settings", {}).get("section_style", "tab")))
            apply_configuration_layout(fallback)
            ActiveConfiguration.set(fallback)

        @reactive.effect
        async def startup():
            if ShowStart():
                await session.send_custom_message("animate", {"id" : session.ns("GuideButton"), "animation" : "bounce", "delay" : 500})

        @reactive.calc
        def currentSection():
            """
            Uses the group_style to determine how to assess the current group name.
            The name is tested in case it is not a valid group name (i.e. a nav_bar button)
            """
            style = section_style()
            if style == "tab":
                current = input.Navbar()
            else:
                current = input.Accordion()
                req(current)
                req(len(current) == 1)
                current = current[0]
            valid = SectionOrder()
            #Check that the current tab-item is not a button etc
            req(current in valid)
            log.debug("🔀 Section switched to %r (%s) using %s style", section_name(current), current, style)
            return current

        def create_card(
            name: str,
            state: Mapping[str, object] | None = None,
        ):
            module_name = f"cards.{name}"
            settings = active_settings()
            previous_limit = Module.MaxInstances
            try:
                Module.MaxInstances = int(settings["max_dupl_cards"])
                module = importlib.import_module(module_name)
                if not hasattr(module, "instance"):
                    raise AttributeError(f"{module_name} does not define instance()")
                module = module.instance()
                if module.update_card_catalogue():
                    with reactive.isolate():
                        CatalogueRevision.set(CatalogueRevision() + 1)
                module.max_height = str(settings["max_card_height"])
                module._reuse_cards = bool(settings["reuse_cards"])
                restore = getattr(module, "restore_configuration_state", None)
                if state is not None and callable(restore):
                    restore(state)
                module.log.info(msg=f"✅ Card instantiated ({module.namespace})")
                return module
            except Exception:
                log.exception(f"⚠️ Failed to instantiate card {module_name}")
                return None
            finally:
                Module.MaxInstances = previous_limit

        @reactive.effect
        def create_section_cards():
            """Instantiate the entire required prefix, including hidden sections."""
            active_configuration = ActiveConfiguration()
            req(isinstance(active_configuration, Mapping))
            for current in required_sections(SectionOrder(), currentSection()):
                if current in SectionsVisited.get():
                    continue
                model_group = section_definitions.get(current)
                req(model_group is not None)
                for card in model_group["cards"]:
                    state = card.get("state")
                    if card["module"] == "data_import":
                        state = data_import_state(active_configuration)
                    instance = create_card( card["module"], state=state )
                    if instance is None:
                        # Never silently bypass a failed upstream transformation.
                        raise RuntimeError(
                            f"Cannot evaluate workflow: failed to create {card['module']}"
                        )
                    ui.insert_ui(ui = instance.call_ui(), selector = f"#{current}-cards-container", where = "beforeEnd")
                    upstream = reactive.Value(None)
                    card_output = instance.call_server(
                        input,
                        output,
                        session,
                        upstream=upstream,
                        on_remove=unregister_card,
                    )
                    card_nodes[instance.namespace] = CardNode(
                        card=instance,
                        upstream=upstream,
                        output=card_output,
                    )
                    instance.resume()
                    card_id = instance.ns("Card")
                    instance.section = current
                    async def after_flush(card_id=card_id):
                        await session.send_custom_message("init_card", {"id": card_id})
                    session.on_flushed(after_flush, once=True)
                async def after_flush2(current=current):
                    container = f"{current}-cards-container"
                    imp_id = f"{current}_CardOrder"
                    await session.send_custom_message("MakeSortable", {"id": container, "input_id": imp_id})
                session.on_flushed(after_flush2, once=True)
                visited = (*SectionsVisited.get(), current)
                SectionsVisited.set(ordered_visited(visited))


        @reactive.calc
        def available_cards():
            """
            Return {module_id: file_path}; display labels come from the catalogue.
            Assumes each card file defines instance().
            This is not filesystem-reactive but instead uses invalidation to pick up file changes (eventually)
            """
            cardDict = discover_cards(Module.ROOT)
            # re-evaluate every hour
            invalidate_later(3600)
            return cardDict
        
        ModalSection = reactive.Value(None)

        def add_item_modal(
            cardDict: dict[str, Path],
            *,
            current_name: str,
            show_start: bool,
            selected_section_style: str,
            restore_last_active_section: bool,
            selected="card",
        ):
            """Build the card and section management modal."""
            action_labels = json.dumps({
                "card": "Add card",
                "section": "Add section",
                "rename": "Rename section",
            })
            return ui.modal(
                ui.div(
                    ui.span("The current section: "),
                    ui.tags.strong(current_name),
                    class_="current-section-context mb-3",
                ),
                ui.input_checkbox(
                    id="ShowStartSection",
                    label='Show "Start" section',
                    value=show_start,
                ),
                ui.input_checkbox(
                    id="RestoreLastActiveSection",
                    label="Restore last active section",
                    value=restore_last_active_section,
                ),
                ui.help_text("When disabled, bookmarks open the first workflow section, skipping Start."),
                ui.input_radio_buttons(
                    id="SectionStyleSetting",
                    label="Section style (applies after save & restart)",
                    choices={"tab": "Tab", "accordion": "Accordion"},
                    selected=selected_section_style,
                    inline=True,
                ),
                ui.navset_tab(
                    ui.nav_panel(
                        "New card",
                        ui.input_selectize(
                            id="CardPicker_selected",
                            label="Search cards by name, module or description",
                            width="100%",
                            choices=Module.card_catalogue.choices(cardDict),
                            options={"placeholder": "Type to search cards…", "maxOptions": 1000},
                            selected=(
                                next(iter(cardDict.keys())) if cardDict else None
                            ),
                        ),
                        ui.output_ui('CardPicker_details'),
                        ui.input_action_button('RebuildCardCatalogue', label='Rebuild card catalogue',
                                               class_='btn btn-outline-secondary btn-sm', disabled=Module.IS_SHINYLIVE),
                        ui.output_text('CardCatalogueStatus'),
                        ui.help_text('Catalogue rebuilding is available in the native app. Browser sessions use bundled descriptions and update them as cards are opened.') if Module.IS_SHINYLIVE else None,
                        ui.tags.style("#CardPicker_selected + .selectize-control .option {white-space:normal;padding:9px;} #CardPicker_selected + .selectize-control .item {max-width:100%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;} .card-picker-details {min-height:110px;padding:12px;margin-bottom:12px;border:1px solid var(--bs-border-color,#ddd);border-radius:6px;}"),
                        value="card",
                    ),
                    ui.nav_panel(
                        "New section",
                        ui.input_text(
                            id="NewSectionName",
                            label="Section name",
                            placeholder="For example: Modelling",
                        ),
                        ui.input_radio_buttons(
                            id="SectionPosition",
                            label="Position relative to the current section",
                            choices={"before": "Before", "after": "After"},
                            selected="after",
                            inline=True,
                        ),
                        ui.p(
                            "Section names may contain letters, numbers and spaces.",
                            class_="form-text",
                        ),
                        value="section",
                    ),
                    ui.nav_panel(
                        "Rename section",
                        ui.input_text(
                            id="RenameSectionName",
                            label="New section name",
                            value=current_name,
                        ),
                        ui.p(
                            "Only the displayed name changes; cards and their "
                            "reactive connections remain in place.",
                            class_="form-text",
                        ),
                        value="rename",
                    ),
                    id="AddItemType",
                    selected=selected,
                ),
                title="Manage cards and sections",
                size="xl",
                footer=ui.div(
                    ui.input_action_button(
                        id = "CardPicker_cancel", 
                        label = "Cancel", 
                        class_ = "btn btn-secondary"),
                    ui.input_action_button(
                        id = "CardPicker_ok", 
                        label = {
                            "card": "Add card",
                            "section": "Add section",
                            "rename": "Rename section",
                        }.get(selected, "Continue"),
                        class_ = "btn btn-primary ms-2",
                        data_action_labels=action_labels,
                    ),
                    class_ = "d-flex justify-content-end"
                ),
                easy_close=True
            )

        @output
        @render.ui
        def CardPicker_details():
            CatalogueRevision()
            name = input.CardPicker_selected()
            req(name in available_cards())
            entry = Module.card_catalogue.entry(name)
            def flag(value):
                return 'Unknown' if value is None else ('Yes' if value else 'No')
            return ui.div(
                ui.h5(entry['long_name'] or name), ui.code(name),
                ui.p(entry['description'] or 'No description recorded yet. The module name is shown until this card is opened or the catalogue is rebuilt.'),
                ui.div(f"Changes data: {flag(entry['mutable'])} · Pipeline-compatible: {flag(entry['pipeline_compatible'])}", class_='text-muted'),
                class_='card-picker-details',
            )

        @reactive.extended_task
        async def RebuildCatalogue():
            return await rebuild_catalogue(Module.card_catalogue)

        @reactive.effect
        @reactive.event(input.RebuildCardCatalogue)
        def start_catalogue_rebuild():
            if Module.IS_SHINYLIVE:
                ui.notification_show('Rebuild the catalogue in the native app.', type='message')
                return
            if RebuildCatalogue.status() != 'running':
                CatalogueMessage.set('')
                RebuildCatalogue.invoke()

        @reactive.effect
        def catalogue_rebuilt():
            try:
                result = RebuildCatalogue.result()
            except SilentException:
                raise
            except Exception as error:  # noqa: BLE001
                CatalogueMessage.set(f'Catalogue rebuild failed: {error}')
                return
            with reactive.isolate():
                CatalogueRevision.set(CatalogueRevision() + 1)
                try:
                    selected = input.CardPicker_selected()
                except SilentException:
                    selected = None
            ui.update_selectize('CardPicker_selected', choices=Module.card_catalogue.choices(available_cards()), selected=selected)
            message = f"Updated descriptions for {result['updated']} cards."
            if result['errors']:
                message += ' Could not inspect: ' + ', '.join(sorted(result['errors'])) + '. Existing descriptions or filenames are retained.'
            if result['write_error']:
                message += ' Descriptions are available for this run, but could not be saved to disk.'
            CatalogueMessage.set(message)

        @output
        @render.text
        def CardCatalogueStatus():
            return 'Rebuilding card catalogue…' if RebuildCatalogue.status() == 'running' else CatalogueMessage()

        session.on_ended(RebuildCatalogue.cancel)

        def show_add_modal(*, section: str, selected="card"):
            ModalSection.set(section)
            ui.modal_show(add_item_modal(
                available_cards(),
                current_name=section_name(section),
                show_start=ShowStart(),
                selected_section_style=PendingSectionStyle(),
                restore_last_active_section=RestoreLastActiveSection(),
                selected=selected,
            ))

        @reactive.effect
        @reactive.event(input.ManageCardSection)
        def showPicker():
            """Open the combined creation modal at its card tab."""
            if section_style() == "tab":
                if input.Navbar() == START_SECTION_ID:
                    section = SectionOrder()[0]
                else:
                    section = currentSection()
            else:
                if START_SECTION_ID in (input.Accordion() or []):
                    section = SectionOrder()[0]
                else:
                    section = currentSection()
            show_add_modal(section=section, selected="card")

        @reactive.effect
        @reactive.event(input.ShowStartSection)
        def update_start_section():
            """Immediately add or remove the session's optional Start panel."""
            desired = bool(input.ShowStartSection())
            if desired == ShowStart():
                return
            group_style = section_style()
            if group_style == "accordion":
                if desired:
                    ui.insert_accordion_panel(
                        id="Accordion",
                        panel=start_panel(group_style=group_style),
                        target=SectionOrder()[0],
                        position="before",
                    )
                else:
                    if START_SECTION_ID in (input.Accordion() or []):
                        ui.update_accordion(id="Accordion", show=SectionOrder()[0])
                    ui.remove_accordion_panel(id="Accordion", target=START_SECTION_ID)
                ShowStart.set(desired)
                return
            sections_target = (
                SectionOrder()[0]
                if group_style == "tab"
                else SECTIONS_NAV_ID
            )
            if desired:
                ui.insert_nav_panel(
                    id="Navbar",
                    nav_panel=start_panel(),
                    target=sections_target,
                    position="before",
                    select=False,
                )
            else:
                if input.Navbar() == START_SECTION_ID:
                    ui.update_navset(id="Navbar", selected=sections_target)
                ui.remove_nav_panel(id="Navbar", target=START_SECTION_ID)
            ShowStart.set(desired)

        @reactive.effect
        @reactive.event(input.RestoreLastActiveSection)
        def remember_restore_last_active_section():
            RestoreLastActiveSection.set(input.RestoreLastActiveSection())

        @reactive.effect
        @reactive.event(input.SectionStyleSetting)
        def remember_section_style():
            """Retain the requested style for the next saved configuration."""
            requested = input.SectionStyleSetting()
            if requested in {"tab", "accordion"}:
                PendingSectionStyle.set(requested)

        @reactive.effect
        @reactive.event(input.AddCardToSection)
        def showPickerForSection():
            """Open card creation from an empty section's invitation."""
            payload = input.AddCardToSection()
            section = payload.get("section") if isinstance(payload, dict) else None
            if section not in SectionOrder():
                return
            show_add_modal(section=section, selected="card")


        @reactive.effect
        @reactive.event(input.CardPicker_cancel)
        async def _cancel_picker():
            ui.modal_remove()

        @reactive.effect
        @reactive.event(input.CardPicker_ok)
        async def _confirm_picker():
            """Create the selected card or section after validation."""
            mode = input.AddItemType()
            reference = ModalSection()
            if reference not in SectionOrder():
                ui.notification_show("The reference section no longer exists.", type="error")
                return
            if mode == "section":
                try:
                    name = validated_section_name(
                        input.NewSectionName(),
                        [section_name(value) for value in SectionOrder()],
                    )
                    position = input.SectionPosition()
                    if position not in {"before", "after"}:
                        raise ValueError("Section position must be 'before' or 'after'")
                except (TypeError, ValueError) as error:
                    ui.notification_show(str(error), type="error", duration=8)
                    return

                created = new_section_id()
                section_definitions[created] = {"section": name, "cards": []}
                new_order = inserted_section_order(
                    SectionOrder(),
                    current=reference,
                    new=created,
                    position=position,
                )
                SectionOrder.set(new_order)
                SectionsVisited.set(ordered_visited((*SectionsVisited.get(), created)))
                group_style = section_style()
                panel = section_panel(
                    created,
                    name,
                    group_style=group_style,
                    empty=True,
                )
                if group_style == "tab":
                    ui.insert_nav_panel(
                        id="Navbar",
                        nav_panel=panel,
                        target=reference,
                        position=position,
                        select=True,
                    )
                else:
                    ui.insert_accordion_panel(
                        id="Accordion",
                        panel=panel,
                        target=reference,
                        position=position,
                    )
                    ui.update_accordion(id="Accordion", show=created)

                async def initialize_section(section=created):
                    await session.send_custom_message("MakeSortable", {
                        "id": f"{section}-cards-container",
                        "input_id": f"{section}_CardOrder",
                    })

                session.on_flushed(initialize_section, once=True)
                ui.modal_remove()
                bump_topology()
                return
            if mode == "rename":
                try:
                    name = validated_section_name(
                        input.RenameSectionName(),
                        [
                            section_name(value)
                            for value in SectionOrder()
                            if value != reference
                        ],
                    )
                except (TypeError, ValueError) as error:
                    ui.notification_show(str(error), type="error", duration=8)
                    return
                section_definitions[reference]["section"] = name
                await session.send_custom_message("RenameSection", {
                    "section_id": reference,
                    "name": name,
                })
                ui.modal_remove()
                ui.notification_show(
                    f"Section renamed to {name!r}.",
                    type="message",
                    duration=5,
                )
                return
            name = input.CardPicker_selected()
            if not name or name not in available_cards():
                ui.notification_show("Choose a valid card.", type="error")
                return
            current = reference
            instance = create_card(name)
            if instance is None:
                ui.notification_show(f"Card {name!r} could not be created.", type="error")
                return
            ui.insert_ui(ui = instance.call_ui(), selector = f"#{current}-cards-container", where = "beforeEnd")
            upstream = reactive.Value(None)
            card_output = instance.call_server(
                input,
                output,
                session,
                upstream=upstream,
                on_remove=unregister_card,
            )
            card_nodes[instance.namespace] = CardNode(
                card=instance,
                upstream=upstream,
                output=card_output,
            )
            instance.section = current
            update_card_activity(SectionOrder(), currentSection(), card_nodes)
            card_id = instance.ns("Card")
            container = f"{current}-cards-container"
            imp_id = f"{current}_CardOrder"
            async def after_flush(card_id=card_id, container = container, container_id = imp_id):
                await session.send_custom_message("init_card", {"id": card_id})
                await session.send_custom_message("UpdateCardOrder", {"id": container, "input_id": container_id})
            session.on_flushed(after_flush, once=True)
            ui.modal_remove()

        @reactive.effect
        @reactive.event(input.DeleteSection)
        def DeleteSection():
            """Delete an empty section after rechecking its server-side state."""
            payload = input.DeleteSection()
            section = payload.get("section") if isinstance(payload, dict) else None
            order = SectionOrder()
            if section not in order:
                return
            if len(order) <= 1:
                ui.notification_show("The final section cannot be deleted.", type="error")
                return
            definition = section_definitions.get(section, {})
            not_instantiated = section not in SectionsVisited.get()
            if any(
                node.card.section == section
                for node in card_nodes.values()
            ) or (not_instantiated and definition.get("cards")):
                ui.notification_show("Only an empty section can be deleted.", type="error")
                return
            index = order.index(section)
            neighbor = order[index - 1] if index > 0 else order[index + 1]
            group_style = section_style()
            if group_style == "tab":
                ui.update_navset(id="Navbar", selected=neighbor)
                ui.remove_nav_panel(id="Navbar", target=section)
            else:
                ui.update_accordion(id="Accordion", show=neighbor)
                ui.remove_accordion_panel(id="Accordion", target=section)
            new_order = tuple(value for value in order if value != section)
            SectionOrder.set(new_order)
            SectionsVisited.set(tuple(value for value in SectionsVisited.get() if value != section))
            section_definitions.pop(section, None)
            bump_topology()

        def snapshot_configuration() -> dict[str, object]:
            """Capture the current session for the bookmark manager."""
            visited = tuple(SectionsVisited.get())
            section_orders: dict[str, tuple[str, ...]] = {}
            for section_id in visited:
                input_id = f"{section_id}_CardOrder"
                raw_order = input[input_id]()
                if raw_order is None:
                    raise ValueError(f"Card order is not ready for section {section_name(section_id)!r}")
                section_orders[section_id] = tuple(
                    value.removesuffix("-Card") for value in raw_order
                )
            base = ActiveConfiguration()
            req(isinstance(base, Mapping))
            candidate = configuration_from_section_state(
                base,
                section_order=SectionOrder(),
                section_definitions=section_definitions,
                visited_sections=visited,
                section_orders=section_orders,
                card_modules={
                    namespace: node.card.name
                    for namespace, node in card_nodes.items()
                },
                card_states={
                    namespace: snapshot()
                    for namespace, node in card_nodes.items()
                    if callable(
                        snapshot := getattr(
                            node.card,
                            "configuration_state",
                            None,
                        )
                    )
                },
                show_start=ShowStart(),
                section_style=PendingSectionStyle(),
                restore_last_active_section=RestoreLastActiveSection(),
            )
            candidate["version"] = 2
            try:
                candidate["active_section"] = section_name(currentSection())
            except Exception:  # noqa: BLE001
                log.warning(
                    "The active section was unavailable while bookmarking; "
                    "the first section will be used on restore"
                )
                candidate.pop("active_section", None)
            return candidate

        @reactive.calc
        def committed_data_name():
            return first_committed_data_name(FlowOrder(), card_nodes)

        bookmark_manager = sys_bookmark.instance(
            configuration_provider=snapshot_configuration,
            committed_data_name_provider=committed_data_name,
            configuration_validator=validate_configuration,
        )
        bookmark_manager.call_server(
            input,
            output,
            session,
            upstream=reactive.Value(None),
        )
        bookmark_manager.resume()


        @reactive.effect
        @reactive.event(input.AppInfo)
        def ShowAppInfo():
            ui.modal_show(
                ui.modal(
                    ui.tags.iframe(src="README.html", title="About Pythagoras", style="width: 100%; height: 70vh; border: 0;"),
                    title="About Pythagoras",
                    fade=True,
                    easy_close=True,
                    size="l",
                )
            )


        @reactive.effect
        @reactive.event(input.SaveConfiguration)
        def ShowBookmarkManager():
            """Open the fixed bookmark card from the navbar."""
            mode = Module.runtime_mode(session)
            bookmark_manager.max_height = str(
                active_settings()["max_card_height"]
            )
            ui.modal_show(
                ui.modal(
                    bookmark_manager.call_ui(),
                    footer=None,
                    easy_close=True,
                    size="xl",
                )
            )

            async def after_flush():
                await session.send_custom_message("init_card", {"id": bookmark_manager.ns("Card")})
                if mode != "local":
                    await session.send_custom_message(
                        "bookmark_list",
                        {
                            "inputId": bookmark_manager.ns("BrowserBookmarks"),
                            "operationInputId": bookmark_manager.ns("BrowserOperation"),
                        },
                    )

            session.on_flushed(after_flush, once=True)
        

        @reactive.effect
        @reactive.event(input.Quit)
        async def Quit():
            """
            Close the Shiny session even when the browser refuses to close its tab.
            The client attempts tab closure and explains the manual-close fallback.
            """
            log.info("🙏 Quit app requested")
            await session.send_custom_message("quit_app", None)
            await session.close()  # in case the window close is ignored
        

        # redirect browser console to the python console
        @reactive.effect
        @reactive.event(input.Console_log)
        def Redirect():
            """
            Java-script console messages are redirected to the python log.
            """
            message = input.Console_log()
            level = message['level'].upper()
            if level =="ERROR":
                jslog.error(msg = f"☢️ {message['text']}")
            elif level == "INFO":
                jslog.info(msg = f"ℹ️ {message['text']}")
            elif level == "WARNING":
                jslog.warning(msg = f"⚠️ {message['text']}")
            else:
                jslog.debug(msg = f"🪲 {message['text']}")


        @reactive.calc
        def FlowOrder() -> tuple[str, ...]:
            TopologyVersion.get()
            visited = set(SectionsVisited.get())
            order: list[str] = []
            for section_id in SectionOrder():
                if section_id not in visited:
                    continue
                input_id = f"{section_id}_CardOrder"
                section_order = input[input_id]()
                req(section_order is not None)
                order.extend(
                    value.removesuffix("-Card") for value in section_order
                )
            return tuple(order)

        @reactive.effect
        @reactive.event(FlowOrder)
        def wire_flow():
            log.debug(msg="𑙬 Card flow topology changed")
            wire_card_nodes(FlowOrder(), card_nodes)

        @reactive.effect
        def activate_sections():
            SectionsVisited.get()
            TopologyVersion.get()
            update_card_activity(SectionOrder(), currentSection(), card_nodes)

    return App(
        ui = app_ui, 
        server = server, 
        static_assets = {
            "/html": Module.ROOT / "www" / "markdown",
            "/": Module.ROOT / "www"
        }
        )


app = application()  # This MUST be called "app" for shiny-mode of IDE integration

def main():
    app.run(
        host = "127.0.0.1",
        port = 3277,
        log_level = "info",
        launch_browser = True,
        dev_mode = False,
    )


if __name__ == "__main__":
    """
    This avoids IDE thread conflicts when calling as a python file by
    choosing between foreground and background threads.
    """
    if "ipykernel" in sys.modules:
        t = threading.Thread(target=main, daemon=True)
        log.info("🔙 Shiny (running in background thread)")
        t.start()
    else:
        log.info("➬ Shiny (running in foreground thread)")
        main()  # normal script behavior
else:
    app  # noqa: B018
