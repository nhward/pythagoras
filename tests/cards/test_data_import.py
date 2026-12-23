import asyncio
import importlib
import os
import sys
from pathlib import Path
from types import SimpleNamespace

path = Path(__file__).resolve().parents[2] / 'app'
os.chdir(path)
if str(path) not in sys.path:
    sys.path.insert(0, str(path))

import geopandas as gpd
import pandas as pd
import pytest
from module import Module
from playwright.sync_api import Page, expect
from proxy_data import proxy_data
from shapely.geometry import Point
from shiny import reactive
from shiny.pytest import create_app_fixture
from shiny.run import ShinyAppProc

app = create_app_fixture(app="../scenarios/data_import.py", scope="function")
server_app = create_app_fixture(
    app="../scenarios/data_import_server.py",
    scope="function",
)
restore_app = create_app_fixture(
    app="../scenarios/data_import_restore.py",
    scope="function",
)
openml_restore_app = create_app_fixture(app="../scenarios/data_import_openml_restore.py", scope="function")


@pytest.fixture(scope="session")
def browser_context_args():
    return {"viewport": {"width": 1600, "height": 1000}}


@pytest.fixture(scope="session", autouse=True)
def deterministic_dataset_catalogues():
    """Keep unit collection independent of remote catalogue services."""
    import seaborn
    import ucimlrepo

    original_seaborn = seaborn.get_dataset_names
    original_uci = ucimlrepo.list_available_datasets
    seaborn.get_dataset_names = lambda: ["tips", "iris"]

    def list_uci():
        print("Iris 53")
        print("Wine Quality 186")

    ucimlrepo.list_available_datasets = list_uci
    yield
    seaborn.get_dataset_names = original_seaborn
    ucimlrepo.list_available_datasets = original_uci


@pytest.fixture
def card_module(deterministic_dataset_catalogues, monkeypatch):
    # Unit tests have no browser removal event/session teardown. Keep their cards
    # separate from other tests and release every instance, including direct
    # instance() calls and helpers whose methods are replaced with test stubs.
    monkeypatch.setattr(Module, "Instances", {})
    try:
        yield importlib.import_module("cards.data_import")
    finally:
        for card in list(Module.Instances.values()):
            if card is not None:
                card._reuse_cards = True
                card.reset()
        assert not Module.Instances


@pytest.fixture
def card(card_module):
    return card_module.instance()


@pytest.fixture
def csv_file(tmp_path):
    path = tmp_path / "observations.csv"
    path.write_text("id,value,group\n1,10.25,A\n2,20.75,B\n", encoding="utf-8")
    return path


def get_card(page: Page):
    return page.locator(".card").first


def get_namespace(page: Page) -> str:
    card_id = get_card(page).get_attribute("id")
    assert card_id is not None
    return card_id.partition("-")[0]


def namespaced_id(page: Page, local_id: str) -> str:
    return f"{get_namespace(page)}-{local_id}"


def by_id(page: Page, local_id: str):
    return page.locator(f"#{namespaced_id(page, local_id)}")


def set_shiny_input(page: Page, local_id: str, value):
    page.evaluate(
        """
        ([inputId, value]) => {
            if (!window.Shiny || !window.Shiny.setInputValue) {
                throw new Error("Shiny.setInputValue not available");
            }
            window.Shiny.setInputValue(inputId, value, {priority: "event"});
        }
        """,
        [namespaced_id(page, local_id), value],
    )


class InputNamespace(SimpleNamespace):
    def __getitem__(self, name):
        return getattr(self, name)


def recorded_helpers(
    card_module,
    *,
    navset="File based",
    file_path=None,
    separator=",",
    sheet=1,
    dataset=None,
    url="",
    uci_dataset=None,
    local_file_path="",
):
    """Expose the server's pure helpers through inert reactive decorators."""
    card = card_module.instance()
    functions = {}

    def record(function):
        functions[function.__name__] = function
        return function

    card.record_code = record
    card.record_context = record
    card.reactable = lambda **kwargs: record
    card.throttle = lambda *args, **kwargs: lambda function: function
    card.isFullScreen = lambda: False
    uploaded = None if file_path is None else [{
        "name": Path(file_path).name,
        "datapath": str(file_path),
        "size": Path(file_path).stat().st_size,
        "type": "text/csv",
    }]
    inputs = SimpleNamespace(
        ServerFile=lambda: uploaded,
        NativeFilePicker=lambda: 0,
        LocalFilePath=lambda: local_file_path,
        Navset=lambda: navset,
        Separator=lambda: separator,
        Sheet=lambda: sheet,
        Dataset=lambda: dataset,
        UciDataset=lambda: uci_dataset,
        Url=lambda: url,
        FName=lambda: "file-data",
        DName=lambda: "package-data",
        UName=lambda: "web-data",
        ReloadML=lambda: 0,
        OpenMLPage=lambda: 1,
        OpenMLDataset=lambda: None,
        OName=lambda: "openml",
        IName=lambda: "uci-data",
        Commit=lambda: 0,
    )
    session = SimpleNamespace(
        client_data=SimpleNamespace(url_hostname=lambda: "example.test"),
        ns=lambda value: value,
        send_custom_message=lambda *args, **kwargs: None,
    )
    card.server(inputs, lambda function: function, session)
    return card, functions


class TestCaptureOutput:
    @pytest.mark.unit
    def test_captures_stdout_and_return_is_ignored(self, card_module):
        def function(value):
            print(f"value={value}")
            return "ignored"
        assert card_module.capture_output(function, 3) == "value=3\n"

    @pytest.mark.unit
    def test_forwards_keyword_arguments(self, card_module):
        def function(*, label):
            print(label)
        assert card_module.capture_output(function, label="ready") == "ready\n"


class TestNativeFilePicker:
    @pytest.mark.unit
    def test_macos_uses_system_osascript(self, card_module, monkeypatch):
        monkeypatch.setattr(card_module.sys, "platform", "darwin")
        monkeypatch.setattr(card_module.os.path, "isfile", lambda path: True)
        monkeypatch.setattr(card_module.os, "access", lambda path, mode: True)
        assert card_module.native_file_picker_backend() == (
            "osascript",
            "/usr/bin/osascript",
        )

    @pytest.mark.unit
    def test_windows_uses_available_powershell(self, card_module, monkeypatch):
        monkeypatch.setattr(card_module.sys, "platform", "win32")
        monkeypatch.setattr(
            card_module.shutil,
            "which",
            lambda name: "C:/PowerShell/pwsh.exe" if name == "pwsh.exe" else None,
        )

        assert card_module.native_file_picker_backend() == (
            "powershell",
            "C:/PowerShell/pwsh.exe",
        )

    @pytest.mark.unit
    def test_linux_needs_a_display_and_supported_dialog(self, card_module, monkeypatch):
        monkeypatch.setattr(card_module.sys, "platform", "linux")
        monkeypatch.delenv("DISPLAY", raising=False)
        monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
        monkeypatch.setattr(
            card_module.shutil,
            "which",
            lambda name: f"/usr/bin/{name}",
        )
        assert card_module.native_file_picker_backend() is None
        monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
        assert card_module.native_file_picker_backend() == (
            "zenity",
            "/usr/bin/zenity",
        )

    @pytest.mark.unit
    def test_chooser_runs_asynchronously_and_returns_full_path(self, card_module, monkeypatch, tmp_path):
        selected = tmp_path / "observations.csv"
        calls = []
        class Process:
            returncode = 0
            async def communicate(self):
                return str(selected).encode(), b""
        async def create_process(*command, **kwargs):
            calls.append(command)
            return Process()
        monkeypatch.setattr(
            card_module,
            "native_file_picker_backend",
            lambda: ("zenity", "/usr/bin/zenity"),
        )
        monkeypatch.setattr(
            card_module.asyncio,
            "create_subprocess_exec",
            create_process,
        )
        result = asyncio.run(card_module.choose_local_file(tmp_path))
        assert result == str(selected.resolve())
        assert calls[0][0] == "/usr/bin/zenity"
        assert f"--filename={tmp_path.resolve()}{os.sep}" in calls[0]

    @pytest.mark.unit
    def test_chooser_cancellation_returns_empty_string(self, card_module, monkeypatch, tmp_path):
        class Process:
            returncode = 1
            async def communicate(self):
                return b"", b"User cancelled"
        async def create_process(*command, **kwargs):
            return Process()
        monkeypatch.setattr(
            card_module,
            "native_file_picker_backend",
            lambda: ("kdialog", "/usr/bin/kdialog"),
        )
        monkeypatch.setattr(
            card_module.asyncio,
            "create_subprocess_exec",
            create_process,
        )
        assert asyncio.run(card_module.choose_local_file(tmp_path)) == ""


class TestInstance:
    @pytest.mark.unit
    def test_metadata(self, card):
        assert card.name == "data_import"
        assert card.long_name == "Data import"
        assert "ingestion of data" in card.description
        assert card.mutable
        assert not card.requires_import

    @pytest.mark.unit
    def test_expected_ui_regions(self, card):
        assert card.front is not None
        assert card.back is not None
        assert card.footer is not None
        assert card.settings is not None
        assert card.hasFlipSide()
        assert card.hasFooter()
        assert card.hasSidebar()

    @pytest.mark.unit
    def test_front_contains_five_import_modes(self, card):
        html = str(card.front.tagify())
        for label in ("File based", "Dataset based", "Web based", "UC Irvine", "OpenML"):
            assert label in html
        for input_id in ("Dataset", "Url", "UciDataset"):
            assert f'id="{input_id}"' in html
        assert 'id="FilePickerUI"' in html

    @pytest.mark.unit
    def test_footer_contains_disabled_commit_and_status(self, card):
        html = str(card.footer)
        assert 'id="Commit"' in html
        assert "Commit Import" in html
        assert "disabled" in html
        assert 'id="Check"' in html

    @pytest.mark.unit
    def test_settings_defaults(self, card):
        html = str(card.settings)
        assert 'id="Separator"' in html
        assert 'value=","' in html or 'value=","' in html.replace("'", '"')
        assert 'id="Sheet"' in html
        assert 'value="1"' in html

    @pytest.mark.unit
    def test_restored_inputs_are_used_as_ui_defaults(self, card_module):
        card = card_module.instance()
        card.restore_configuration_state({
            "inputs": {
                "Navset": "Dataset based",
                "ServerFile": None,
                "LocalFilePath": "",
                "FName": "file draft",
                "Dataset": "sklearn::iris",
                "DName": "saved package name",
                "Url": "https://example.test/saved.csv",
                "UName": "saved web name",
                "UciDataset": "Iris",
                "IName": "saved UCI name",
                "Separator": ";",
                "Sheet": 3,
            },
            "last_committed_tab": "Web based",
        })
        front = str(card.front.tagify())
        settings = str(card.settings.tagify())
        assert 'value="file draft"' in front
        assert 'value="saved package name"' in front
        assert 'value="https://example.test/saved.csv"' in front
        assert 'value="saved web name"' in front
        assert 'value="saved UCI name"' in front
        assert 'value=";"' in settings
        assert 'value="3"' in settings

    @pytest.mark.unit
    def test_data_import_tolerates_obsolete_state_with_warnings(self, card, caplog):
        invalid_states = [
            {"inputs": {"UnknownFutureInput": "value"}},
            {"inputs": {"Navset": "Unknown tab"}},
            {"inputs": {}, "last_committed_tab": "Unknown tab"},
        ]
        for state in invalid_states:
            card.restore_configuration_state(state)
        assert "Ignoring" in caplog.text

    @pytest.mark.unit
    def test_last_committed_dataset_is_reloaded_after_flush(self, card_module):
        card = card_module.instance()
        state = {
            "inputs": {
                "Navset": "Web based",
                "ServerFile": None,
                "LocalFilePath": "",
                "FName": "",
                "Dataset": "sklearn::iris",
                "DName": "restored iris",
                "Url": "https://example.test/draft.csv",
                "UName": "web draft",
                "UciDataset": None,
                "IName": "",
                "Separator": ",",
                "Sheet": 1,
            },
            "last_committed_tab": "Dataset based",
        }
        card.restore_configuration_state(state)
        functions = {}
        def record(function):
            functions[function.__name__] = function
            return function
        card.record_code = record
        card.record_context = record
        card.reactable = lambda **kwargs: record
        card.isFullScreen = lambda: False
        dataset_value = reactive.Value(None)
        dataset_name = reactive.Value("restored iris")
        inputs = InputNamespace(
            ServerFile=lambda: None,
            NativeFilePicker=lambda: 0,
            LocalFilePath=lambda: "",
            Navset=lambda: "Web based",
            Separator=lambda: ",",
            Sheet=lambda: 1,
            Dataset=dataset_value,
            UciDataset=lambda: None,
            Url=lambda: "https://example.test/draft.csv",
            FName=lambda: "",
            DName=dataset_name,
            UName=lambda: "web draft",
            ReloadML=lambda: 0,
        OpenMLPage=lambda: 1,
            OpenMLDataset=lambda: None,
            OName=lambda: "openml",
            IName=lambda: "",
            Commit=lambda: 0,
        )
        callbacks = []
        async def send_custom_message(*args, **kwargs):
            return None
        session = SimpleNamespace(
            client_data=SimpleNamespace(url_hostname=lambda: "example.test"),
            ns=lambda value: value,
            send_custom_message=send_custom_message,
            on_flushed=lambda callback, once: callbacks.append(callback),
        )
        exported = card.server(inputs, lambda function: function, session)
        for callback in callbacks:
            asyncio.run(callback())
        asyncio.run(reactive.flush())
        dataset_value.set("sklearn::iris")
        asyncio.run(reactive.flush())
        with reactive.isolate():
            restored = exported()
        assert restored.name == "restored iris"
        with reactive.isolate():
            assert card.committed_data_name() == 'restored iris'
        dataset_name.set('uncommitted rename')
        with reactive.isolate():
            assert card.committed_data_name() == 'restored iris'
        assert card.configuration_state()['inputs']['DName'] == 'restored iris'
        assert restored.shape == (150, 5)
        assert card.configuration_state()["last_committed_tab"] == "Dataset based"


class TestFileHelpers:
    @pytest.mark.unit
    def test_temp_file_path_none_without_upload(self, card_module):
        _, functions = recorded_helpers(card_module)
        assert functions["TempFilePath"]() is None

    @pytest.mark.unit
    def test_temp_file_path_rejects_missing_path(self, card_module, tmp_path):
        path = tmp_path / "missing.csv"
        # Re-register with a file that disappears after metadata is constructed.
        path.write_text("a\n1\n")
        _, functions = recorded_helpers(card_module, file_path=path)
        path.unlink()
        assert functions["TempFilePath"]() is None

    @pytest.mark.unit
    def test_local_mode_prefers_native_file_path(self, card_module, csv_file):
        card = card_module.instance()
        functions = {}
        card.record_code = lambda function: functions.setdefault(
            function.__name__, function
        )
        card.reactable = lambda **kwargs: lambda function: functions.setdefault(
            function.__name__, function
        )
        card.isFullScreen = lambda: False
        inputs = SimpleNamespace(
            ServerFile=lambda: None,
            NativeFilePicker=lambda: 0,
            LocalFilePath=lambda: str(csv_file),
            Navset=lambda: "File based",
            Separator=lambda: ",",
            Sheet=lambda: 1,
            Dataset=lambda: None,
            UciDataset=lambda: None,
            Url=lambda: "",
            FName=lambda: "local-data",
            DName=lambda: "",
            UName=lambda: "",
            ReloadML=lambda: 0,
        OpenMLPage=lambda: 1,
            OpenMLDataset=lambda: None,
            OName=lambda: "openml",
            IName=lambda: "",
            Commit=lambda: 0,
        )
        session = SimpleNamespace(
            client_data=SimpleNamespace(url_hostname=lambda: "localhost"),
            ns=lambda value: value,
            send_custom_message=lambda *args, **kwargs: None,
        )
        card.server(inputs, lambda function: function, session)
        assert functions["TempFilePath"]() == str(csv_file)

    @pytest.mark.unit
    def test_csv_import(self, card_module, csv_file):
        _, functions = recorded_helpers(card_module, file_path=csv_file)
        result = functions["GetData"]()
        assert isinstance(result, pd.DataFrame)
        assert result.columns.tolist() == ["id", "value", "group"]
        assert result.shape == (2, 3)
        assert result["value"].tolist() == [10.25, 20.75]

    @pytest.mark.unit
    def test_tsv_import_with_explicit_separator(self, card_module, tmp_path):
        path = tmp_path / "values.tsv"
        path.write_text("id\tvalue\n1\talpha\n2\tbeta\n", encoding="utf-8")
        _, functions = recorded_helpers(
            card_module, file_path=path, separator="\t"
        )
        result = functions["GetData"]()
        assert result.to_dict("list") == {"id": [1, 2], "value": ["alpha", "beta"]}

    @pytest.mark.unit
    def test_json_import(self, card_module, tmp_path):
        path = tmp_path / "values.json"
        path.write_text('[{"id":1,"value":"a"},{"id":2,"value":"b"}]')
        _, functions = recorded_helpers(card_module, file_path=path)
        result = functions["GetData"]()
        assert result.to_dict("records") == [
            {"id": 1, "value": "a"}, {"id": 2, "value": "b"}
        ]

    @pytest.mark.unit
    def test_parquet_import(self, card_module, tmp_path):
        path = tmp_path / "values.parquet"
        expected = pd.DataFrame({"id": [1, 2], "value": [1.5, 2.5]})
        expected.to_parquet(path, index=False)
        _, functions = recorded_helpers(card_module, file_path=path)
        pd.testing.assert_frame_equal(functions["GetData"](), expected)

    @pytest.mark.unit
    def test_csv_wkt_geometry_is_promoted(self, card_module, tmp_path):
        path = tmp_path / "points.csv"
        path.write_text('id,geometry\n1,"POINT (1 2)"\n2,"POINT (3 4)"\n')
        _, functions = recorded_helpers(card_module, file_path=path)
        result = functions["GetData"]()
        assert isinstance(result, gpd.GeoDataFrame)
        assert result.geometry.iloc[0].equals(Point(1, 2))
        assert result.geometry.iloc[1].equals(Point(3, 4))

    @pytest.mark.unit
    def test_unsupported_extension_raises(self, card_module, tmp_path):
        path = tmp_path / "values.bad"
        path.write_text("value\n1\n")
        _, functions = recorded_helpers(card_module, file_path=path)
        with pytest.raises(ValueError, match="Unsupported file extension: .bad"):
            functions["GetData"]()

    @pytest.mark.unit
    def test_get_data_returns_none_without_file(self, card_module):
        _, functions = recorded_helpers(card_module)
        assert functions["GetData"]() is None

    @pytest.mark.unit
    def test_get_proxy_data_wraps_native_frame(self, card_module, csv_file):
        _, functions = recorded_helpers(card_module, file_path=csv_file)
        result = functions["GetPxyData"]()
        assert isinstance(result, proxy_data)
        assert result.shape == (2, 3)
        assert result.to_native().columns.tolist() == ["id", "value", "group"]

    @pytest.mark.unit
    def test_dataset_import_from_sklearn(self, card_module):
        _, functions = recorded_helpers(
            card_module, navset="Dataset based", dataset="sklearn::iris"
        )
        result = functions["GetData"]()
        assert isinstance(result, pd.DataFrame)
        assert result.shape == (150, 5)
        assert "target" in result.columns


class TestSummary:
    @pytest.mark.unit
    def test_dataframe_summary_contains_shape_types_and_variables(self, card_module, csv_file):
        _, functions = recorded_helpers(card_module, file_path=csv_file)
        result = functions["Summary"]()
        html = str(result)
        assert "Dataset info" in html
        assert "DataFrame" in html
        assert "Columns" in html
        assert "Distinct Data Types" in html
        assert "Variables" in html
        assert "group" in html
        assert "Memory usage" in html

    @pytest.mark.unit
    def test_geodataframe_summary_contains_geometry_details(self, card_module, tmp_path):
        path = tmp_path / "points.csv"
        path.write_text('id,geometry\n1,"POINT (1 2)"\n')
        _, functions = recorded_helpers(card_module, file_path=path)
        html = str(functions["Summary"]())
        assert "Geometry" in html
        assert "Point" in html
        assert "Bounds" in html


class TestWebKitInitialState:
    @pytest.mark.ui
    def test_committed_dataset_waits_for_dynamically_bound_inputs(self, page: Page, restore_app: ShinyAppProc):
        page.goto(restore_app.url)
        expect(page.get_by_role(
            "tab", name="Web based", exact=True
        )).to_have_attribute("aria-selected", "true")
        expect(page.locator("#data_import-Name")).to_contain_text(
            "restored iris",
            timeout=20_000,
        )
        expect(page.get_by_text(
            "The previous data import could not be reconnected",
            exact=False,
        )).to_have_count(0)

    @pytest.mark.ui
    def test_card_and_file_tab_render(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        expect(get_card(page)).to_be_visible()
        expect(page.get_by_text("Data import", exact=True)).to_be_visible()
        expect(page.get_by_role("tab", name="File based", exact=True)).to_be_visible()
        expect(by_id(page, "NativeFilePicker")).to_be_visible()
        expect(by_id(page, "ServerFile")).to_have_count(0)
        expect(by_id(page, "FName")).to_be_visible()

    @pytest.mark.ui
    def test_five_import_tabs_are_available(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        for label in ("File based", "Dataset based", "Web based", "UC Irvine", "OpenML"):
            expect(page.get_by_role("tab", name=label, exact=True)).to_be_visible()

    @pytest.mark.ui
    def test_initial_status_and_commit_state(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        expect(by_id(page, "Check")).to_contain_text("No file supplied yet")
        expect(by_id(page, "Commit")).to_be_disabled()

    @pytest.mark.ui
    def test_settings_inputs_are_attached(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        expect(by_id(page, "Separator")).to_be_attached()
        expect(by_id(page, "Sheet")).to_be_attached()


class TestWebKitFileWorkflow:
    @pytest.mark.ui
    def test_upload_sets_short_name_and_ready_status(self, page: Page, server_app: ShinyAppProc, csv_file):
        page.goto(server_app.url)
        by_id(page, "ServerFile").set_input_files(str(csv_file))
        expect(by_id(page, "FName")).to_have_value("observations")
        expect(by_id(page, "Check")).to_contain_text("File import ready")
        expect(by_id(page, "Check")).to_contain_text("Obs = 2, Vars = 3")
        expect(by_id(page, "Commit")).to_be_enabled()

    @pytest.mark.ui
    def test_upload_summary_on_reverse_side(self, page: Page, server_app: ShinyAppProc, csv_file):
        page.goto(server_app.url)
        by_id(page, "ServerFile").set_input_files(str(csv_file))
        expect(by_id(page, "Check")).to_contain_text("File import ready")
        get_card(page).hover()
        by_id(page, "FlipButton").click(force=True)
        summary = by_id(page, "Summary")
        expect(summary).to_be_visible()
        expect(summary).to_contain_text("Dataset info")
        expect(summary).to_contain_text("group")

    @pytest.mark.ui
    def test_commit_reports_success(self, page: Page, server_app: ShinyAppProc, csv_file):
        page.goto(server_app.url)
        by_id(page, "ServerFile").set_input_files(str(csv_file))
        commit = by_id(page, "Commit")
        expect(commit).to_be_enabled()
        commit.click()
        expect(by_id(page, "Check")).to_contain_text("File import successful")

    @pytest.mark.ui
    def test_dataset_tab_has_package_selector(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        page.get_by_role("tab", name="Dataset based", exact=True).click()
        expect(by_id(page, "Dataset")).to_be_attached()
        expect(by_id(page, "DName")).to_be_visible()
        expect(by_id(page, "DName")).not_to_have_value("")
        expect(by_id(page, "Check")).to_contain_text("Dataset import ready")
        expect(by_id(page, "Commit")).to_be_enabled()

    @pytest.mark.ui
    def test_close_confirmation_removes_card(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        get_card(page).hover()
        by_id(page, "CloseButton").click(force=True)
        dialog = page.get_by_role("dialog")
        expect(dialog).to_be_visible()
        dialog.get_by_role("button", name="Yes, remove").click()
        expect(page.locator('#cards-container > [id$="Card"]')).to_have_count(0)


class TestOpenML:
    @pytest.mark.unit
    def test_catalogue_uses_client_and_preserves_properties(self, card_module, monkeypatch):
        calls = []
        def listing(**kwargs):
            calls.append(kwargs)
            return pd.DataFrame([dict(did=61, name="iris", version=1,
                NumberOfInstances=150, NumberOfFeatures=5, NumberOfClasses=3)])
        monkeypatch.setattr(card_module.openml.datasets, "list_datasets", listing)
        catalogue = card_module.openml_catalogue()
        assert calls == [dict(output_format="dataframe", status="active")]
        assert catalogue['61']['rows'] == 150
        assert catalogue['61']['NumberOfClasses'] == 3

    @pytest.mark.unit
    @pytest.mark.parametrize('identifier,expected', [('61', 61), ('Fashion-MNIST', 'Fashion-MNIST')])
    def test_download_preserves_target_and_other_attributes(self, card_module, monkeypatch, identifier, expected):
        frame = pd.DataFrame({'feature': [1, 2], 'target': ['a', 'b'], 'row_id': [4, 5]})
        calls = []
        def get_data(**kwargs):
            assert kwargs == dict(dataset_format='dataframe', target=None,
                include_row_id=True, include_ignore_attribute=True)
            return frame, None, [], list(frame.columns)
        def get_dataset(value, **kwargs):
            calls.append((value, kwargs))
            return SimpleNamespace(get_data=get_data)
        monkeypatch.setattr(card_module.openml.datasets, 'get_dataset', get_dataset)
        pd.testing.assert_frame_equal(card_module.download_openml(identifier), frame)
        assert calls == [(expected, dict(download_data=False, error_if_multiple=True))]
        with pytest.raises(ValueError):
            card_module.download_openml('0')

    @pytest.mark.unit
    def test_openml_bookmark_ui(self, card_module):
        card = card_module.instance()
        card.restore_configuration_state({"inputs": {"Navset": "OpenML", "OpenMLDataset": "61", "OName": "flowers", "OpenMLPage": 2}, "last_committed_tab": "OpenML"})
        assert card._restored_configuration_state["last_committed_tab"] == "OpenML"
        html = str(card.front.tagify())
        assert "flowers" in html
        assert "Reload catalogue" in html

    @pytest.mark.ui
    def test_openml_download_and_commit(self, page: Page, app: ShinyAppProc):
        page.goto(app.url)
        page.get_by_role("tab", name="OpenML", exact=True).click()
        commit = page.locator("#data_import-Commit")
        expect(commit).to_be_disabled()
        page.get_by_role("button", name="Reload catalogue", exact=True).click()
        expect(page.locator(".shiny-notification").filter(has_text="Saved 1 OpenML catalogue entries")).to_be_visible()
        page.evaluate("Shiny.setInputValue('data_import-OpenMLDataset', '61', {priority: 'event'})")
        expect(page.locator("#data_import-OpenMLStatus")).to_contain_text("150 rows downloaded")
        expect(commit).to_be_enabled()
        commit.click()
        expect(page.locator("#data_import-Name")).to_contain_text("openml")
        page.evaluate("Shiny.setInputValue('data_import-OpenMLDataset', '62', {priority: 'event'})")
        expect(commit).to_be_disabled()
        expect(page.locator("#data_import-OpenMLStatus")).to_contain_text("Fixture download failed")
        expect(commit).to_be_disabled()


    @pytest.mark.ui
    def test_openml_restores_committed_dataset(self, page: Page, openml_restore_app: ShinyAppProc):
        page.goto(openml_restore_app.url)
        expect(page.get_by_role("tab", name="OpenML", exact=True)).to_have_attribute("aria-selected", "true")
        expect(page.locator("#data_import-Name")).to_contain_text("restored flowers")
        expect(page.locator("#data_import-OpenMLStatus")).to_contain_text("150 rows downloaded")

class TestArchiveImports:
    def test_reads_nested_csv_and_ignores_metadata(self, card_module, tmp_path):
        import zipfile

        archive = tmp_path / 'data.zip'
        with zipfile.ZipFile(archive, 'w') as target:
            target.writestr('folder/data.csv', 'x,y\n1,2\n')
            target.writestr('__MACOSX/._data.csv', 'metadata')
            target.writestr('README.md', 'description')
        result = card_module.read_import_file(archive)
        assert result.to_dict('list') == {'x': [1], 'y': [2]}

    @pytest.mark.parametrize('names', [ ['a.csv', 'b.csv'], ['README.md'], ['../data.csv'] ])
    def test_rejects_ambiguous_empty_and_unsafe_archives(self, card_module, tmp_path, names):
        import zipfile

        archive = tmp_path / 'data.zip'
        with zipfile.ZipFile(archive, 'w') as target:
            for name in names:
                target.writestr(name, 'x\n1\n')
        with pytest.raises(ValueError):
            card_module.read_import_file(archive)

    def test_reads_shapefile_with_sidecars(self, card_module, tmp_path):
        import zipfile

        source = tmp_path / 'spatial'
        source.mkdir()
        frame = gpd.GeoDataFrame({'value': [1]}, geometry=[Point(1, 2)], crs='EPSG:4326')
        frame.to_file(source / 'points.shp')
        archive = tmp_path / 'spatial.zip'
        with zipfile.ZipFile(archive, 'w') as target:
            for path in source.iterdir():
                target.write(path, f'nested/{path.name}')
        result = card_module.read_import_file(archive.as_uri())
        assert result.geometry.iloc[0].equals(Point(1, 2))
        assert result.crs == frame.crs

    def test_programming_errors_are_not_source_errors(self, card_module):
        assert not isinstance(TypeError('bug'), card_module.IMPORT_ERRORS)
        assert not isinstance(RuntimeError('bug'), card_module.IMPORT_ERRORS)

class TestOpenMLCache:
    def test_missing_cache_loads_entire_catalogue_and_then_reuses_json(self, card_module, monkeypatch, tmp_path):
        cache = tmp_path / 'openml' / 'data_catalogue.json'
        monkeypatch.setattr(card_module, 'OPENML_CATALOGUE_PATH', cache)
        calls = []
        def catalogue():
            calls.append('all')
            return {str(i): dict(id=i, name=f'dataset-{i}', version=1, rows=10, columns=2) for i in range(1, 102)}
        monkeypatch.setattr(card_module, 'openml_catalogue', catalogue)
        monkeypatch.setattr(card_module.ui, 'notification_show', lambda *a, **kw: 'notice')
        monkeypatch.setattr(card_module.ui, 'notification_remove', lambda *a: None)
        monkeypatch.setattr(card_module.ui, 'update_selectize', lambda *a, **kw: None)
        _, helpers = recorded_helpers(card_module)
        asyncio.run(helpers['InitialiseOpenMLCatalogue']())
        assert calls == ['all']
        assert len(card_module.cached_openml_catalogue()) == 101
        asyncio.run(helpers['InitialiseOpenMLCatalogue']())
        assert calls == ['all']

    def test_failed_reload_keeps_previous_cache(self, card_module, monkeypatch, tmp_path):
        cache = tmp_path / 'data_catalogue.json'
        monkeypatch.setattr(card_module, 'OPENML_CATALOGUE_PATH', cache)
        original = {'1': dict(id=1, name='saved', version=1, rows=10, columns=2)}
        card_module.save_openml_catalogue(original)
        def fail():
            raise ValueError('service unavailable')
        monkeypatch.setattr(card_module, 'openml_catalogue', fail)
        monkeypatch.setattr(card_module.ui, 'notification_show', lambda *a, **kw: 'notice')
        monkeypatch.setattr(card_module.ui, 'notification_remove', lambda *a: None)
        _, helpers = recorded_helpers(card_module)
        asyncio.run(helpers['ReloadOpenMLCatalogue']())
        assert card_module.cached_openml_catalogue() == original

class TestOpenMLLabels:
    def test_labels_use_integer_counts_and_cols(self, card_module):
        assert card_module.openml_choices({'2': dict(id=2, name='Anneal', version=1.0, rows=898.0, columns=39.0)}) == {
            '2': '2: Anneal (v1; 898 rows, 39 cols)'}

    def test_selected_dataset_updates_short_name(self, card_module, monkeypatch):
        catalogue = {'2': dict(id=2, name='Anneal', version=1, rows=898, columns=39)}
        monkeypatch.setattr(card_module, 'cached_openml_catalogue', lambda: catalogue)
        monkeypatch.setattr(card_module.ui, 'update_selectize', lambda *a, **kw: None)
        updates = []
        monkeypatch.setattr(card_module.ui, 'update_text', lambda name, **kw: updates.append((name, kw['value'])))
        card, helpers = recorded_helpers(card_module)
        # Initialise metadata, then supply the selected ID through the captured input namespace.
        asyncio.run(helpers['InitialiseOpenMLCatalogue']())
        import inspect
        inputs = inspect.getclosurevars(helpers['OpenMLName']).nonlocals['input']
        inputs.OpenMLDataset = lambda: '2'
        with reactive.isolate():
            helpers['OpenMLName']()
        assert updates == [('OName', 'anneal')]
