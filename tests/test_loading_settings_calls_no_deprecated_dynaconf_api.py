"""Reading the settings files does not call dynaconf's deprecated ``to_dict()``.

``DataDict.to_dict()`` is deprecated and warns on every call. The warning
fired the first time a process built its configuration, which is wherever the
test order put it: ``TestTheSdkStillImportsWhatItNoLongerLists`` turns
DeprecationWarning into an error and imports modules that read the settings,
so it failed 20 of its 112 cases whenever it ran before any other test had
built the configuration (``pytest tests/test_public_api_surface.py -k
StillImports``), and passed when the shuffle seed put another test first. CI
shuffles by run id, so a run could fail on a tree that had passed.

The replacement must read a table as ``to_dict()`` did. ``dict(data_dict)`` is
shallow, and ``items()`` hands back a lazy setting (``@format``, ``@jinja``)
unevaluated, which a settings file of a user's own can hold.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings

import pytest

from lasagna.core import config as config_module


def _settings(tmp_path):
    dynaconf = pytest.importorskip("dynaconf")
    if not hasattr(dynaconf, "DataDict"):
        pytest.skip("this dynaconf has no DataDict")
    path = tmp_path / "settings.toml"
    path.write_text(
        '[rag]\nbase = "b"\nlazy = "@format {this.RAG.base}/c"\n'
        'jinja = "@jinja {{ this.RAG.base }}-j"\n'
        '[rag.nested]\nrows = [{n = 1}, {n = "@format {this.RAG.base}"}]\n'
    )
    return dynaconf.Dynaconf(settings_files=[str(path)]).get("rag")


def test_a_fresh_process_builds_the_configuration_with_that_warning_as_an_error(tmp_path):
    """In a process of its own: inside this one, an earlier test has built the
    configuration (or the suite's settings hold no table), which is the order
    dependence this file is about."""
    result = subprocess.run(
        [
            sys.executable,
            "-W",
            "error:DataDict.to_dict() is deprecated:DeprecationWarning",
            "-c",
            "from lasagna.core.config import RAGConfig; RAGConfig()",
        ],
        env={**os.environ, "HOME": str(tmp_path), "LASAGNA_DATA_DIR": str(tmp_path / "data")},
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stderr[-800:]


def test_a_settings_table_reads_as_to_dict_did_without_calling_it(tmp_path):
    table = _settings(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plain = config_module._plain(table)
    assert plain == {
        "base": "b",
        "lazy": "b/c",
        "jinja": "b-j",
        "nested": {"rows": [{"n": 1}, {"n": "b"}]},
    }
    assert type(plain) is dict
    assert type(plain["nested"]) is dict
    assert type(plain["nested"]["rows"]) is list and type(plain["nested"]["rows"][0]) is dict
    if hasattr(table, "to_dict"):  # gone in dynaconf 4.0; the literal above stands alone
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert plain == table.to_dict()


def test_a_provider_that_returns_a_settings_table_builds_the_configuration(tmp_path):
    from lasagna.providers.config_provider import SimpleConfigProvider

    table = _settings(tmp_path)
    provider = SimpleConfigProvider(
        db_dir=tmp_path / "db", upload_dir=tmp_path / "uploads", rag_settings=table
    )
    config = config_module.RAGConfig.__new__(config_module.RAGConfig)
    config._get_provider = lambda: provider
    config._knowledge_settings = {"rag": table}
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        built = config._load_config()
    assert built["lazy"] == "b/c" and built["jinja"] == "b-j"
