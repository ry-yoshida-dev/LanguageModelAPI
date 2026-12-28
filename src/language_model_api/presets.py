"""The packaged presets, each naming a model with the settings it is called with."""

from dictconfig_handler import PresetCatalog

from .settings import LanguageModelSettings

LANGUAGE_MODEL_PRESETS: PresetCatalog[LanguageModelSettings] = PresetCatalog(
    LanguageModelSettings, package="language_model_api", section="language_model"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``LanguageModelLoader.load(LANGUAGE_MODEL_PRESETS.load("claude/opus_5_6"))`` is the shortest way to a model, and
``load_file`` reads an edited copy of a preset.
"""
