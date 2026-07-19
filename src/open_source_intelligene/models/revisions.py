"""Pinned external source identities for model adapters."""

from __future__ import annotations

from .contracts import ComponentRevision, PretrainedWeightRevision


APACHE_2_LICENSE_SHA256 = (
    "1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6"
)

KOBIGBIRD_REVISION = ComponentRevision(
    component="KoBigBird document backbone",
    repository="https://github.com/monologg/KoBigBird.git",
    source_revision="0d46da938def21fb8120b9a39a1aa52685353c5c",
    license_id="Apache-2.0",
)

KOBIGBIRD_WEIGHTS = PretrainedWeightRevision(
    model_id="monologg/kobigbird-bert-base",
    revision="8a37e13f8166f9c9ffbd32c4040ef0d919406b66",
)

PATCHTST_REVISION = ComponentRevision(
    component="PatchTST market backbone",
    repository="https://github.com/yuqinie98/PatchTST.git",
    source_revision="204c21efe0b39603ad6e2ca640ef5896646ab1a9",
    license_id="Apache-2.0",
)

IBM_PATCHTST_WEIGHT_POLICY_V1 = (
    "pinned-pretrained-ibm-patchtst-safetensors-local-only/v1"
)

IBM_PATCHTST_REVISION = ComponentRevision(
    component="IBM Granite PatchTST market backbone",
    repository="https://huggingface.co/ibm-granite/granite-timeseries-patchtst",
    source_revision="7fe295d8bc8fbac8041b60ab351882634165517f",
    license_id="Apache-2.0",
)

IBM_PATCHTST_WEIGHTS = PretrainedWeightRevision(
    model_id="ibm-granite/granite-timeseries-patchtst",
    revision="7fe295d8bc8fbac8041b60ab351882634165517f",
)
