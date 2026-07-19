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
