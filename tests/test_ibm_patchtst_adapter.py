from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from open_source_intelligene.interview.encoder_amendment import (
    InterviewEncoderAmendmentV1,
    read_encoder_amendment,
)
from open_source_intelligene.models import (
    MARKET_CHANNELS_V1,
    MarketModelInput,
    MarketSessionModelInput,
    ModelContractError,
)
from open_source_intelligene.models.embedding_cache import (
    build_ibm_patchtst_local_identity,
    load_local_ibm_patchtst_runtime,
)
from open_source_intelligene.models.ibm_patchtst_adapter import (
    IBMGranitePatchTSTAdapterConfig,
)


ROOT = Path(__file__).resolve().parents[1]
AMENDMENT = ROOT / "configs" / "interview-ibm-patchtst-amendment.json"
SNAPSHOT = (
    ROOT
    / "artifacts"
    / "model-audits"
    / "ibm-granite-patchtst"
    / "7fe295d8bc8fbac8041b60ab351882634165517f"
)


def _market(*, missing: bool = False) -> MarketModelInput:
    sessions = []
    for index in range(60):
        values: list[Decimal | int | None] = [
            Decimal(100 + index),
            Decimal(102 + index),
            Decimal(99 + index),
            Decimal(101 + index),
            1000 + index,
            100_000 + index,
            1_000_000 + index,
            10_000,
        ]
        observed = [True] * len(MARKET_CHANNELS_V1)
        if missing and index == 0:
            values[0] = None
            observed[0] = False
        sessions.append(
            MarketSessionModelInput(
                values=tuple(values),
                observed_mask=tuple(observed),
            )
        )
    return MarketModelInput(sessions=tuple(sessions))


def test_ibm_encoder_amendment_is_canonical_and_parent_bound() -> None:
    amendment = read_encoder_amendment(AMENDMENT)

    assert amendment.amendment_id == (
        "7b1f2c725e967c3a28e872bf7bbdcae8c9d400998f0011b16df5a2462bbda20a"
    )
    assert amendment.parent_plan_id == (
        "a6d2007505dfab90146c4fb3ac8b1a1e4e0130570658a56fd33bc315dd366a33"
    )
    assert amendment.output_token_count == 48
    assert amendment.kobigbird_max_chunks == 32
    assert amendment.kobigbird_inference_chunk_batch_size == 1
    assert amendment.document_support_count == 36
    assert amendment.document_support_total_chunks == 217
    assert amendment.document_support_maximum_chunks == 26
    assert amendment.document_exclusion_policy == ("maximum-32-kobigbird-chunks-label-free/v1")
    assert amendment.document_excluded_observation_ids == (
        "0d36c3907a3652923ecf7cd916cbed8d78e577686f10593995f053f41ed5dd0c",
        "d1d797629587d0bef9f9c9fbccd64fbe784240fa41b7560b26ecd12392ac9770",
    )
    assert amendment.forecast_head_used is False
    with pytest.raises(ValueError, match="safety declarations"):
        replace(amendment, forecast_head_used=True)

    value = amendment.to_mapping()
    value["amendment_id"] = "f" * 64
    import json

    content = (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n"
    ).encode("utf-8")
    with pytest.raises(ValueError, match="ID differs"):
        InterviewEncoderAmendmentV1.from_bytes(content)


@pytest.mark.skipif(not SNAPSHOT.is_dir(), reason="ignored audited IBM snapshot is absent")
def test_ibm_snapshot_loads_strict_frozen_pre_head_and_is_deterministic() -> None:
    amendment = read_encoder_amendment(AMENDMENT)
    config = IBMGranitePatchTSTAdapterConfig()
    identity = build_ibm_patchtst_local_identity(SNAPSHOT, config=config)
    expected_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in amendment.files
    )
    observed_files = tuple(
        (item.relative_path, item.byte_count, item.sha256) for item in identity.files
    )
    assert observed_files == expected_files

    runtime = load_local_ibm_patchtst_runtime(SNAPSHOT, config=config)
    assert runtime.identity == identity
    assert runtime.encoder.training is False
    assert all(not parameter.requires_grad for parameter in runtime.encoder.parameters())
    assert not any(name.startswith("head.") for name in runtime.encoder.state_dict())

    first = runtime.encoder.encode((_market(), _market()))
    second = runtime.encoder.encode((_market(), _market()))
    assert first.states.shape == (2, 48, 128)
    assert first.valid_mask.shape == (2, 48)
    assert torch.equal(first.states, second.states)
    assert torch.isfinite(first.states).all()
    assert first.states.grad_fn is None

    checkpoint = load_file(SNAPSHOT / "model.safetensors", device="cpu")
    expected_position = checkpoint["model.encoder.positional_encoder.position_enc"][
        torch.tensor(config.position_row_indices)
    ]
    assert torch.equal(
        runtime.encoder.model.encoder.positional_encoder.position_enc,
        expected_position,
    )
    with pytest.raises(ModelContractError, match="missing market value"):
        runtime.encoder.encode((_market(missing=True),))
