"""Isolated Intel XPU execution policy for a second, label-free embedding cache."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, TypeVar

import torch
from torch import nn

from ..models.contracts import ModelContractError
from ..models.embedding_cache import FrozenEncoderRuntime
from .contracts import InterviewPlanError


XPU_EMBEDDING_EXPERIMENT_SCHEMA_VERSION = 1
XPU_EMBEDDING_RUN_RECEIPT_SCHEMA_VERSION = 1
XPU_CACHE_ROOT_POLICY_V1 = "separate-xpu-artifacts/no-overwrite-cpu-cache/v1"
XPU_EXPERIMENT_STAGE = "interview-xpu-embedding-experiment"
XPU_RUN_STAGE = "interview-xpu-embedding-run"
_T = TypeVar("_T")


def canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _require_hex(name: str, value: object, *, length: int) -> str:
    observed = str(value)
    if len(observed) != length or any(char not in "0123456789abcdef" for char in observed):
        raise InterviewPlanError(f"{name} must be a {length}-character lowercase hex digest")
    return observed


def _require_exact_int(name: str, value: object, expected: int) -> int:
    if type(value) is not int or value != expected:
        raise InterviewPlanError(f"{name} must remain {expected}")
    return value


@dataclass(frozen=True, slots=True)
class XpuEmbeddingExperimentV1:
    """Result-independent execution policy for the separate Arc cache."""

    parent_plan_id: str
    parent_encoder_amendment_id: str
    parent_cpu_cache_id: str
    parent_cpu_cache_manifest_sha256: str
    required_torch_version: str
    minimum_windows_driver: str
    execution_seed: int
    deterministic_algorithms: bool
    device_type: str
    device_index: int
    precision: str
    kobigbird_chunk_batch_size: int
    controller_thread_count: int
    xpu_worker_thread_count: int
    observation_parallelism: int
    task_queue_capacity: int
    torch_intraop_thread_count: int
    torch_interop_thread_count: int
    tokenizer_parallelism: bool
    cache_root_policy: str
    target_access_permitted: bool
    schema_version: int = XPU_EMBEDDING_EXPERIMENT_SCHEMA_VERSION
    stage: str = XPU_EXPERIMENT_STAGE

    def __post_init__(self) -> None:
        _require_hex("XPU parent plan ID", self.parent_plan_id, length=64)
        _require_hex("XPU parent encoder amendment ID", self.parent_encoder_amendment_id, length=64)
        _require_hex("XPU parent CPU cache ID", self.parent_cpu_cache_id, length=64)
        _require_hex(
            "XPU parent CPU cache manifest SHA-256",
            self.parent_cpu_cache_manifest_sha256,
            length=64,
        )
        if self.required_torch_version != "2.7.0+xpu":
            raise InterviewPlanError("XPU experiment requires the pinned PyTorch XPU build")
        _driver_parts(self.minimum_windows_driver)
        _require_exact_int("XPU execution seed", self.execution_seed, 1729)
        if self.deterministic_algorithms is not True:
            raise InterviewPlanError("XPU deterministic algorithms must remain enabled")
        if self.device_type != "xpu" or self.device_index != 0:
            raise InterviewPlanError("XPU experiment requires xpu:0")
        if self.precision != "float32":
            raise InterviewPlanError("Initial XPU cache must preserve float32 precision")
        _require_exact_int("KoBigBird XPU chunk batch size", self.kobigbird_chunk_batch_size, 4)
        _require_exact_int("XPU controller thread count", self.controller_thread_count, 1)
        _require_exact_int("XPU worker thread count", self.xpu_worker_thread_count, 1)
        _require_exact_int("XPU observation parallelism", self.observation_parallelism, 1)
        _require_exact_int("XPU task queue capacity", self.task_queue_capacity, 1)
        _require_exact_int("XPU torch intra-op threads", self.torch_intraop_thread_count, 1)
        _require_exact_int("XPU torch inter-op threads", self.torch_interop_thread_count, 1)
        if self.tokenizer_parallelism is not False:
            raise InterviewPlanError("Tokenizer parallelism must remain disabled")
        if self.cache_root_policy != XPU_CACHE_ROOT_POLICY_V1:
            raise InterviewPlanError("XPU cache root policy differs")
        if self.target_access_permitted is not False:
            raise InterviewPlanError("XPU cache experiment cannot access targets")
        if self.schema_version != XPU_EMBEDDING_EXPERIMENT_SCHEMA_VERSION:
            raise InterviewPlanError("XPU experiment schema version differs")
        if self.stage != XPU_EXPERIMENT_STAGE:
            raise InterviewPlanError("XPU experiment stage differs")

    @property
    def config_id(self) -> str:
        return _sha256(canonical_json(self.to_mapping()))

    @property
    def device(self) -> str:
        return f"{self.device_type}:{self.device_index}"

    def to_mapping(self) -> dict[str, object]:
        return {
            "cache_root_policy": self.cache_root_policy,
            "controller_thread_count": self.controller_thread_count,
            "deterministic_algorithms": self.deterministic_algorithms,
            "device_index": self.device_index,
            "device_type": self.device_type,
            "execution_seed": self.execution_seed,
            "kobigbird_chunk_batch_size": self.kobigbird_chunk_batch_size,
            "minimum_windows_driver": self.minimum_windows_driver,
            "observation_parallelism": self.observation_parallelism,
            "parent_cpu_cache_id": self.parent_cpu_cache_id,
            "parent_cpu_cache_manifest_sha256": self.parent_cpu_cache_manifest_sha256,
            "parent_encoder_amendment_id": self.parent_encoder_amendment_id,
            "parent_plan_id": self.parent_plan_id,
            "precision": self.precision,
            "required_torch_version": self.required_torch_version,
            "schema_version": self.schema_version,
            "stage": self.stage,
            "target_access_permitted": self.target_access_permitted,
            "task_queue_capacity": self.task_queue_capacity,
            "tokenizer_parallelism": self.tokenizer_parallelism,
            "torch_interop_thread_count": self.torch_interop_thread_count,
            "torch_intraop_thread_count": self.torch_intraop_thread_count,
            "xpu_worker_thread_count": self.xpu_worker_thread_count,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, object]) -> XpuEmbeddingExperimentV1:
        expected = {
            "cache_root_policy",
            "controller_thread_count",
            "deterministic_algorithms",
            "device_index",
            "device_type",
            "execution_seed",
            "kobigbird_chunk_batch_size",
            "minimum_windows_driver",
            "observation_parallelism",
            "parent_cpu_cache_id",
            "parent_cpu_cache_manifest_sha256",
            "parent_encoder_amendment_id",
            "parent_plan_id",
            "precision",
            "required_torch_version",
            "schema_version",
            "stage",
            "target_access_permitted",
            "task_queue_capacity",
            "tokenizer_parallelism",
            "torch_interop_thread_count",
            "torch_intraop_thread_count",
            "xpu_worker_thread_count",
        }
        if set(value) != expected:
            raise InterviewPlanError("XPU experiment fields differ")
        return cls(
            parent_plan_id=str(value["parent_plan_id"]),
            parent_encoder_amendment_id=str(value["parent_encoder_amendment_id"]),
            parent_cpu_cache_id=str(value["parent_cpu_cache_id"]),
            parent_cpu_cache_manifest_sha256=str(value["parent_cpu_cache_manifest_sha256"]),
            required_torch_version=str(value["required_torch_version"]),
            minimum_windows_driver=str(value["minimum_windows_driver"]),
            execution_seed=value["execution_seed"],  # type: ignore[arg-type]
            deterministic_algorithms=value["deterministic_algorithms"],  # type: ignore[arg-type]
            device_type=str(value["device_type"]),
            device_index=value["device_index"],  # type: ignore[arg-type]
            precision=str(value["precision"]),
            kobigbird_chunk_batch_size=value["kobigbird_chunk_batch_size"],  # type: ignore[arg-type]
            controller_thread_count=value["controller_thread_count"],  # type: ignore[arg-type]
            xpu_worker_thread_count=value["xpu_worker_thread_count"],  # type: ignore[arg-type]
            observation_parallelism=value["observation_parallelism"],  # type: ignore[arg-type]
            task_queue_capacity=value["task_queue_capacity"],  # type: ignore[arg-type]
            torch_intraop_thread_count=value["torch_intraop_thread_count"],  # type: ignore[arg-type]
            torch_interop_thread_count=value["torch_interop_thread_count"],  # type: ignore[arg-type]
            tokenizer_parallelism=value["tokenizer_parallelism"],  # type: ignore[arg-type]
            cache_root_policy=str(value["cache_root_policy"]),
            target_access_permitted=value["target_access_permitted"],  # type: ignore[arg-type]
            schema_version=value["schema_version"],  # type: ignore[arg-type]
            stage=str(value["stage"]),
        )


def read_xpu_embedding_experiment(path: Path) -> XpuEmbeddingExperimentV1:
    try:
        content = path.expanduser().resolve(strict=True).read_bytes()
        raw = json.loads(content)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise InterviewPlanError("XPU experiment config is unreadable") from error
    if not isinstance(raw, Mapping):
        raise InterviewPlanError("XPU experiment config must be a JSON object")
    config = XpuEmbeddingExperimentV1.from_mapping(raw)
    if content != canonical_json(config.to_mapping()):
        raise InterviewPlanError("XPU experiment config is not canonical")
    return config


def _driver_parts(value: str) -> tuple[int, int, int, int]:
    parts = value.split(".")
    if len(parts) != 4 or any(not part.isdigit() for part in parts):
        raise InterviewPlanError("Intel graphics driver must have four numeric components")
    return tuple(int(part) for part in parts)  # type: ignore[return-value]


def build_xpu_readiness(
    config: XpuEmbeddingExperimentV1,
    *,
    observed_driver_version: str,
) -> dict[str, object]:
    driver_ok = _driver_parts(observed_driver_version) >= _driver_parts(
        config.minimum_windows_driver
    )
    torch_version = str(torch.__version__)
    torch_build_ok = torch_version == config.required_torch_version
    has_xpu_api = hasattr(torch, "xpu")
    xpu_available = bool(has_xpu_api and torch.xpu.is_available())
    device_count = int(torch.xpu.device_count()) if xpu_available else 0
    device_name = (
        str(torch.xpu.get_device_name(config.device_index))
        if xpu_available and device_count > config.device_index
        else None
    )
    reasons: list[str] = []
    if not driver_ok:
        reasons.append("intel-driver-below-minimum")
    if not torch_build_ok:
        reasons.append("pytorch-xpu-build-mismatch")
    if not xpu_available or device_count <= config.device_index:
        reasons.append("xpu-device-unavailable")
    return {
        "config_id": config.config_id,
        "device_count": device_count,
        "device_name": device_name,
        "driver_ok": driver_ok,
        "minimum_windows_driver": config.minimum_windows_driver,
        "observed_windows_driver": observed_driver_version,
        "ready": not reasons,
        "reasons": reasons,
        "required_torch_version": config.required_torch_version,
        "schema_version": 1,
        "stage": "interview-xpu-readiness",
        "torch_version": torch_version,
        "xpu_available": xpu_available,
    }


def require_xpu_ready(readiness: Mapping[str, object]) -> None:
    if readiness.get("ready") is not True:
        reasons = readiness.get("reasons")
        detail = ", ".join(str(item) for item in reasons) if isinstance(reasons, list) else "unknown"
        raise ModelContractError(f"Intel XPU readiness failed: {detail}")


def configure_host_threads(config: XpuEmbeddingExperimentV1) -> dict[str, object]:
    torch.manual_seed(config.execution_seed)
    torch.xpu.manual_seed_all(config.execution_seed)
    torch.use_deterministic_algorithms(config.deterministic_algorithms)
    torch.set_num_threads(config.torch_intraop_thread_count)
    try:
        torch.set_num_interop_threads(config.torch_interop_thread_count)
    except RuntimeError as error:
        if torch.get_num_interop_threads() != config.torch_interop_thread_count:
            raise ModelContractError("PyTorch inter-op thread policy was already initialized") from error
    if (
        torch.get_num_threads() != config.torch_intraop_thread_count
        or torch.get_num_interop_threads() != config.torch_interop_thread_count
    ):
        raise ModelContractError("PyTorch host thread policy differs")
    return {
        "controller_thread_count": config.controller_thread_count,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "execution_seed": config.execution_seed,
        "observation_parallelism": config.observation_parallelism,
        "task_queue_capacity": config.task_queue_capacity,
        "tokenizer_parallelism": config.tokenizer_parallelism,
        "torch_interop_thread_count": torch.get_num_interop_threads(),
        "torch_intraop_thread_count": torch.get_num_threads(),
        "xpu_worker_thread_count": config.xpu_worker_thread_count,
    }


class SerialXpuTaskExecutor:
    """One controller submits at most one task to one device-owning worker."""

    def __init__(self, *, synchronize: Callable[[], None]) -> None:
        self._controller_ident = threading.get_ident()
        self._synchronize = synchronize
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="osi-xpu")
        self._worker_ident: int | None = None
        self._closed = False
        self._inflight = False
        self._counts: dict[str, int] = {}
        self._seconds: dict[str, float] = {}

    def call(self, role: str, function: Callable[..., _T], *args: object, **kwargs: object) -> _T:
        if threading.get_ident() != self._controller_ident:
            raise ModelContractError("Only the controller thread may submit XPU tasks")
        if self._closed:
            raise ModelContractError("XPU task executor is closed")
        if self._inflight:
            raise ModelContractError("XPU task queue capacity exceeded")
        if not role.strip():
            raise ModelContractError("XPU task role cannot be blank")
        self._inflight = True
        try:
            return self._pool.submit(self._invoke, role, function, args, kwargs).result()
        finally:
            self._inflight = False

    def _invoke(
        self,
        role: str,
        function: Callable[..., _T],
        args: tuple[object, ...],
        kwargs: Mapping[str, object],
    ) -> _T:
        worker_ident = threading.get_ident()
        if self._worker_ident is None:
            self._worker_ident = worker_ident
        elif self._worker_ident != worker_ident:
            raise ModelContractError("XPU tasks escaped the single worker thread")
        started = time.perf_counter()
        result = function(*args, **kwargs)
        self._synchronize()
        elapsed = time.perf_counter() - started
        self._counts[role] = self._counts.get(role, 0) + 1
        self._seconds[role] = self._seconds.get(role, 0.0) + elapsed
        return result

    def stats(self) -> dict[str, object]:
        return {
            "controller_worker_threads_distinct": (
                self._worker_ident is not None and self._worker_ident != self._controller_ident
            ),
            "maximum_inflight_tasks": 1,
            "task_counts": dict(sorted(self._counts.items())),
            "task_seconds": {
                name: round(seconds, 6) for name, seconds in sorted(self._seconds.items())
            },
        }

    def close(self) -> None:
        if not self._closed:
            self._pool.shutdown(wait=True, cancel_futures=False)
            self._closed = True

    def __enter__(self) -> SerialXpuTaskExecutor:
        return self

    def __exit__(self, _type: object, _value: object, _traceback: object) -> None:
        self.close()


class ThreadBoundEncoder(nn.Module):
    """Proxy all encoder forwards through the one XPU worker."""

    def __init__(self, encoder: nn.Module, executor: SerialXpuTaskExecutor, *, role: str) -> None:
        super().__init__()
        self.encoder = encoder
        self._executor = executor
        self._role = role
        self.requires_grad_(False)
        self.eval()

    @property
    def revision(self) -> object:
        return self.encoder.revision  # type: ignore[attr-defined,no-any-return]

    def plan(self, document: object) -> object:
        return self.encoder.plan(document)  # type: ignore[attr-defined,no-any-return]

    def encode(self, inputs: tuple[object, ...]) -> object:
        return self._executor.call(self._role, self.encoder.encode, inputs)  # type: ignore[attr-defined,no-any-return]


def move_and_bind_xpu_runtimes(
    document_runtime: FrozenEncoderRuntime,
    market_runtime: FrozenEncoderRuntime,
    *,
    executor: SerialXpuTaskExecutor,
    config: XpuEmbeddingExperimentV1,
) -> tuple[FrozenEncoderRuntime, FrozenEncoderRuntime]:
    device = torch.device(config.device)

    def move() -> None:
        document_runtime.encoder.to(device=device, dtype=torch.float32)
        market_runtime.encoder.to(device=device, dtype=torch.float32)
        modules = (document_runtime.encoder, market_runtime.encoder)
        if any(module.training for module in modules):
            raise ModelContractError("XPU encoder changed out of evaluation mode")
        parameters = tuple(parameter for module in modules for parameter in module.parameters())
        if not parameters or any(parameter.device.type != "xpu" for parameter in parameters):
            raise ModelContractError("Encoder parameters did not move to Intel XPU")
        if any(parameter.requires_grad or parameter.dtype != torch.float32 for parameter in parameters):
            raise ModelContractError("XPU encoder precision or frozen state differs")

    executor.call("runtime-transfer", move)
    document = FrozenEncoderRuntime(
        encoder=ThreadBoundEncoder(
            document_runtime.encoder,
            executor,
            role="document-encode",
        ),
        identity=document_runtime.identity,
        support_artifacts=document_runtime.support_artifacts,
    )
    market = FrozenEncoderRuntime(
        encoder=ThreadBoundEncoder(
            market_runtime.encoder,
            executor,
            role="market-encode",
        ),
        identity=market_runtime.identity,
        support_artifacts=market_runtime.support_artifacts,
    )
    return document, market


def build_run_receipt(payload: Mapping[str, object]) -> dict[str, object]:
    required = {
        "cache_build_seconds",
        "cache_directory",
        "cache_id",
        "cache_manifest_sha256",
        "cache_spec_id",
        "config_id",
        "cpu_cache_id",
        "cpu_cache_manifest_sha256_after",
        "cpu_cache_manifest_sha256_before",
        "device_name",
        "determinism_audit",
        "document_chunk_batch_size",
        "document_chunk_count",
        "executable_code_sha256",
        "observation_count",
        "parent_encoder_amendment_id",
        "parent_plan_id",
        "precision",
        "preflight_id",
        "scheduler",
        "target_accessed",
        "torch_version",
    }
    if set(payload) != required:
        raise ModelContractError("XPU run receipt fields differ")
    if payload["target_accessed"] is not False:
        raise ModelContractError("XPU run receipt cannot claim target access")
    if payload["cpu_cache_manifest_sha256_before"] != payload["cpu_cache_manifest_sha256_after"]:
        raise ModelContractError("Existing CPU cache changed during the XPU run")
    base = {
        "schema_version": XPU_EMBEDDING_RUN_RECEIPT_SCHEMA_VERSION,
        "stage": XPU_RUN_STAGE,
        **payload,
    }
    return {**base, "run_id": _sha256(canonical_json(base))}
