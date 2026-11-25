"""
Tests of the model machine (AC-13 - AC-16): real weights on CUDA.

The GPU is checked by the first line of a test, before any weights: without it the
test fails in seconds and is never skipped, a skipped CUDA test would pass the check
unnoticed (AC-30). The backend libraries are imported inside the tests only, so the
module is collected in the fast environment too.

The environment of the model machine: `uv sync --frozen --no-default-groups --group dev
--extra gpu --extra ultralytics --extra rfdetr --extra grounding-dino --extra tensorrt`.
The weights are downloaded on the first run into the user cache (ARTIFACTS_PATH unset);
the TensorRT test keeps its weights and engines in a directory of its own.
"""

import gc
import os
import time

from contextlib import contextmanager
from importlib.util import find_spec
from pathlib import Path
from typing import Dict, FrozenSet, Iterator, Optional, Set

import pytest

from app.core.backends import Backend, build_backend
from app.core.config import Settings, DETECTION_SETTINGS
from app.core.config.service import ServiceSettings

DATA = Path(__file__).parent / "data" / "smoke"
PERSON_SNAPSHOT = DATA / "person_path.jpg"          # a woman on a path, near and ahead
FURNITURE_SNAPSHOT = DATA / "room_chairs.jpg"       # a meeting room: a table and chairs, no people
FURNITURE: FrozenSet[str] = frozenset({"chair", "table"})

ONNX_MODEL = "rfdetr-nano"
CUDA_PROVIDER = "CUDAExecutionProvider"
TENSORRT_PROVIDER = "TensorrtExecutionProvider"
TENSORRT_CACHE_NAME = "tensorrt"                    # the engine cache inside ARTIFACTS_PATH (MD-3)
ENGINE_SUFFIX = ".engine"

# Open-vocabulary models (MD-1): (MODEL_BACKEND, MODEL_NAME)
OPEN_VOCABULARY_MODELS = [
    ("ultralytics", "yolov8s-worldv2"),
    ("ultralytics", "yoloe-11s-seg"),
    ("grounding_dino", "grounding-dino-tiny"),
    ("grounding_dino", "grounding-dino-base"),
]

# A model of each backend with FP16 on CUDA (MD-2)
HALF_MODELS = [
    ("ultralytics", "yolo11n"),
    ("rfdetr", "rfdetr-nano"),
    ("onnx", ONNX_MODEL),
    ("grounding_dino", "grounding-dino-tiny"),
]


def case_id(case) -> str:
    return f"{case[0]}-{case[1]}"


def require_cuda(onnx: bool = False) -> None:
    """Fails the test without a GPU: torch sees one, or onnxruntime has its CUDA provider for an onnx test."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and not visible.strip():
        pytest.fail("CUDA is not available: CUDA_VISIBLE_DEVICES is empty")

    if onnx:
        import onnxruntime as ort

        if CUDA_PROVIDER not in ort.get_available_providers():
            pytest.fail(f"CUDA is not available: onnxruntime has no {CUDA_PROVIDER}, the 'gpu' profile is required")
        return

    if find_spec("torch") is None:
        pytest.fail("CUDA is not available: torch is not installed, the 'gpu' profile is required")

    import torch

    if not torch.cuda.is_available():
        pytest.fail("CUDA is not available: torch sees no GPU")


@contextmanager
def started(name: str, model: str, artifacts: Optional[Path] = None) -> Iterator[Backend]:
    """A backend on CUDA, warmed up and released after the test: one model in the video memory at a time."""
    # No .env: the test sees the defaults and its own values only
    settings = Settings(_env_file=None, MODEL_BACKEND=name, MODEL_NAME=model, TARGET_PLATFORM="cuda", ARTIFACTS_PATH=artifacts)
    backend = build_backend(settings)
    try:
        backend.warmup()
        yield backend
    finally:
        backend.close()
        del backend
        gc.collect()
        if find_spec("torch") is not None:
            import torch

            torch.cuda.empty_cache()


def use_tensorrt(monkeypatch, enabled: bool) -> None:
    """ONNX_TENSORRT of the onnx backend, whatever the environment says. Called after require_cuda()."""
    from app.core.backends import onnx

    service_settings = ServiceSettings(_env_file=None, ONNX_TENSORRT=enabled)
    monkeypatch.setattr(onnx, "get_service_settings", lambda: service_settings)


def labels_on(backend: Backend, snapshot: Path) -> Set[str]:
    result = backend.find_objects(snapshot.read_bytes(), DETECTION_SETTINGS.CONF, None, DETECTION_SETTINGS.MAX_OBJECTS)
    return {found.label for found in result.objects}


def assert_finds_person_and_furniture(backend: Backend) -> None:
    assert "person" in labels_on(backend, PERSON_SNAPSHOT)

    furniture = labels_on(backend, FURNITURE_SNAPSHOT)
    assert furniture & FURNITURE, f"no chair or table, found: {sorted(furniture)}"
    # No people in the meeting room
    assert "person" not in furniture


def engines(cache: Path) -> Dict[Path, int]:
    """Engine files of the TensorRT cache with their modification times."""
    return {path: path.stat().st_mtime_ns for path in cache.rglob(f"*{ENGINE_SUFFIX}")}


@pytest.mark.model
@pytest.mark.parametrize("name, model", OPEN_VOCABULARY_MODELS, ids=[case_id(case) for case in OPEN_VOCABULARY_MODELS])
def test_open_vocabulary_finds_objects_cuda(name, model):
    require_cuda()

    with started(name, model) as backend:
        assert_finds_person_and_furniture(backend)
        # An open vocabulary takes every class of the service (DET-3)
        assert backend.params()["unsupported_classes"] == []


@pytest.mark.model
@pytest.mark.parametrize("name, model", HALF_MODELS, ids=[case_id(case) for case in HALF_MODELS])
def test_backend_runs_half_cuda(name, model, monkeypatch):
    require_cuda(onnx=name == "onnx")
    if name == "onnx":
        use_tensorrt(monkeypatch, False)

    with started(name, model) as backend:
        assert backend.device == "cuda"
        assert backend.params()["half"] is True
        assert_finds_person_and_furniture(backend)


@pytest.mark.model
def test_onnx_cuda_provider_cuda(monkeypatch):
    require_cuda(onnx=True)
    # The CUDA provider itself is under the test
    use_tensorrt(monkeypatch, False)

    with started("onnx", ONNX_MODEL) as backend:
        # The session itself, not the settings: a fallback to the CPU is a failure (MD-3)
        assert backend.params()["providers"][0] == CUDA_PROVIDER


@pytest.mark.model
def test_onnx_tensorrt_provider_cuda(monkeypatch, tmp_path):
    require_cuda(onnx=True)
    use_tensorrt(monkeypatch, True)
    cache = tmp_path / TENSORRT_CACHE_NAME

    # 1. The first start builds the engine at the warmup
    began = time.perf_counter()
    with started("onnx", ONNX_MODEL, artifacts=tmp_path) as backend:
        first_start = time.perf_counter() - began
        # The CUDA provider instead of TensorRT is a failure too (MD-3)
        assert backend.params()["providers"][0] == TENSORRT_PROVIDER
        assert_finds_person_and_furniture(backend)

    built = engines(cache)
    assert built, f"no TensorRT engine in '{cache}'"

    # 2. The second start loads it from the cache: the same files, not written again
    began = time.perf_counter()
    with started("onnx", ONNX_MODEL, artifacts=tmp_path) as backend:
        second_start = time.perf_counter() - began
        assert backend.params()["providers"][0] == TENSORRT_PROVIDER

    assert engines(cache) == built, "the second start rebuilt the TensorRT engine"
    print(f"TensorRT start: first {first_start:.1f} s, from the cache {second_start:.1f} s")
