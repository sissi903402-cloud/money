import ctypes
import math
import multiprocessing
import os
import queue
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from loguru import logger

try:
    from faster_whisper import WhisperModel
except ImportError:
    WhisperModel = None

from app.services.subtitle_alignment import AlignmentSettings
from app.services.subtitle_alignment_chunks import AudioChunk, TimedToken
from app.utils import utils


_CUDA_DLL_HANDLES = []
_CUDA_DLL_DIRECTORY_HANDLES = []


def start_process_spawn_safe(process) -> None:
    """Start a spawned process without re-running the Streamlit entry module."""
    main_module = sys.modules.get("__main__")
    if main_module is None:
        process.start()
        return

    missing = object()
    original_file = getattr(main_module, "__file__", missing)
    bootstrap_file = Path(__file__).with_name("multiprocessing_bootstrap.py")
    main_module.__file__ = os.fspath(bootstrap_file)
    try:
        process.start()
    finally:
        if original_file is missing:
            delattr(main_module, "__file__")
        else:
            main_module.__file__ = original_file


@dataclass(frozen=True)
class WorkerResponse:
    tokens: tuple[TimedToken, ...] = ()
    elapsed_seconds: float = 0.0
    failure_reason: str = ""


def _coerce_settings(
    settings: AlignmentSettings | dict[str, object]
) -> AlignmentSettings:
    if isinstance(settings, AlignmentSettings):
        return settings
    return AlignmentSettings.from_mapping(settings)


def _settings_fingerprint(settings: AlignmentSettings) -> tuple[str, str, str]:
    return settings.model_size, settings.device, settings.compute_type


def _resolve_model_path(settings: AlignmentSettings) -> str:
    local_path = Path(utils.root_dir()) / "models" / f"whisper-{settings.model_size}"
    if local_path.is_dir() and (local_path / "model.bin").is_file():
        return os.fspath(local_path)
    return settings.model_size


def _cuda_dll_directory() -> Path:
    return (
        Path(os.sys.prefix)
        / "Lib"
        / "site-packages"
        / "nvidia"
        / "cublas"
        / "bin"
    )


def _load_windows_dll(dll_file: str):
    return ctypes.WinDLL(dll_file)


def _configure_cuda_runtime(settings: AlignmentSettings) -> None:
    if settings.device != "cuda" or os.name != "nt":
        return
    candidate = _cuda_dll_directory()
    if not candidate.is_dir():
        return
    os.environ["PATH"] = os.fspath(candidate) + os.pathsep + os.environ.get(
        "PATH", ""
    )
    if hasattr(os, "add_dll_directory"):
        _CUDA_DLL_DIRECTORY_HANDLES.append(
            os.add_dll_directory(os.fspath(candidate))
        )
    for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
        dll_file = candidate / name
        if dll_file.is_file():
            _CUDA_DLL_HANDLES.append(_load_windows_dll(os.fspath(dll_file)))


def _load_model(settings: AlignmentSettings | dict[str, object]):
    resolved = _coerce_settings(settings)
    if WhisperModel is None:
        raise RuntimeError("faster_whisper is not available")
    _configure_cuda_runtime(resolved)
    return WhisperModel(
        _resolve_model_path(resolved),
        device=resolved.device,
        compute_type=resolved.compute_type,
    )


def _warm_up_model(model) -> None:
    feature_size = int(getattr(model, "feature_size", 80))
    model.encode(np.zeros((feature_size, 3000), dtype=np.float32))


def _transcribe_once(
    audio_file: str,
    script: str,
    settings: AlignmentSettings | dict[str, object],
    *,
    model,
    clip_start: float | None = None,
    clip_end: float | None = None,
) -> WorkerResponse:
    _coerce_settings(settings)
    if (clip_start is None) != (clip_end is None):
        raise ValueError("clip start and end must be provided together")
    if clip_start is not None and not (
        math.isfinite(clip_start)
        and math.isfinite(clip_end)
        and 0 <= clip_start < clip_end
    ):
        raise ValueError("invalid recognition clip bounds")
    started = time.monotonic()
    transcribe_options = {
        "language": "zh",
        "task": "transcribe",
        "beam_size": 5,
        "word_timestamps": True,
        "condition_on_previous_text": False,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 300},
        # The script is only used after ASR to map timing anchors back to the
        # user's exact text. Feeding a multi-minute script into Whisper as an
        # initial prompt made Chinese recognition slower and less accurate in
        # real task benchmarks, so recognition must remain audio-grounded.
        "initial_prompt": None,
    }
    if clip_start is not None:
        transcribe_options["clip_timestamps"] = [clip_start, clip_end]
    segments, _ = model.transcribe(audio_file, **transcribe_options)
    tokens: list[TimedToken] = []
    for segment in segments:
        for word in getattr(segment, "words", None) or ():
            start = float(word.start)
            end = float(word.end)
            if clip_start is not None:
                start = max(start, clip_start)
                end = min(end, clip_end)
            if not (
                math.isfinite(start)
                and math.isfinite(end)
                and start >= 0
                and end > start
            ):
                continue
            probability = getattr(word, "probability", None)
            probability = (
                float(probability)
                if probability is not None and math.isfinite(float(probability))
                else None
            )
            tokens.append(
                TimedToken(str(word.word), start, end, probability)
            )
    return WorkerResponse(
        tokens=tuple(tokens),
        elapsed_seconds=time.monotonic() - started,
    )


def _worker_main(request_queue, result_queue, ready_queue, settings_payload):
    try:
        settings = _coerce_settings(settings_payload)
        model = _load_model(settings)
        _warm_up_model(model)
    except Exception as exc:
        ready_queue.put(("error", f"{type(exc).__name__}: {exc}"))
        return
    ready_queue.put(("ready", ""))
    while True:
        request = request_queue.get()
        if request is None:
            return
        request_id, audio_file, script, clip_start, clip_end = request
        try:
            response = _transcribe_once(
                audio_file,
                script,
                settings,
                model=model,
                clip_start=clip_start,
                clip_end=clip_end,
            )
        except Exception as exc:
            response = WorkerResponse(
                failure_reason=f"asr_failed:{type(exc).__name__}"
            )
        result_queue.put((request_id, response))


class AlignmentWorkerClient:
    def __init__(
        self,
        *,
        context=None,
        thread_factory: Callable[..., threading.Thread] = threading.Thread,
    ):
        self._context = context or multiprocessing.get_context("spawn")
        self._thread_factory = thread_factory
        self._state_lock = threading.RLock()
        self._request_lock = threading.Lock()
        self._process = None
        self._request_queue = None
        self._result_queue = None
        self._ready_queue = None
        self._starter = None
        self._settings_fingerprint = None
        self._failed_fingerprint = None
        self._failure_reason = ""
        self._ready = False

    def _starter_is_alive(self) -> bool:
        return self._starter is not None and self._starter.is_alive()

    def _matches_live_process(self, settings: AlignmentSettings) -> bool:
        return (
            self._process is not None
            and self._process.is_alive()
            and self._settings_fingerprint == _settings_fingerprint(settings)
        )

    def prepare_async(self, settings: AlignmentSettings) -> None:
        fingerprint = _settings_fingerprint(settings)
        with self._state_lock:
            if (
                self._failed_fingerprint == fingerprint
                or self._matches_live_process(settings)
                or self._starter_is_alive()
            ):
                return
            self._starter = self._thread_factory(
                target=self._start_worker,
                args=(settings,),
                name="subtitle-alignment-prepare",
                daemon=True,
            )
            self._starter.start()

    def _start_worker(self, settings: AlignmentSettings) -> None:
        fingerprint = _settings_fingerprint(settings)
        try:
            with self._state_lock:
                if self._process is not None:
                    self._stop_process()
            request_queue = self._context.Queue()
            result_queue = self._context.Queue()
            ready_queue = self._context.Queue()
            process = self._context.Process(
                target=_worker_main,
                args=(
                    request_queue,
                    result_queue,
                    ready_queue,
                    asdict(settings),
                ),
                name="subtitle-alignment-worker",
            )
            process.daemon = True
            with self._state_lock:
                self._request_queue = request_queue
                self._result_queue = result_queue
                self._ready_queue = ready_queue
                self._process = process
                self._settings_fingerprint = fingerprint
                self._failure_reason = ""
                self._ready = False
            start_process_spawn_safe(process)
        except Exception:
            with self._state_lock:
                self._failed_fingerprint = fingerprint
                self._ready = False

    def _drain_ready_queue(self) -> None:
        if self._ready_queue is None:
            return
        while True:
            try:
                status, message = self._ready_queue.get_nowait()
            except queue.Empty:
                return
            if status == "ready":
                self._ready = True
                self._failed_fingerprint = None
                self._failure_reason = ""
            elif status == "error":
                self._failed_fingerprint = self._settings_fingerprint
                self._failure_reason = " ".join(str(message).split())[:240]
                logger.warning(
                    "subtitle alignment model unavailable: {}",
                    self._failure_reason,
                )
                self._ready = False
                self._stop_process()
                return

    def is_ready(self, settings: AlignmentSettings) -> bool:
        with self._state_lock:
            self._drain_ready_queue()
            return self._ready and self._matches_live_process(settings)

    def wait_until_ready(
        self, settings: AlignmentSettings, timeout_seconds: float
    ) -> WorkerResponse:
        if self.is_ready(settings):
            return WorkerResponse()
        self.prepare_async(settings)
        deadline = time.monotonic() + max(0.0, float(timeout_seconds))
        while True:
            if self.is_ready(settings):
                return WorkerResponse()
            with self._state_lock:
                if self._failure_reason:
                    return WorkerResponse(
                        failure_reason=f"model_unavailable:{self._failure_reason}"
                    )
                process = self._process
                if (
                    process is not None
                    and not process.is_alive()
                    and not self._starter_is_alive()
                ):
                    return WorkerResponse(
                        failure_reason="model_unavailable:process_exited"
                    )
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return WorkerResponse(failure_reason="model_ready_timeout")
            time.sleep(min(0.05, remaining))

    @staticmethod
    def _close_queue(queue_object) -> None:
        if queue_object is None:
            return
        try:
            queue_object.close()
        except (AttributeError, OSError, ValueError):
            pass

    def _stop_process(self, *, join_timeout: float = 1.0) -> None:
        process = self._process
        if process is not None:
            try:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=join_timeout)
            except (AttributeError, OSError, ValueError):
                pass
        self._close_queue(self._request_queue)
        self._close_queue(self._result_queue)
        self._close_queue(self._ready_queue)
        self._process = None
        self._request_queue = None
        self._result_queue = None
        self._ready_queue = None
        self._settings_fingerprint = None
        self._ready = False

    def _recycle_timed_out_worker(self) -> None:
        with self._state_lock:
            self._stop_process(join_timeout=0)

    def request_tokens(
        self,
        audio_file: str,
        script: str,
        settings: AlignmentSettings,
        timeout_seconds: float,
        ready_timeout_seconds: float = 120.0,
        queue_timeout_seconds: float = 600.0,
    ) -> WorkerResponse:
        return self._request_tokens(
            audio_file,
            script,
            settings,
            timeout_seconds,
            ready_timeout_seconds,
            queue_timeout_seconds,
        )

    def request_chunk_tokens(
        self,
        audio_file: str,
        chunk: AudioChunk,
        settings: AlignmentSettings,
        timeout_seconds: float,
        ready_timeout_seconds: float = 120.0,
        queue_timeout_seconds: float = 600.0,
    ) -> WorkerResponse:
        return self._request_tokens(
            audio_file,
            "",
            settings,
            timeout_seconds,
            ready_timeout_seconds,
            queue_timeout_seconds,
            clip_start=chunk.context_start,
            clip_end=chunk.context_end,
        )

    def _request_tokens(
        self,
        audio_file: str,
        script: str,
        settings: AlignmentSettings,
        timeout_seconds: float,
        ready_timeout_seconds: float,
        queue_timeout_seconds: float,
        *,
        clip_start: float | None = None,
        clip_end: float | None = None,
    ) -> WorkerResponse:
        readiness = self.wait_until_ready(settings, ready_timeout_seconds)
        if readiness.failure_reason:
            return readiness
        if not self._request_lock.acquire(
            timeout=max(0.001, float(queue_timeout_seconds))
        ):
            return WorkerResponse(failure_reason="queue_timeout")
        request_id = uuid.uuid4().hex
        try:
            if not self.is_ready(settings):
                if self._failure_reason:
                    return WorkerResponse(
                        failure_reason=f"model_unavailable:{self._failure_reason}"
                    )
                return WorkerResponse(failure_reason="model_not_ready")
            deadline = time.monotonic() + max(0.001, float(timeout_seconds))
            self._request_queue.put(
                (request_id, audio_file, script, clip_start, clip_end)
            )
            try:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise queue.Empty
                    received_id, response = self._result_queue.get(
                        timeout=remaining
                    )
                    if received_id == request_id:
                        return response
            except queue.Empty:
                self._recycle_timed_out_worker()
                self.prepare_async(settings)
                return WorkerResponse(failure_reason="asr_timeout")
        finally:
            self._request_lock.release()

    def shutdown(self) -> None:
        with self._state_lock:
            if self._request_queue is not None and self._process is not None:
                try:
                    self._request_queue.put(None)
                    self._process.join(timeout=1)
                except (AttributeError, OSError, ValueError):
                    pass
            self._stop_process()
            self._failed_fingerprint = None
            self._failure_reason = ""
            self._starter = None


_client = AlignmentWorkerClient()


def prepare_async(settings: AlignmentSettings) -> None:
    _client.prepare_async(settings)


def is_ready(settings: AlignmentSettings) -> bool:
    return _client.is_ready(settings)


def wait_until_ready(
    settings: AlignmentSettings, timeout_seconds: float
) -> WorkerResponse:
    return _client.wait_until_ready(settings, timeout_seconds)


def request_tokens(
    audio_file: str,
    script: str,
    settings: AlignmentSettings,
    timeout_seconds: float,
    ready_timeout_seconds: float = 120.0,
    queue_timeout_seconds: float = 600.0,
) -> WorkerResponse:
    return _client.request_tokens(
        audio_file,
        script,
        settings,
        timeout_seconds,
        ready_timeout_seconds,
        queue_timeout_seconds,
    )


def request_chunk_tokens(
    audio_file: str,
    chunk: AudioChunk,
    settings: AlignmentSettings,
    timeout_seconds: float,
    ready_timeout_seconds: float = 120.0,
    queue_timeout_seconds: float = 600.0,
) -> WorkerResponse:
    return _client.request_chunk_tokens(
        audio_file,
        chunk,
        settings,
        timeout_seconds,
        ready_timeout_seconds,
        queue_timeout_seconds,
    )


def shutdown_for_tests() -> None:
    _client.shutdown()
