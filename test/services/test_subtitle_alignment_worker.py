import multiprocessing
import queue
import sys
import time
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, call

from app.services import subtitle_alignment_worker as worker
from app.services.subtitle_alignment import AlignmentSettings, TimedToken
from app.services.subtitle_alignment_chunks import AudioChunk


def _settings(**changes) -> AlignmentSettings:
    values = AlignmentSettings().__dict__ | changes
    return AlignmentSettings(**values)


class FakeWhisperModel:
    def __init__(self, model_path, **kwargs):
        self.model_path = model_path
        self.init_kwargs = kwargs
        self.transcribe_kwargs = None
        self.encode_calls = []

    def encode(self, features):
        self.encode_calls.append(features.shape)
        return object()

    def transcribe(self, audio_file, **kwargs):
        self.transcribe_kwargs = kwargs
        word = SimpleNamespace(word=" 原文", start=0.1, end=0.8, probability=0.95)
        segment = SimpleNamespace(words=[word])
        info = SimpleNamespace(language="zh", language_probability=0.99)
        return [segment], info


class FakeQueue:
    def __init__(self, items=()):
        self.items = deque(items)
        self.put_items = []
        self.get_calls = 0
        self.get_timeouts = []
        self.raise_empty = False
        self.closed = False

    def put(self, item):
        self.put_items.append(item)

    def get(self, timeout=None):
        self.get_calls += 1
        self.get_timeouts.append(timeout)
        if self.raise_empty or not self.items:
            raise queue.Empty
        return self.items.popleft()

    def get_nowait(self):
        if not self.items:
            raise queue.Empty
        return self.items.popleft()

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self, alive=True):
        self.alive = alive
        self.start_calls = 0
        self.terminate_calls = 0
        self.join_calls = 0
        self.join_timeouts = []
        self.daemon = False

    def start(self):
        self.start_calls += 1
        self.alive = True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.terminate_calls += 1
        self.alive = False

    def join(self, timeout=None):
        self.join_calls += 1
        self.join_timeouts.append(timeout)


class FakeThread:
    created = []

    def __init__(self, *, target, args, name, daemon):
        self.target = target
        self.args = args
        self.name = name
        self.daemon = daemon
        self.start_calls = 0
        self.alive = False
        self.__class__.created.append(self)

    def start(self):
        self.start_calls += 1
        self.alive = True

    def is_alive(self):
        return self.alive


class FakeContext:
    def __init__(self):
        self.queues = []
        self.process = FakeProcess(alive=False)

    def Queue(self):
        queue_object = FakeQueue()
        self.queues.append(queue_object)
        return queue_object

    def Process(self, **_kwargs):
        return self.process


def _ready_client() -> worker.AlignmentWorkerClient:
    client = worker.AlignmentWorkerClient(thread_factory=FakeThread)
    client._process = FakeProcess()
    client._settings_fingerprint = worker._settings_fingerprint(_settings())
    client._ready = True
    client._request_queue = FakeQueue()
    client._result_queue = FakeQueue()
    client._ready_queue = FakeQueue()
    return client


def test_worker_loads_base_cuda_int8_float16_and_requests_word_timestamps(
    monkeypatch,
):
    monkeypatch.setattr(worker, "WhisperModel", FakeWhisperModel)
    loaded = worker._load_model(_settings())

    response = worker._transcribe_once(
        "audio.mp3", "确认过的口播", _settings(), model=loaded
    )

    assert loaded.model_path.endswith("base")
    assert loaded.init_kwargs == {
        "device": "cuda",
        "compute_type": "int8_float16",
    }
    assert loaded.transcribe_kwargs["word_timestamps"] is True
    assert loaded.transcribe_kwargs["vad_filter"] is True
    assert loaded.transcribe_kwargs["language"] == "zh"
    assert loaded.transcribe_kwargs["task"] == "transcribe"
    assert loaded.transcribe_kwargs["condition_on_previous_text"] is False
    assert loaded.transcribe_kwargs["initial_prompt"] is None
    assert response.tokens == (TimedToken(" 原文", 0.1, 0.8, 0.95),)


def test_chunk_request_forces_chinese_and_bounded_clip(monkeypatch):
    monkeypatch.setattr(worker, "WhisperModel", FakeWhisperModel)
    loaded = worker._load_model(_settings())

    worker._transcribe_once(
        "audio.mp3",
        "",
        _settings(),
        model=loaded,
        clip_start=29.0,
        clip_end=61.0,
    )

    assert loaded.transcribe_kwargs["language"] == "zh"
    assert loaded.transcribe_kwargs["task"] == "transcribe"
    assert loaded.transcribe_kwargs["condition_on_previous_text"] is False
    assert loaded.transcribe_kwargs["clip_timestamps"] == [29.0, 61.0]


def test_chunk_token_times_are_clamped_to_global_audio_bounds():
    word = SimpleNamespace(word=" 时间", start=28.5, end=62.0, probability=0.9)
    model = SimpleNamespace(
        transcribe=Mock(
            return_value=(
                [SimpleNamespace(words=[word])],
                SimpleNamespace(language="zh", language_probability=0.99),
            )
        )
    )

    response = worker._transcribe_once(
        "audio.mp3",
        "",
        _settings(),
        model=model,
        clip_start=29.0,
        clip_end=61.0,
    )

    assert response.tokens == (TimedToken(" 时间", 29.0, 61.0, 0.9),)


def test_worker_ignores_long_script_prompt_to_avoid_slow_prompt_conditioning(monkeypatch):
    monkeypatch.setattr(worker, "WhisperModel", FakeWhisperModel)
    loaded = worker._load_model(_settings())
    script = "确认过的长口播" * 100

    worker._transcribe_once("audio.mp3", script, _settings(), model=loaded)

    assert loaded.transcribe_kwargs["initial_prompt"] is None


def test_wait_until_ready_polls_until_model_reports_ready(monkeypatch):
    client = worker.AlignmentWorkerClient(thread_factory=FakeThread)
    client._process = FakeProcess()
    client._settings_fingerprint = worker._settings_fingerprint(_settings())
    client._ready_queue = FakeQueue()
    sleeps = []

    def make_ready(delay):
        sleeps.append(delay)
        client._ready_queue.items.append(("ready", ""))

    monkeypatch.setattr(worker.time, "sleep", make_ready)

    response = client.wait_until_ready(_settings(), 0.2)

    assert response.failure_reason == ""
    assert sleeps
    assert client.is_ready(_settings()) is True


def test_wait_until_ready_returns_explicit_model_startup_failure():
    client = worker.AlignmentWorkerClient(thread_factory=FakeThread)
    client._process = FakeProcess()
    client._settings_fingerprint = worker._settings_fingerprint(_settings())
    client._ready_queue = FakeQueue(items=[("error", "RuntimeError: CUDA unavailable")])

    response = client.wait_until_ready(_settings(), 0.2)

    assert response.failure_reason == "model_unavailable:RuntimeError: CUDA unavailable"


class RejectingTimedLock:
    def __init__(self):
        self.timeouts = []

    def acquire(self, *, timeout):
        self.timeouts.append(timeout)
        return False

    def release(self):
        raise AssertionError("an unacquired lock must not be released")


def test_queue_timeout_is_reported_without_consuming_inference_budget():
    client = _ready_client()
    lock = RejectingTimedLock()
    client._request_lock = lock

    response = client.request_tokens(
        "audio.mp3",
        "文案",
        _settings(),
        timeout_seconds=1.0,
        queue_timeout_seconds=0.03,
    )

    assert response.failure_reason == "queue_timeout"
    assert 0 < lock.timeouts[0] <= 0.03
    assert client._request_queue.put_items == []


class DelayedAcceptingLock:
    def acquire(self, *, timeout):
        time.sleep(0.02)
        return True

    def release(self):
        return None


def test_successful_queue_wait_does_not_reduce_asr_result_timeout():
    client = _ready_client()
    client._request_lock = DelayedAcceptingLock()
    response = worker.WorkerResponse(
        tokens=(TimedToken("正确", 0.0, 0.5),), elapsed_seconds=0.1
    )
    client._result_queue.items.append(("wanted", response))
    original_uuid4 = worker.uuid.uuid4
    worker.uuid.uuid4 = lambda: SimpleNamespace(hex="wanted")
    try:
        actual = client.request_tokens(
            "audio.mp3",
            "文案",
            _settings(),
            timeout_seconds=0.5,
            queue_timeout_seconds=0.1,
        )
    finally:
        worker.uuid.uuid4 = original_uuid4

    assert actual == response
    assert client._result_queue.get_timeouts[0] >= 0.49


def test_timeout_terminates_worker_and_discards_late_result(monkeypatch):
    client = _ready_client()
    process = client._process
    client._result_queue.raise_empty = True
    prepare = Mock()
    monkeypatch.setattr(client, "prepare_async", prepare)

    response = client.request_tokens("audio.mp3", "文案", _settings(), 0.01)

    assert response.failure_reason == "asr_timeout"
    assert process.terminate_calls == 1
    assert process.join_calls == 1
    assert process.join_timeouts == [0]
    assert client._process is None
    prepare.assert_called_once_with(_settings())


def test_chunk_timeout_recycles_worker_without_poisoning_next_chunk(monkeypatch):
    client = _ready_client()
    client._result_queue.raise_empty = True
    monkeypatch.setattr(client, "prepare_async", Mock())
    chunk = AudioChunk(1, 30.0, 60.0, 29.0, 61.0, "a" * 64)

    timed_out = client.request_chunk_tokens(
        "audio.mp3", chunk, _settings(), timeout_seconds=0.01
    )

    assert timed_out.failure_reason == "asr_timeout"
    client._process = FakeProcess()
    client._settings_fingerprint = worker._settings_fingerprint(_settings())
    client._ready = True
    client._request_queue = FakeQueue()
    expected = worker.WorkerResponse(tokens=(TimedToken("继续", 31.0, 31.5),))
    client._result_queue = FakeQueue(items=[("next", expected)])
    client._ready_queue = FakeQueue()
    monkeypatch.setattr(worker.uuid, "uuid4", lambda: SimpleNamespace(hex="next"))

    actual = client.request_chunk_tokens(
        "audio.mp3", chunk, _settings(), timeout_seconds=1.0
    )

    assert actual == expected
    assert client._request_queue.put_items == [
        ("next", "audio.mp3", "", 29.0, 61.0)
    ]


def test_mismatched_request_id_is_discarded(monkeypatch):
    client = _ready_client()
    expected = worker.WorkerResponse(
        tokens=(TimedToken("正确", 0.0, 0.5),), elapsed_seconds=0.1
    )
    client._result_queue.items.extend(
        [("stale", worker.WorkerResponse(failure_reason="old")), ("wanted", expected)]
    )
    monkeypatch.setattr(worker.uuid, "uuid4", lambda: SimpleNamespace(hex="wanted"))

    response = client.request_tokens("audio.mp3", "文案", _settings(), 1.0)

    assert response == expected
    assert client._result_queue.get_calls == 2


def test_model_initialization_error_is_reported_without_processing_requests(
    monkeypatch,
):
    ready_queue = FakeQueue()
    request_queue = FakeQueue(items=[None])
    result_queue = FakeQueue()
    monkeypatch.setattr(
        worker, "_load_model", Mock(side_effect=RuntimeError("CUDA unavailable"))
    )

    worker._worker_main(
        request_queue, result_queue, ready_queue, _settings().__dict__
    )

    assert ready_queue.put_items == [("error", "RuntimeError: CUDA unavailable")]
    assert result_queue.put_items == []


def test_worker_reports_ready_only_after_model_warmup(monkeypatch):
    model = FakeWhisperModel("base")
    ready_queue = FakeQueue()
    request_queue = FakeQueue(items=[None])
    monkeypatch.setattr(worker, "_load_model", Mock(return_value=model))

    worker._worker_main(
        request_queue, FakeQueue(), ready_queue, _settings().__dict__
    )

    assert model.encode_calls == [(80, 3000)]
    assert ready_queue.put_items == [("ready", "")]


def test_windows_cuda_runtime_preloads_cublas_dependencies(monkeypatch, tmp_path):
    dll_dir = tmp_path / "nvidia" / "cublas" / "bin"
    dll_dir.mkdir(parents=True)
    for name in ("cublasLt64_12.dll", "cublas64_12.dll"):
        (dll_dir / name).write_bytes(b"dll")
    load = Mock(side_effect=["lt-handle", "cublas-handle"])
    monkeypatch.setattr(worker, "_cuda_dll_directory", lambda: dll_dir)
    monkeypatch.setattr(worker.os, "name", "nt")
    monkeypatch.setattr(worker, "_load_windows_dll", load)
    worker._CUDA_DLL_HANDLES.clear()

    worker._configure_cuda_runtime(_settings())

    assert load.call_args_list == [
        call(str(dll_dir / "cublasLt64_12.dll")),
        call(str(dll_dir / "cublas64_12.dll")),
    ]
    assert worker._CUDA_DLL_HANDLES == ["lt-handle", "cublas-handle"]


def test_failed_fingerprint_is_not_retried_until_settings_change():
    FakeThread.created.clear()
    client = worker.AlignmentWorkerClient(thread_factory=FakeThread)
    client._failed_fingerprint = worker._settings_fingerprint(_settings())

    client.prepare_async(_settings())
    client.prepare_async(_settings(model_size="small"))

    assert len(FakeThread.created) == 1
    assert FakeThread.created[0].args == (_settings(model_size="small"),)
    assert FakeThread.created[0].start_calls == 1


def test_starting_changed_settings_recycles_existing_process():
    context = FakeContext()
    client = worker.AlignmentWorkerClient(
        context=context, thread_factory=FakeThread
    )
    old_process = FakeProcess()
    client._process = old_process
    client._settings_fingerprint = worker._settings_fingerprint(_settings())
    client._request_queue = FakeQueue()
    client._result_queue = FakeQueue()
    client._ready_queue = FakeQueue()

    client._start_worker(_settings(model_size="small"))

    assert old_process.terminate_calls == 1
    assert old_process.join_calls == 1
    assert client._process is context.process


def test_import_has_no_worker_process_side_effect():
    assert worker._client._process is None
    assert worker._client._starter is None


def test_spawn_safe_start_does_not_import_streamlit_host_entry(tmp_path):
    crashing_entry = tmp_path / "crashing_streamlit_entry.py"
    crashing_entry.write_text("raise SystemExit(23)\n", encoding="utf-8")
    main_module = sys.modules["__main__"]
    original_file = getattr(main_module, "__file__", None)
    original_spec = getattr(main_module, "__spec__", None)
    process = multiprocessing.get_context("spawn").Process(
        target=time.sleep,
        args=(0,),
    )

    main_module.__file__ = str(crashing_entry)
    main_module.__spec__ = None
    try:
        worker.start_process_spawn_safe(process)
        process.join(timeout=10)
    finally:
        main_module.__spec__ = original_spec
        if original_file is None:
            delattr(main_module, "__file__")
        else:
            main_module.__file__ = original_file

    assert process.exitcode == 0
