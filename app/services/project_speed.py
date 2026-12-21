"""Project-only reuse. Index entries reference retained task files, never API keys."""

from __future__ import annotations
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from dataclasses import asdict
from uuid import uuid4

from app.config import config

OPTIONS = "project-options.json"
REPORT = "project-speed.json"
_LOCK = threading.RLock()


def read(path):
    try:
        value = json.loads(path.read_text("utf-8"))
        return value if isinstance(value, dict) else {}
    except (ValueError, OSError):
        return {}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{uuid4().hex}.tmp")
    try:
        tmp.write_text(json.dumps(data, ensure_ascii=False), "utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def log(folder, **values):
    if (folder / OPTIONS).exists():
        with _LOCK:
            try:
                save(folder / REPORT, {**read(folder / REPORT), **values})
            except OSError:
                pass


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def free_memory():
    if os.name != "nt":
        return None
    info = (ctypes.c_ulonglong * 8)()
    info[0] = ctypes.sizeof(info)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(info)):
        return info[2] / 1024**3
    return None


def resources_ready(folder):
    memory = free_memory()
    return (memory is None or memory >= 2) and shutil.disk_usage(
        folder
    ).free >= 2 * 1024**3


def voice_key(params, script):
    from app.services import voice

    model = config.fish_audio.get("model") or voice.FISH_AUDIO_DEFAULT_MODEL
    return digest([script.strip(), params.voice_name, params.voice_rate, model])


def historical_audio(folder, params, script, key):
    # Pre-upgrade tasks have no model stamp. Only consider completed Fish
    # tasks, with their original checkpoint and exact script, voice and rate.
    for candidate in sorted(
        folder.parent.glob("*/audio.mp3"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        old = candidate.parent
        if old == folder or candidate.is_symlink() or old.is_symlink():
            continue
        req = read(old / "task-request.json").get("params", {})
        if (
            req.get("voice_name") != params.voice_name
            or req.get("voice_rate") != params.voice_rate
            or req.get("custom_audio_file")
            or req.get("storyboard_project")
            or req.get("video_script", "").strip() != script.strip()
        ):
            continue
        cp = read(old / "pipeline-checkpoint.json")
        art = cp.get("artifacts", {})
        if (
            cp.get("stage") != "video"
            or art.get("video_script") != script
            or not art.get("sub_maker")
        ):
            continue
        meta = read(old / "project-voice.json")
        if (old / OPTIONS).exists() and meta.get("key") != key:
            continue
        yield candidate, art, meta


def prepare_voice(folder, params, script, *, ahead=False):
    """Single flight per task, including a persistent guard against uncertain paid calls."""
    from app.services import voice, fast_video

    options = read(folder / OPTIONS)
    if (
        not options
        or not voice.is_fish_audio_voice(params.voice_name)
        or params.custom_audio_file
    ):
        return None
    key = voice_key(params, script)
    audio = folder / "audio.mp3"
    marker = folder / "project-voice.json"
    guard = folder / "voice-inflight"
    with _LOCK:
        lock = _VOICE_LOCKS.setdefault(str(folder), threading.Lock())
    with lock:
        start = time.monotonic()
        prior = read(marker)
        if (
            prior.get("key") == key
            and audio.is_file()
            and fast_video._hash_file(str(audio)) == prior["sha256"]
        ):
            return (
                str(audio),
                prior["duration"],
                voice.restore_sub_maker(prior["sub_maker"]),
            )
        if guard.exists():
            raise ValueError(
                "上次配音提交结果未确认，已阻止重复扣费。请检查配音记录后再新建项目批次。"
            )
        if options.get("reuse"):
            for source, art, meta in historical_audio(folder, params, script, key):
                try:
                    maker = voice.restore_sub_maker(art["sub_maker"])
                    duration = voice.get_audio_duration(str(source))
                    if duration <= 0 or abs(duration - art["audio_duration"]) > 1.1:
                        continue
                    if meta and fast_video._hash_file(str(source)) != meta.get(
                        "sha256"
                    ):
                        continue
                    shutil.copyfile(source, audio)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
                alignment = source.with_name("subtitle-alignment.json")
                report = read(alignment).get("report", {})
                dest = folder / alignment.name
                if (
                    report
                    and not report.get("estimated_chunks")
                    and not report.get("estimated_ranges")
                    and not report.get("fallback_reason")
                    and not dest.exists()
                ):
                    try:
                        shutil.copyfile(alignment, dest)
                    except OSError:
                        pass
                origin = "复用历史配音"
                break
            else:
                origin = ""
        else:
            origin = ""
        if not origin:
            if ahead and not options.get("parallel"):
                return None
            guard.touch(exist_ok=False)
            maker = voice.tts(
                text=script,
                voice_name=voice.parse_voice_name(params.voice_name),
                voice_rate=params.voice_rate,
                voice_file=str(audio),
            )
            if maker is None:
                raise ValueError("配音请求未返回有效结果，已阻止自动重复提交")
            duration = voice.get_audio_duration(str(audio))
            if not duration or duration <= 0:
                raise ValueError("配音时长异常，已阻止自动重复提交")
            origin = "并行配音" if ahead else "新配音"
        save(
            marker,
            dict(
                key=key,
                duration=math.ceil(duration),
                sub_maker=voice.serialize_sub_maker(maker),
                sha256=fast_video._hash_file(str(audio)),
            ),
        )
        guard.unlink(missing_ok=True)
        log(folder, voice=origin, voice_s=round(time.monotonic() - start, 2))
        return str(audio), math.ceil(duration), maker


_VOICE_LOCKS = {}


def warm_next(manifest, child, root):
    from app.services import batch_store, task_artifacts
    from app.models.batch import BatchTaskStatus

    if not manifest.settings.get("project_dirs") or not resources_ready(root):
        return
    current = batch_store.read_batch(manifest.batch_id)
    if current.user_paused or current.pause_requested:
        return
    nxt = next(
        (
            t
            for t in current.tasks
            if t.index > child.index and t.status == BatchTaskStatus.GENERATION_QUEUED
        ),
        None,
    )
    if (
        not nxt
        or nxt.generation_attempts
        or batch_store.preflight(current, task_id=nxt.task_id)
    ):
        return
    folder = root / "tasks" / nxt.task_id
    if (folder / "pipeline-checkpoint.json").exists() or (
        folder / "audio.mp3"
    ).exists():
        return
    params = task_artifacts.read_task_request(nxt.task_id)["params"]
    if not params.video_script or len(set(nxt.material_hashes.values())) != len(
        nxt.material_paths
    ):
        return
    latest = batch_store.read_batch(manifest.batch_id)
    if (
        not latest.pause_requested
        and not latest.user_paused
        and any(
            t.task_id == nxt.task_id and t.status == BatchTaskStatus.GENERATION_QUEUED
            for t in latest.tasks
        )
    ):
        prepare_voice(folder, params, params.video_script.strip(), ahead=True)


class ShotCache:
    def __init__(self, folder):
        self.folder = folder
        self.options = read(folder / OPTIONS)
        self.index = folder.parent.parent / "cache" / "project-shots"
        self.hits = 0

    def key(self, spec):
        from app.services import fast_video

        if not self.options:
            return None
        fields = asdict(spec)
        fields["source_path"] = fast_video._hash_file(spec.source_path)
        return self.index / (digest(fields) + ".json")

    def restore(self, key, spec, output, fingerprint):
        from app.services import fast_video

        if not key or not self.options.get("reuse"):
            return None
        entry = read(key)
        if not re.fullmatch(
            r"[a-zA-Z0-9_-]+", entry.get("task", "")
        ) or not re.fullmatch(r"\d+-[a-f0-9]{16}\.mp4", entry.get("file", "")):
            return None
        src = self.folder.parent / entry["task"] / "balanced-segments" / entry["file"]
        if (
            src == output
            or not src.is_file()
            or not src.resolve().is_relative_to(self.folder.parent.resolve())
        ):
            return None
        try:
            if fast_video._hash_file(str(src)) != entry.get("sha256"):
                return None
            media = fast_video.probe_media(str(src))
            if not fast_video._media_matches(spec, media):
                return None
            shutil.copyfile(src, output)
            fast_video._write_metadata_atomic(str(output), fingerprint, media)
            self.hits += 1
            return fast_video.SegmentArtifact(str(output), fingerprint, media)
        except (OSError, ValueError, fast_video.FastVideoUnavailable):
            return None

    def remember(self, key, output):
        from app.services import fast_video

        if key:
            try:
                save(
                    key,
                    dict(
                        task=self.folder.name,
                        file=output.name,
                        sha256=fast_video._hash_file(str(output)),
                    ),
                )
            except OSError:
                pass
