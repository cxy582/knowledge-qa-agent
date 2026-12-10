"""视频 / 音频入库：下载 → ffmpeg 抽音频 → ASR 转写 → 带时间戳的文档。

设计要点：
1. 每个文档片段带 ``start_time`` / ``end_time`` / ``timestamp`` 元数据，
   检索命中后可在界面上显示时间并跳转播放，这是视频知识库相对文本的关键差异。
2. ASR 引擎按需加载（faster-whisper），没有视频需要入库时不会拖慢启动。
3. 同时支持外部转写稿注入——WorkBuddy 等上游把转写结果整理成 segments 后，
   直接走同一条文档构造链路，不必重复实现切分与元数据。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import quote, urlparse

from llama_index.core import Document

from ..config import settings

logger = logging.getLogger(__name__)

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".wmv", ".mpeg", ".mpg"}
AUDIO_EXTS = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS

_MODEL_CACHE: dict[tuple[str, str], object] = {}
_GROUP_CHARS = 380          # 每组转写文本的目标字符数
_GROUP_SECONDS = 45.0       # 单组最长跨度，保证时间戳足够精确
_GROUP_MAX_SEGMENTS = 12


def format_ts(seconds: float) -> str:
    """把秒数格式化成 00:12 / 01:02:03。"""
    total = max(0, int(float(seconds or 0)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_ts(value: str) -> float | None:
    """解析 00:12 / 01:02:03 / 12.5 这类时间戳。"""
    text = str(value or "").strip().replace(",", ".")
    if re.fullmatch(r"\d+(?:\.\d+)?", text):
        return float(text)
    parts = text.split(":")
    if len(parts) not in (2, 3) or not all(p.replace(".", "", 1).isdigit() for p in parts):
        return None
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    if len(nums) == 2:
        return nums[0] * 60 + nums[1]
    return nums[0] * 3600 + nums[1] * 60 + nums[2]


def _binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    # Windows 下 pip/安装脚本可能把二进制放在用户目录而非 PATH
    candidate = Path.home() / "bin" / f"{name}.exe"
    return str(candidate) if candidate.exists() else name


def probe_duration(path: Path) -> float | None:
    """用 ffprobe 读取媒体时长（秒）。"""
    try:
        out = subprocess.run(
            [
                _binary("ffprobe"), "-v", "error",
                "-show_entries", "format=duration",
                "-of", "json", str(path),
            ],
            capture_output=True, text=True, timeout=120, check=False,
        )
        return float(json.loads(out.stdout)["format"]["duration"])
    except (OSError, ValueError, KeyError, subprocess.SubprocessError):
        return None


def extract_audio(media_path: Path, cache_dir: Path | None = None) -> Path:
    """把视频转成 16kHz 单声道 wav；输入本身是音频则直接返回。"""
    if media_path.suffix.lower() in AUDIO_EXTS:
        return media_path

    root = cache_dir or (settings.raw_dir / "media" / "_audio")
    root.mkdir(parents=True, exist_ok=True)
    # 同名不同目录时用路径哈希避免互相覆盖
    import hashlib

    digest = hashlib.sha1(str(media_path.resolve()).encode("utf-8")).hexdigest()[:10]
    target = root / f"{media_path.stem}_{digest}.wav"
    if target.exists() and target.stat().st_size > 44:
        return target

    cmd = [
        _binary("ffmpeg"), "-y", "-loglevel", "error",
        "-i", str(media_path), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(target),
    ]
    logger.info("抽取音频：%s → %s", media_path.name, target.name)
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=7200, check=False)
    if result.returncode != 0 or not target.exists():
        raise RuntimeError(f"ffmpeg 抽取音频失败：{result.stderr[-400:] or '未知错误'}")
    return target


def get_model(model_size: str):
    """懒加载并缓存 Whisper 模型，避免每次导入重复下载/初始化。"""
    device = os.getenv("ASR_DEVICE", "cpu")
    compute_type = os.getenv("ASR_COMPUTE_TYPE", "int8")
    key = (model_size, device)
    if key not in _MODEL_CACHE:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "缺少语音识别依赖。请执行：pip install faster-whisper；"
                "或把视频直接发给 WorkBuddy，由它转写后回灌知识库。"
            ) from exc
        cache_root = settings.data_dir / "models" / "whisper"
        cache_root.mkdir(parents=True, exist_ok=True)
        logger.info("加载 ASR 模型 %s（%s/%s），缓存目录 %s", model_size, device, compute_type, cache_root)
        _MODEL_CACHE[key] = WhisperModel(
            model_size, device=device, compute_type=compute_type,
            download_root=str(cache_root),
        )
    return _MODEL_CACHE[key]


def transcribe_audio(
    audio_path: Path,
    model_size: str = "small",
    language: str | None = "zh",
) -> tuple[list[dict], float | None]:
    """转写音频，返回（带时间戳的片段列表, 时长）。"""
    model = get_model(model_size)
    segments, info = model.transcribe(
        str(audio_path),
        language=(language or None),
        beam_size=5,
        vad_filter=True,
    )
    result: list[dict] = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        result.append({"start": float(seg.start), "end": float(seg.end), "text": text})
    duration = getattr(info, "duration", None)
    return result, duration


def parse_timestamped_text(text: str, duration: float | None = None) -> list[dict]:
    """解析上游转写稿：优先识别 [00:12] / 00:12 --> 00:20 / 00:12 文本 三种格式。

    识别不到任何时间戳时，整篇作为一个片段（起点 0），仍然可以入库与检索。
    """
    lines = [ln.strip() for ln in str(text or "").splitlines() if ln.strip()]
    segments: list[dict] = []
    pattern = re.compile(
        r"^\s*(?:\[(\d{1,2}:?\d{2}(?::\d{2})?(?:\.\d+)?)\]"
        r"|(\d{1,2}:?\d{2}(?::\d{2})?(?:\.\d+)?)\s*-->\s*(\d{1,2}:?\d{2}(?::\d{2})?(?:\.\d+)?))\s*(.*)$"
    )
    for raw in lines:
        m = pattern.match(raw)
        if not m:
            if segments:
                segments[-1]["text"] += " " + raw
            continue
        if m.group(1):
            start = parse_ts(m.group(1)) or 0.0
            end = start + 8.0
            body = m.group(4)
        else:
            start = parse_ts(m.group(2)) or 0.0
            end = parse_ts(m.group(3)) or start + 8.0
            body = m.group(4)
        segments.append({"start": start, "end": end, "text": body.strip()})
    if not segments and lines:
        segments = [{"start": 0.0, "end": duration or 0.0, "text": " ".join(lines)}]
    return segments


def media_url_for(path: Path | None) -> str | None:
    """把本地媒体路径转换成界面可访问的 URL（仅允许 raw_dir 内文件）。"""
    if not path:
        return None
    try:
        rel = Path(path).resolve().relative_to(settings.raw_dir.resolve())
    except (ValueError, OSError):
        return None
    return "/media?file=" + quote(rel.as_posix(), safe="/")


def segments_to_documents(
    segments: list[dict],
    *,
    name: str,
    source_type: str = "video",
    source_path: str = "",
    source_url: str | None = None,
    media_path: Path | None = None,
    duration: float | None = None,
    language: str | None = None,
) -> tuple[list[Document], dict]:
    """把转写片段分组包装成 Document，保留每组的时间窗口元数据。"""
    clean = []
    for seg in segments:
        if not isinstance(seg, dict):
            continue
        text = str(seg.get("text") or "").strip()
        if not text:
            continue
        start = float(seg.get("start", seg.get("start_time", 0)) or 0)
        end = float(seg.get("end", seg.get("end_time", start + 5)) or start + 5)
        clean.append({"start": start, "end": max(start, end), "text": text})
    if not clean:
        return [], {"segments": 0, "duration": duration or 0}

    groups: list[list[dict]] = []
    current: list[dict] = []
    for seg in clean:
        current.append(seg)
        span = seg["end"] - current[0]["start"]
        chars = sum(len(s["text"]) for s in current)
        if chars >= _GROUP_CHARS or span >= _GROUP_SECONDS or len(current) >= _GROUP_MAX_SEGMENTS:
            groups.append(current)
            current = []
    if current:
        if groups and sum(len(s["text"]) for s in current) < 80:
            groups[-1].extend(current)  # 尾巴太短就并入上一组
        else:
            groups.append(current)

    media_url = media_url_for(media_path)
    docs: list[Document] = []
    for group in groups:
        start, end = group[0]["start"], group[-1]["end"]
        text = "\n".join(s["text"] for s in group)
        docs.append(
            Document(
                text=text,
                id_=f"media::{name}::{start:.2f}",
                metadata={
                    "source_name": name,
                    "source_path": source_path or str(media_path or source_url or ""),
                    "source_type": source_type,
                    "source_url": source_url or "",
                    "media_path": str(media_path or ""),
                    "media_url": media_url or "",
                    "start_time": round(start, 2),
                    "end_time": round(end, 2),
                    "timestamp": f"{format_ts(start)}–{format_ts(end)}",
                    "duration": round(duration or clean[-1]["end"], 2),
                    "language": language or "",
                },
            )
        )
    return docs, {
        "segments": len(clean),
        "groups": len(docs),
        "duration": round(duration or clean[-1]["end"], 2),
    }


def media_to_documents(
    media_path: Path,
    *,
    model_size: str = "small",
    language: str | None = "zh",
    display_name: str | None = None,
    source_url: str | None = None,
) -> tuple[list[Document], dict]:
    """本地视频/音频 → 文档。"""
    media_path = Path(media_path)
    duration = probe_duration(media_path)
    audio = extract_audio(media_path)
    segments, asr_duration = transcribe_audio(audio, model_size=model_size, language=language)
    return segments_to_documents(
        segments,
        name=display_name or media_path.name,
        source_type="audio" if media_path.suffix.lower() in AUDIO_EXTS else "video",
        source_path=str(media_path),
        source_url=source_url,
        media_path=media_path,
        duration=asr_duration or duration,
        language=language,
    )


def normalize_url(url: str) -> str:
    """把用户粘贴的链接规范化成可下载的 http(s) 地址。

    覆盖常见粘贴方式：
    - 完整链接：https://www.bilibili.com/video/BV1xx411c7mD
    - 省略协议：www.bilibili.com/video/BVxxx、b23.tv/xxxxxx
    - 纯 BV 号：BV1xx411c7mD
    - 被引号 / 尖括号包裹的链接（从浏览器复制时常见）
    """
    raw = str(url or "").strip().strip("'\"“”‘’《》<>[]()")

    # 纯 BV 号 → B 站视频页
    bv = re.fullmatch(r"BV[0-9A-Za-z]{10}", raw, re.IGNORECASE)
    if bv:
        return f"https://www.bilibili.com/video/{bv.group(0)}"

    # 已经带协议
    if re.match(r"^https?://", raw, re.IGNORECASE):
        return raw

    # 省略协议：看起来像域名（含点）就补 https
    if "." in raw:
        return "https://" + raw

    raise ValueError(
        "无法识别的链接，请粘贴完整视频地址（如 "
        "https://www.bilibili.com/video/BV...）、b23.tv 短链或 BV 号"
    )


def fetch_url(url: str, dest_dir: Path | None = None) -> tuple[Path, bool]:
    """下载链接媒体，返回 (本地路径, 是否为直链)。非直链走 yt-dlp。"""
    url = normalize_url(url)
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("仅支持 http / https 链接")

    root = dest_dir or (settings.raw_dir / "media" / "downloaded")
    root.mkdir(parents=True, exist_ok=True)
    is_direct = Path(parsed.path).suffix.lower() in MEDIA_EXTS
    if is_direct:
        import requests

        with requests.get(url, stream=True, timeout=(15, 90)) as resp:
            resp.raise_for_status()
            ctype = resp.headers.get("Content-Type", "")
            if not (ctype.startswith("video/") or ctype.startswith("audio/") or is_direct):
                raise ValueError(f"链接不是媒体文件（Content-Type: {ctype}）")
            suffix = Path(parsed.path).suffix.lower() or ".mp4"
            target = root / f"{abs(hash(url))}{suffix}"
            with target.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1 << 20):
                    if chunk:
                        fh.write(chunk)
        return target, True

    try:
        import yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "视频站点链接需要 yt-dlp：pip install yt-dlp；"
            "或直接把视频文件发给 WorkBuddy 转写后回灌。"
        ) from exc

    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(root / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "socket_timeout": 30,
        "retries": 2,
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "192"}
        ],
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
        filename = ydl.prepare_filename(info) if 'ydl' in locals() else ""
        candidates = sorted(root.glob(f"{info.get('id', '')}.*"), key=lambda p: -p.stat().st_size)
        if not candidates:
            raise RuntimeError("下载完成但找不到媒体文件")
        return candidates[0], False
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"下载视频失败：{exc}") from exc
