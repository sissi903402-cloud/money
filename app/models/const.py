PUNCTUATIONS = [
    "?",
    ",",
    ".",
    "、",
    ";",
    ":",
    "!",
    "…",
    "？",
    "，",
    "。",
    "、",
    "；",
    "：",
    "！",
    "...",
    # 阿拉伯语常用标点也应作为自然断句点，避免脚本文本和 edge-tts
    # 返回的字幕停顿边界不一致，导致后续逐行匹配失败。
    "،",
    "؛",
    "؟",
]

TASK_STATE_FAILED = -1
TASK_STATE_COMPLETE = 1
TASK_STATE_PROCESSING = 4
TASK_STATE_PAUSE_REQUESTED = 5
TASK_STATE_PAUSED = 6
TASK_STATE_ALIGNMENT_REQUIRED = 7
TASK_STATE_GENERATION_BLOCKED = 8

PIPELINE_STAGE_SCRIPT = "script"
PIPELINE_STAGE_TERMS = "terms"
PIPELINE_STAGE_AUDIO = "audio"
PIPELINE_STAGE_SUBTITLE = "subtitle"
PIPELINE_STAGE_TIMELINE = "timeline"
PIPELINE_STAGE_MATERIALS = "materials"
PIPELINE_STAGE_SEGMENTS = "segments"
PIPELINE_STAGE_CONCAT = "concat"
PIPELINE_STAGE_VIDEO = "video"

CROSS_POST_STATE_PENDING = "pending"
CROSS_POST_STATE_PROCESSING = "processing"
CROSS_POST_STATE_COMPLETE = "complete"
CROSS_POST_STATE_FAILED = "failed"

FILE_TYPE_VIDEOS = ["mp4", "mov", "mkv", "webm"]
FILE_TYPE_IMAGES = ["jpg", "jpeg", "png", "bmp"]
