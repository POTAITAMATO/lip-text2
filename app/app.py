"""Gradio web interface for lip-reading system (GRID dataset)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gradio as gr
import numpy as np
import cv2
import tempfile
import os
import logging
import subprocess
from concurrent.futures import ThreadPoolExecutor

# Ensure ffmpeg is on PATH (needed by Gradio 5.x video component)
_ffmpeg_candidates = [
    Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-8.1.1-full_build/bin",
    Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-7.1-full_build/bin",
    Path.home() / "AppData/Local/Microsoft/WinGet/Packages/Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe/ffmpeg-latest-full_build/bin",
    Path("C:/ProgramData/chocolatey/bin"),
    Path("C:/ffmpeg/bin"),
]
_ffmpeg_found = False
for _p in _ffmpeg_candidates:
    exe = _p / "ffmpeg.exe"
    if exe.exists() and str(_p) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ["PATH"]
        _ffmpeg_found = True
        break
if not _ffmpeg_found:
    # Check if already on PATH
    import subprocess
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        _ffmpeg_found = True
    except (subprocess.CalledProcessError, FileNotFoundError):
        pass
if not _ffmpeg_found:
    logger.warning("ffmpeg not found on PATH - video processing may fail")

from config import APP_TITLE, APP_DESCRIPTION, WORD_LIST, MODELS_DIR
from src.predict import LipReader
from src.model import LipReadingModel
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Global lip reader instance
_lip_reader = None
_executor = ThreadPoolExecutor(max_workers=1)


def get_lip_reader():
    """Get or create singleton LipReader instance."""
    global _lip_reader
    if _lip_reader is None:
        _lip_reader = LipReader()
    return _lip_reader


# Word translations for display
WORD_TRANSLATIONS = {
    "bin": "箱子(bin)", "lay": "放置(lay)", "place": "地方(place)", "set": "设置(set)",
    "blue": "蓝色(blue)", "green": "绿色(green)", "red": "红色(red)", "white": "白色(white)",
    "again": "再次(again)", "now": "现在(now)", "please": "请(please)", "soon": "很快(soon)",
    "one": "一(one)", "two": "二(two)", "three": "三(three)", "four": "四(four)",
}


def make_word_list_md():
    """Build word list markdown with Chinese translations."""
    lines = ["### 可识别单词列表\n"]
    for w, t in WORD_TRANSLATIONS.items():
        lines.append(f"- **{t}**")
    return "\n".join(lines)


def convert_to_playable(video_path):
    """Convert video to browser-playable MP4 if needed.

    Opens video with OpenCV (handles any format) and re-encodes
    to MP4 (MPEG-4 Part 2) for browser playback.
    Returns the path to the playable temp file.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return video_path

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        return video_path

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total < 1:
        cap.release()
        return video_path

    tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    out_path = tmp.name
    tmp.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not writer.isOpened():
        cap.release()
        writer.release()
        os.unlink(out_path)
        return video_path

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(frame)

    cap.release()
    writer.release()

    if os.path.getsize(out_path) == 0:
        os.unlink(out_path)
        return video_path

    return out_path


def predict_video(file_input):
    """Predict word from uploaded video file. Returns result_md."""
    if file_input is None:
        return "## 请上传视频"

    # gr.File returns a path string or tempfile object
    if isinstance(file_input, str):
        video_path = file_input
    elif hasattr(file_input, "name"):
        video_path = file_input.name
    else:
        video_path = str(file_input)

    try:
        reader = get_lip_reader()
        word, confidence, all_probs = reader.predict_from_video(video_path)

        if word == "检测失败" or not all_probs:
            diag = diagnose_video(video_path)
            return f"""## 识别失败

### 诊断信息:
{diag}

### 可能的原因:
1. 视频中未检测到人脸 — 请确保视频中有人脸且清晰可见
2. 唇部区域提取失败 — 请正对摄像头
3. 视频格式不兼容

**建议**: 尝试使用较短视频（1-3秒），确保画面清晰、光线充足。"""

        top_words = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:5]
        cn_word = WORD_TRANSLATIONS.get(word, word)
        result_text = f"## 识别结果: **{cn_word}**\n\n置信度: **{confidence:.1%}**\n\n### Top-5 预测:\n"
        for w, p in top_words:
            cn_w = WORD_TRANSLATIONS.get(w, w)
            bar_len = int(p * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            result_text += f"**{cn_w}** {bar} {p:.1%}\n"

        if confidence < 0.5:
            result_text += "\n⚠️ 置信度较低，可能识别不准确。"

        return result_text

    except Exception as e:
        logger.error(f"Prediction error: {e}", exc_info=True)
        return f"错误: {str(e)}"


def diagnose_video(video_path):
    """Diagnose why a video might fail. Returns diagnostic text."""
    import cv2
    lines = []
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return "OpenCV 无法打开此视频文件"
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    lines.append(f"分辨率: {w}x{h}, FPS: {fps:.1f}, 总帧数: {total}")
    if total < 5:
        lines.append("⚠️ 视频太短（少于5帧），唇语识别需要至少1秒的视频")
    # Test face detection on first frame
    ret, frame = cap.read()
    cap.release()
    if ret:
        from src.preprocessing import LipExtractor
        extractor = LipExtractor()
        lip, landmark = extractor.extract_from_frame(frame)
        if lip is not None and landmark is not None:
            lines.append("✅ 第一帧：人脸检测成功，唇部区域已提取")
        elif lip is not None and landmark is None:
            lines.append("⚠️ 第一帧：未检测到人脸，使用中央裁剪区域（效果可能不佳）")
        else:
            lines.append("❌ 第一帧：无法提取任何唇部区域，请确保人脸清晰可见")
        extractor.reset_tracking()
    else:
        lines.append("❌ 无法读取视频的第一帧")
    return "\n".join(lines)


def predict_webcam(video_path):
    """Predict from webcam recording. Returns result_md."""
    if video_path is None:
        return "## 请先录制视频"

    try:
        # Quick diagnostic
        diag = diagnose_video(video_path)

        reader = get_lip_reader()
        word, confidence, all_probs = reader.predict_from_video(video_path)

        if word == "检测失败" or not all_probs:
            return f"""## 识别失败

### 诊断信息:
{diag}

### 可能的原因:
1. 视频中未检测到人脸 — 请对准摄像头，确保光线充足
2. 唇部区域提取失败 — 请正对摄像头，保持面部在画面中央
3. 视频质量过低 — 请使用更高分辨率的摄像头

**建议**: 点击「诊断摄像头」按钮测试摄像头状态。"""

        top_words = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)[:5]
        cn_word = WORD_TRANSLATIONS.get(word, word)
        result_text = f"## 识别结果: **{cn_word}**\n\n置信度: **{confidence:.1%}**\n\n### Top-5 预测:\n"
        for w, p in top_words:
            cn_w = WORD_TRANSLATIONS.get(w, w)
            bar_len = int(p * 30)
            bar = "█" * bar_len + "░" * (30 - bar_len)
            result_text += f"**{cn_w}** {bar} {p:.1%}\n"

        if confidence < 0.5:
            result_text += "\n⚠️ 置信度较低，可能识别不准确。建议调整光线和角度后重试。"

        return result_text

    except Exception as e:
        logger.error(f"Webcam prediction error: {e}", exc_info=True)
        return f"""## 错误: {str(e)}

### 诊断信息:
{diag if 'diag' in dir() else '无法获取诊断信息'}

### 可能的原因:
1. 视频格式不兼容
2. OpenCV 无法读取视频
3. 系统资源不足"""


def diagnose_camera():
    """Test camera and face detection pipeline."""
    try:
        import cv2
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return "❌ 无法打开摄像头。请检查摄像头是否被其他程序占用。"
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return "❌ 摄像头已打开但无法读取画面。"
        h, w = frame.shape[:2]

        from src.preprocessing import LipExtractor
        extractor = LipExtractor()
        lip, landmark = extractor.extract_from_frame(frame)
        extractor.reset_tracking()

        lines = [f"✅ 摄像头正常 | 分辨率: {w}x{h}"]
        if landmark is not None:
            lines.append("✅ 人脸检测成功 — 唇部区域已定位")
        else:
            lines.append("⚠️ 未检测到人脸 — 将在画面中央区域进行估算")
            lines.append("   💡 建议: 正对摄像头，保持光线充足")
        if lip is not None:
            lines.append(f"✅ 唇部区域提取成功 ({lip.shape[0]}x{lip.shape[1]})")
        else:
            lines.append("❌ 唇部区域提取失败")
        return "\n".join(lines)
    except Exception as e:
        return f"❌ 诊断出错: {str(e)}"


def build_app():
    """Build and return the Gradio interface."""

    with gr.Blocks(title=APP_TITLE, theme=gr.themes.Soft()) as app:
        gr.Markdown(make_word_list_md)

        with gr.Tab("📹 上传视频"):
            with gr.Row():
                with gr.Column(scale=1):
                    video_input = gr.File(
                        label="选择视频文件",
                        file_types=["video", ".mp4", ".mpg", ".avi", ".mov", ".mkv"],
                        file_count="single",
                    )
                    with gr.Row():
                        submit_btn = gr.Button("识别", variant="primary", size="lg")
                        clear_btn = gr.Button("清除", size="lg")

                with gr.Column(scale=1):
                    video_output = gr.Markdown(
                        value="## 上传视频后点击「识别」按钮",
                        label="识别结果",
                    )

            submit_btn.click(
                fn=predict_video,
                inputs=video_input,
                outputs=[video_output],
            )
            clear_btn.click(
                fn=lambda: (None, "## 上传视频后点击「识别」按钮"),
                inputs=[],
                outputs=[video_input, video_output],
            )

        with gr.Tab("🎥 摄像头"):
            with gr.Row():
                with gr.Column(scale=1):
                    webcam_input = gr.Video(
                        label="录制视频",
                        sources=["webcam"],
                        format="mp4",
                    )
                    with gr.Row():
                        webcam_btn = gr.Button("识别", variant="primary", size="lg")
                        diag_btn = gr.Button("诊断摄像头", size="lg")

                with gr.Column(scale=1):
                    webcam_output = gr.Markdown(
                        value="## 录制视频后点击「识别」按钮",
                        label="识别结果",
                    )

            webcam_btn.click(
                fn=predict_webcam,
                inputs=webcam_input,
                outputs=webcam_output,
            )
            diag_btn.click(
                fn=diagnose_camera,
                inputs=[],
                outputs=webcam_output,
            )

        with gr.Tab("📊 模型信息"):
            gr.Markdown(f"""
### 模型架构
- **类型**: 3D CNN + Bi-LSTM + Attention
- **可识别词汇**: {len(WORD_LIST)} 个英语单词 (GRID 数据集)
- **输入**: 灰度唇部 ROI 序列 (64×128)

### 使用说明
1. **上传视频**: 上传一段 1-2 秒的短视频，画面中有人说出词汇表中的单词
2. **摄像头**: 录制自己说单词的视频，即时识别
3. 系统会检测人脸、提取唇部区域、然后分类识别单词

### 提升识别准确率的技巧
1. **光线充足**: 确保面部光线均匀，避免背光或阴影
2. **正对摄像头**: 正面朝向摄像头，不要侧脸
3. **清晰的发音**: 清楚地说出单词，口型到位
4. **合适的距离**: 面部占画面的 1/3 到 1/2
5. **简短录制**: 每次只录 1-2 秒（一个单词）
            """)

    return app


app = build_app()

if __name__ == "__main__":
    app.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False,
    )
