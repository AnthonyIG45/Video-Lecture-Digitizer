import json
import os
import shutil
import wave
from pathlib import Path
import numpy as np
import imageio_ffmpeg

from storyboard import build_sections, index_keyframes

# Ensure ffmpeg binary is resolved for Whisper
ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
ffmpeg_dir = str(Path(ffmpeg_exe).parent)
target_alias = Path(ffmpeg_dir) / "ffmpeg.exe"

if not target_alias.exists():
    shutil.copyfile(ffmpeg_exe, target_alias)

if ffmpeg_dir not in os.environ["PATH"]:
    os.environ["PATH"] = ffmpeg_dir + os.pathsep + os.environ["PATH"]

import whisper


def analyze_segment_acoustics(audio_path: str, start_sec: float, end_sec: float) -> str:
    """
    Reads a specific time window from the 16kHz mono WAV file and uses 
    acoustic heuristics (RMS Energy & Zero Crossing Rate) to classify 
    whether the speaker is the close-mic'd professor or a distant student.
    """
    audio_file = Path(audio_path)
    if not audio_file.exists():
        return "Professor"

    with wave.open(str(audio_file), 'rb') as wf:
        sample_rate = wf.getframerate()
        sampwidth = wf.getsampwidth()

        start_frame = int(start_sec * sample_rate)
        end_frame = int(end_sec * sample_rate)
        n_frames_to_read = end_frame - start_frame

        if n_frames_to_read <= 0:
            return "Professor"

        wf.setpos(max(0, start_frame))
        raw_bytes = wf.readframes(n_frames_to_read)

    if not raw_bytes:
        return "Professor"

    # Convert raw PCM bytes to NumPy float array (-1.0 to 1.0)
    if sampwidth == 2:
        audio_data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    else:
        audio_data = np.frombuffer(raw_bytes, dtype=np.int8).astype(np.float32) / 128.0

    if len(audio_data) == 0:
        return "Professor"

    # 1. Metric: RMS Energy (Proximity to microphone)
    rms_energy = np.sqrt(np.mean(audio_data**2))

    # 2. Metric: Zero Crossing Rate (Acoustic turbulence / room reverb scatter)
    zcr = np.mean(np.abs(np.diff(np.sign(audio_data))))

    # Lecture hall close-mic vs room boundary mic thresholds
    if rms_energy < 0.006 or zcr > 0.22:
        return "Other Person"
    
    return "Professor"


def split_sentences(words: list, speaker: str, max_sentence_sec: float = 15.0) -> list:
    """
    Groups timed words into sentences, the unit that gets matched to board snapshots. Whisper
    sometimes goes a long way without punctuation, so a run longer than `max_sentence_sec` is also
    broken at the next comma, or regardless at one and a half times that length.
    """
    sentences, current = [], []
    for i, w in enumerate(words):
        current.append(w)
        length = w["end"] - current[0]["start"]
        if (
            i == len(words) - 1
            or w["word"].endswith((".", "?", "!"))
            or (length >= max_sentence_sec and w["word"].endswith(","))
            or length >= 1.5 * max_sentence_sec
        ):
            sentences.append({
                "start": current[0]["start"],
                "end": w["end"],
                "speaker": speaker,
                "text": " ".join(c["word"] for c in current),
            })
            current = []
    return sentences


class LectureTranscriber:
    def __init__(self, model_size: str = "base", device: str = None):
        print(f"[*] Initializing Whisper model: '{model_size}'...")
        self.model = whisper.load_model(model_size, device=device)

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes:02d}:{secs:02d}"

    def transcribe(
        self,
        audio_or_video_path: str,
        pause_threshold_sec: float = 1.5,
        language: str = "en"
    ):
        media_path = Path(audio_or_video_path)
        if not media_path.exists():
            raise FileNotFoundError(f"Audio file not found: {media_path.resolve()}")

        print(f"[*] Transcribing: {media_path.name} (word timestamps & diarization enabled)...")
        
        result = self.model.transcribe(
            str(media_path),
            language=language,
            word_timestamps=True,
            verbose=False
        )

        segments = result.get("segments", [])
        if not segments:
            return []

        # Flatten words with timing
        all_words = []
        for segment in segments:
            for w in segment.get("words", []):
                all_words.append({
                    "word": w["word"].strip(),
                    "start": w["start"],
                    "end": w["end"]
                })

        if not all_words:
            # No word timings: fall back to Whisper's own segments
            return [{"start": s["start"], "end": s["end"], "speaker": "Professor", "text": s["text"].strip()}
                    for s in segments]

        # Break at pauses first (the speaker is judged over each uninterrupted stretch), then
        # into sentences within each stretch
        stretches = [[all_words[0]]]
        for previous, item in zip(all_words, all_words[1:]):
            if item["start"] - previous["end"] >= pause_threshold_sec:
                stretches.append([])
            stretches[-1].append(item)

        sentences = []
        for words in stretches:
            speaker_tag = analyze_segment_acoustics(str(media_path), words[0]["start"], words[-1]["end"])
            sentences += split_sentences(words, speaker_tag)

        return sentences

    def export_transcripts(self, sentences, output_dir, file_stem: str, keyframes_dir: str = None, blocks_dir: str = None):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        txt_file = out_dir / f"{file_stem}_transcript.txt"
        md_file = out_dir / f"{file_stem}_transcript.md"

        sections = build_sections(sentences, index_keyframes(keyframes_dir))

        # Plain text export with speaker labels
        with open(txt_file, "w", encoding="utf-8") as f:
            for p in sections:
                if p["text"]:
                    f.write(f"[{p['speaker']}] {p['text']}\n\n")

        # Formatted Markdown Storyboard export combining audio & visual snapshots
        with open(md_file, "w", encoding="utf-8") as f:
            f.write(f"# Lecture Storyboard: {file_stem}\n\n---\n\n")

            for p in sections:
                ts = f"**[{self._format_timestamp(p['start'])} - {self._format_timestamp(p['end'])}]**"
                
                # Write transcript block with speaker tag
                if not p["text"]:
                    pass
                elif "Student" in p["speaker"]:
                    f.write(f"{ts} 🎙️ *[Student Q&A]*:\n> {p['text']}\n\n")
                else:
                    f.write(f"{ts} **[Professor]**:\n{p['text']}\n\n")

                for kf_sec, kf_path in p["snapshots"]:
                    rel_path = os.path.relpath(kf_path, out_dir.parent)
                    f.write(f"\n> 🖼️ **Board Snapshot Captured at {self._format_timestamp(kf_sec)}:**\n")
                    f.write(f"> ![{kf_path.stem}]({rel_path.replace(os.sep, '/')})\n\n")

                    # Append the OCR'd board text for this snapshot, if block OCR was run
                    blocks_json = Path(blocks_dir) / kf_path.stem / "blocks.json" if blocks_dir else None
                    if blocks_json and blocks_json.exists():
                        board_text = [b["text"] for b in json.loads(blocks_json.read_text(encoding="utf-8")) if b.get("text")]
                        if board_text:
                            f.write("**Board text (OCR):**\n\n" + "\n\n".join(board_text) + "\n\n")

        print(f"[+] Storyboard & transcripts saved successfully:")
        print(f"    - Markdown Storyboard: {md_file.resolve()}")
        print(f"    - Plaintext:           {txt_file.resolve()}")

        return txt_file, md_file