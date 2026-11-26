"""
Storyboard data contract: the single hand-off between the processing pipeline and anything that
presents its results (PDF builder, UI). This module only needs the standard library.

storyboard.json layout (all image paths are relative to the JSON file's folder):
{
  "version": 1,
  "title": "Lecture title",
  "source": "where the video came from",
  "sections": [
    {
      "start": 0.0, "end": 21.3, "speaker": "Professor", "text": "what was said",
      "snapshots": [
        {"time": 3, "image": "../keyframes/x/keyframe_00m_03s.jpg",
         "blocks": [{"text": "OCR text/LaTeX", "image": "../blocks/x/keyframe_00m_03s/block01.png"}]}
      ]
    }
  ]
}

A section is the speech leading up to a board snapshot, followed by that snapshot. "blocks" is
empty while board OCR is disabled.
"""
import json
import os
from pathlib import Path

STORYBOARD_VERSION = 1


def index_keyframes(keyframes_dir) -> dict:
    """Maps timestamp in seconds -> keyframe path, parsed from names like 'keyframe_02m_43s.jpg'."""
    keyframe_map = {}
    if keyframes_dir and Path(keyframes_dir).exists():
        for kf_path in Path(keyframes_dir).glob("keyframe_*m_*s.jpg"):
            try:
                parts = kf_path.stem.replace("keyframe_", "").split("m_")
                keyframe_map[int(parts[0]) * 60 + int(parts[1].replace("s", ""))] = kf_path.resolve()
            except (IndexError, ValueError):
                continue
    return keyframe_map


def build_sections(sentences: list, keyframe_map: dict) -> list:
    """
    Splits the transcript at the snapshot times. A snapshot shows the writing that went up while the
    preceding speech was being said, so each sentence goes with the first snapshot taken at or after
    its midpoint. A speaker change also starts a new section. No sentence or snapshot is dropped:
    speech after the last snapshot forms a section without one, and snapshots with no new speech
    between them share a section.
    """
    sections = []

    def new_section(start, end, speaker, text) -> None:
        sections.append({"start": float(start), "end": float(end), "speaker": speaker, "text": text, "snapshots": []})

    def add_speech(group: list) -> None:
        runs = []
        for s in group:
            if runs and runs[-1][-1]["speaker"] == s["speaker"]:
                runs[-1].append(s)
            else:
                runs.append([s])
        for run in runs:
            new_section(run[0]["start"], run[-1]["end"], run[0]["speaker"], " ".join(s["text"] for s in run))

    pending = list(sentences)
    for kf_sec, kf_path in sorted(keyframe_map.items()):
        count = 0
        while count < len(pending) and (pending[count]["start"] + pending[count]["end"]) / 2 <= kf_sec:
            count += 1
        add_speech(pending[:count])
        pending = pending[count:]
        if not sections:  # snapshot taken before any speech
            new_section(kf_sec, kf_sec, "", "")
        sections[-1]["snapshots"].append((kf_sec, kf_path))
    add_speech(pending)
    return sections


def write_storyboard(
    sentences: list,
    keyframes_dir,
    blocks_dir,
    output_path,
    title: str,
    source: str = None,
) -> Path:
    """Writes storyboard.json and returns its path."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def rel(path) -> str:
        return os.path.relpath(path, out.parent.resolve()).replace(os.sep, "/")

    sections = build_sections(sentences, index_keyframes(keyframes_dir))
    for section in sections:
        snapshots = []
        for kf_sec, kf_path in section["snapshots"]:
            blocks = []
            blocks_json = Path(blocks_dir) / kf_path.stem / "blocks.json" if blocks_dir else None
            if blocks_json and blocks_json.exists():
                for b in json.loads(blocks_json.read_text(encoding="utf-8")):
                    blocks.append({"text": b.get("text", ""), "image": rel(blocks_json.parent.resolve() / b["image"])})
            snapshots.append({"time": kf_sec, "image": rel(kf_path), "blocks": blocks})

        section["snapshots"] = snapshots

    data = {"version": STORYBOARD_VERSION, "title": title, "source": source, "sections": sections}
    out.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
