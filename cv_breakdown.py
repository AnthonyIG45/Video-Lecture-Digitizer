"""
THROWAWAY presentation tool: shows, image by image, why the extractor captured one frame and
rejected another. Nothing imports this file; delete it (and data/processed/cv_breakdown) when done.

    python cv_breakdown.py data/raw/frac_exponent_ex_3.mp4 --list
    python cv_breakdown.py data/raw/frac_exponent_ex_3.mp4 --captured 2 --rejected 5

It runs the real BoardExtractor and watches its decisions from outside, so nothing in the project
has to change. This relies on the names of a few locals inside extract_keyframes (above all the
`keep_if_new` helper); if those are renamed, this script needs the same rename.
"""
import argparse
import contextlib
import io
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from extractor import BoardExtractor
from ink import flatten_background
from video_processor import VideoProcessor

OUTPUT_ROOT = Path("data/processed/cv_breakdown")
GREEN, RED, BLUE, AMBER = (40, 160, 70), (210, 50, 50), (40, 110, 220), (225, 140, 20)  # RGB
PANEL_W, PANEL_H = 620, 400


# ---------------------------------------------------------------- watching the real extractor

class RecordingExtractor(BoardExtractor):
    """BoardExtractor that also remembers the least board-like frame it turned away."""

    def __init__(self, video_path):
        super().__init__(video_path)
        self.least_board = None   # (coverage, frame index)

    def _is_board_frame(self, frame):
        result = super()._is_board_frame(frame)
        caller = sys._getframe(1)
        if not result and caller.f_code.co_name == "extract_keyframes":
            coverage = self._coverage(self._small_lab(frame), self.surface_color)
            if self.least_board is None or coverage < self.least_board[0]:
                self.least_board = (coverage, caller.f_locals["frame_idx"])
        return result


def record_decisions(extractor, snapshot_dir):
    """Runs extraction and returns one record per frame the extractor passed judgement on."""
    decisions, pending = [], {}

    def watch(frame, event, arg):
        if frame.f_code.co_name != "keep_if_new":
            return
        if event == "call":
            local, caller = frame.f_locals, frame.f_back.f_locals
            pending.update(
                idx=local["idx"],
                previous=local["last_saved_ink"],
                trigger="progress" if caller.get("best_ink") is local["ink"] else "settled",
                min_changed=local["min_changed_ink_fraction"],
                min_new=local["min_new_ink"],
                max_occlusion=caller["max_clean_occlusion"],
            )
        elif event == "return":
            local = frame.f_locals
            record = dict(pending, captured=bool(arg), changed=local.get("changed"), added=local.get("added"),
                          removed=local.get("removed", 0))
            if arg:
                record["reason"] = "new writing"
            elif "changed" not in local:
                record["reason"] = "blank board"
            elif record["changed"] < record["min_changed"] and record["added"] < record["min_new"] * local["ink"].size:
                record["reason"] = "unchanged"
            else:
                record["reason"] = "same second as an earlier snapshot"
            decisions.append(record)

    sys.setprofile(watch)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            extractor.extract_keyframes(str(snapshot_dir))
    finally:
        sys.setprofile(None)

    if not decisions:
        raise RuntimeError("No decisions recorded: has `keep_if_new` in extractor.py been renamed?")

    # Frames that are not the board are turned away before keep_if_new is ever asked about them
    if extractor.least_board:
        decisions.append(dict(idx=extractor.least_board[1], captured=False, reason="not the board", trigger=None,
                              previous=None, max_occlusion=None, changed=None, added=None, removed=None))
    return sorted(decisions, key=lambda d: d["idx"])


def read_frames(extractor, indices):
    """{index: frame}. Reads sequentially because seeking in compressed video can land a frame off."""
    frames, cap = {}, cv2.VideoCapture(str(extractor.video_path))
    for idx in range(max(indices, default=-1) + 1):
        ok, frame = cap.read()
        if not ok:
            break
        if idx in indices:
            frames[idx] = frame
    cap.release()
    return frames


def crop(extractor, frame):
    x1, y1, x2, y2 = extractor.roi_bbox
    return frame[max(0, y1):y2, max(0, x1):x2]


# ---------------------------------------------------------------- drawing

def font(size, bold=False):
    try:
        return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size)
    except OSError:
        return ImageFont.load_default(size)


def to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB if image.ndim == 2 else cv2.COLOR_BGR2RGB)


def tint(base_rgb, mask, color, strength=0.75):
    out = base_rgb.copy()
    selected = mask > 0
    out[selected] = (out[selected] * (1 - strength) + np.array(color) * strength).astype(np.uint8)
    return out


def panel(title, caption, image=None, accent=(60, 60, 60)):
    """A titled card holding one RGB image, or a "not run" placeholder."""
    card = Image.new("RGB", (PANEL_W, PANEL_H + 110), "white")
    draw = ImageDraw.Draw(card)
    draw.rectangle([0, 0, PANEL_W, 6], fill=accent)
    draw.text((14, 18), title, fill=(20, 20, 20), font=font(26, bold=True))
    if image is None:
        draw.rectangle([10, 60, PANEL_W - 10, 60 + PANEL_H - 10], fill=(238, 238, 238))
        draw.text((PANEL_W // 2, 60 + PANEL_H // 2), "step not reached", fill=(130, 130, 130),
                  font=font(24), anchor="mm")
    else:
        picture = Image.fromarray(image)
        scale = min((PANEL_W - 20) / picture.width, (PANEL_H - 10) / picture.height)
        picture = picture.resize((int(picture.width * scale), int(picture.height * scale)), Image.LANCZOS)
        card.paste(picture, ((PANEL_W - picture.width) // 2, 60 + (PANEL_H - 10 - picture.height) // 2))
    y = PANEL_H + 56
    for line in caption.split("\n"):
        draw.text((14, y), line, fill=(70, 70, 70), font=font(19))
        y += 24
    return card


def grid(panels, columns, heading, color, gap=16):
    rows = (len(panels) + columns - 1) // columns
    w, h = panels[0].size
    sheet = Image.new("RGB", (columns * w + (columns + 1) * gap, rows * h + (rows + 1) * gap + 80), (222, 224, 228))
    draw = ImageDraw.Draw(sheet)
    draw.rectangle([0, 0, sheet.width, 80], fill=color)
    draw.text((gap + 8, 40), heading, fill="white", font=font(36, bold=True), anchor="lm")
    for i, p in enumerate(panels):
        sheet.paste(p, (gap + (i % columns) * (w + gap), 80 + gap + (i // columns) * (h + gap)))
    return sheet


# ---------------------------------------------------------------- the breakdown itself

def board_detection_panels(extractor, frame):
    edged = cv2.Canny(cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (5, 5), 0), 50, 150)
    boxed = to_rgb(frame)
    x1, y1, x2, y2 = extractor.roi_bbox
    cv2.rectangle(boxed, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), BLUE, 6)
    full = (x1, y1, x2, y2) == (0, 0, frame.shape[1], frame.shape[0])
    note = "No clear board outline: whole frame used" if full else "Median outline across sampled frames"
    return [
        panel("A. Edge detection", "Gaussian blur, then Canny edges", to_rgb(edged), BLUE),
        panel("B. Board region", f"{note}\nx {x1}-{x2}, y {y1}-{y2}", boxed, BLUE),
    ]


def breakdown(extractor, frame, decision, timestamp):
    """Returns (list of (file name, panel), heading) for one frame."""
    captured, reason = decision["captured"], decision["reason"]
    color = GREEN if captured else RED
    roi = crop(extractor, frame)

    located = to_rgb(frame)
    x1, y1, x2, y2 = extractor.roi_bbox
    cv2.rectangle(located, (x1 + 3, y1 + 3), (x2 - 3, y2 - 3), BLUE, 6)
    steps = [("1_frame", panel("1. Video frame", f"Time {timestamp}, board region outlined", located, BLUE))]

    # Board check
    is_board = extractor._is_board_frame(roi)
    if extractor.surface_color is None:
        match, text = np.full(roi.shape[:2], 255, np.uint8), "No clear board colour: check is off"
    else:
        lab = extractor._small_lab(roi)
        match = np.all(np.abs(lab - extractor.surface_color) <= extractor.SURFACE_TOLERANCE, axis=2)
        coverage = match.mean()
        match = cv2.resize(match.astype(np.uint8) * 255, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST)
        text = (f"{coverage:.0%} matches the board colour (needs {extractor.min_surface_coverage:.0%})\n"
                f"{'PASS: this is the board' if is_board else 'FAIL: not showing the board'}")
    steps.append(("2_board_check", panel("2. Is this the board?", text, tint(to_rgb(roi), match, BLUE, 0.55),
                                         BLUE if is_board else RED)))

    if not is_board:
        for name, title in [("3_flattened", "3. Lighting removed"), ("4_ink", "4. Ink mask"),
                            ("5_occlusion", "5. Hand / pen check"), ("6_change", "6. Change since last snapshot")]:
            steps.append((name, panel(title, "")))
    else:
        h, w = roi.shape[:2]

        def flattened(width):
            scale = min(1.0, width / w)
            small = cv2.resize(roi, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            return flatten_background(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

        ink, occlusion = BoardExtractor._analyze(roi)
        flat = flattened(960)
        steps.append(("3_flattened", panel("3. Lighting removed",
                                           "Grayscale divided by its blurred background\n(inverted first for dark boards)",
                                           to_rgb(flat))))
        steps.append(("4_ink", panel("4. Ink mask",
                                     f"Darker than 200/255, specks removed\nInk covers {np.count_nonzero(ink) / ink.size:.2%} of the board",
                                     to_rgb(255 - ink))))

        # Same shadow / morphology steps as BoardExtractor._analyze, kept separate so they can be drawn
        shadow = np.where(flattened(480) < 215, 255, 0).astype(np.uint8)
        blobs = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        assert np.isclose(np.count_nonzero(blobs) / blobs.size, occlusion), "out of sync with extractor._analyze"
        base = to_rgb(cv2.resize(roi, (blobs.shape[1], blobs.shape[0]), interpolation=cv2.INTER_AREA))
        clear = occlusion <= decision["max_occlusion"]
        steps.append(("5_occlusion", panel(
            "5. Hand / pen check",
            f"Large dark blobs (orange): {occlusion:.2%} of board\n"
            + (f"{'Clear' if clear else 'Covered'} (clear is at most {decision['max_occlusion']:.2%})"
               if decision["trigger"] == "progress" else "Not used for this decision: writing held still"),
            tint(base, blobs, AMBER), AMBER)))

        previous = decision["previous"]
        canvas = np.full((*ink.shape, 3), 255, np.uint8)
        if previous is None:
            canvas = tint(canvas, ink, GREEN, 1.0)
            text = "No earlier snapshot to compare with:\nall ink counts as new"
        else:
            kernel = np.ones((5, 5), np.uint8)
            added = cv2.subtract(ink, cv2.dilate(previous, kernel))
            removed = cv2.subtract(previous, cv2.dilate(ink, kernel))
            canvas = tint(canvas, ink, (165, 165, 165), 1.0)
            canvas = tint(canvas, cv2.dilate(added, np.ones((3, 3), np.uint8)), GREEN, 1.0)
            canvas = tint(canvas, cv2.dilate(removed, np.ones((3, 3), np.uint8)), RED, 1.0)
            n_added, n_removed = np.count_nonzero(added), np.count_nonzero(removed)
            changed = (n_added + n_removed) / max(np.count_nonzero(previous), np.count_nonzero(ink), 1)
            text = (f"Green new, red erased, grey unchanged\n"
                    f"Changed {changed:.1%} (needs {decision['min_changed']:.0%})  or  "
                    f"new ink {n_added / ink.size:.2%} (needs {decision['min_new']:.2%})")
        steps.append(("6_change", panel("6. Change since last snapshot", text, canvas, color)))

    trigger = {"settled": "writing held still", "progress": "periodic check while writing"}.get(decision["trigger"])
    verdict = "CAPTURED" if captured else "REJECTED"
    heading = f"{verdict} at {timestamp}: {reason}" + (f"  ({trigger})" if trigger else "")
    return steps, heading


# ---------------------------------------------------------------- command line

def pick(decisions, number, captured):
    if number is not None:
        if not 0 <= number < len(decisions) or decisions[number]["captured"] != captured:
            sys.exit(f"#{number} is not a {'captured' if captured else 'rejected'} frame. Run with --list.")
        return decisions[number]
    matches = [d for d in decisions if d["captured"] == captured]
    if not matches:
        return None
    if captured:  # prefer mostly-new writing over a scroll or page change: it reads best on a slide
        return max(matches, key=lambda d: (d["previous"] is not None,
                                           d["added"] / (d["added"] + d["removed"] + 1) if d["previous"] is not None else 0))
    order = ["unchanged", "not the board"]
    return min(matches, key=lambda d: order.index(d["reason"]) if d["reason"] in order else len(order))


def main():
    parser = argparse.ArgumentParser(description="Visual breakdown of a captured and a rejected frame.")
    parser.add_argument("video", type=Path)
    parser.add_argument("--list", action="store_true", help="list the judged frames and exit")
    parser.add_argument("--captured", type=int, metavar="N", help="number from --list")
    parser.add_argument("--rejected", type=int, metavar="N", help="number from --list")
    parser.add_argument("--out", type=Path, help=f"output folder (default {OUTPUT_ROOT}/<video name>)")
    args = parser.parse_args()
    if not args.video.exists():
        sys.exit(f"Video not found: {args.video.resolve()}")

    with tempfile.TemporaryDirectory() as tmp:
        print("Preparing video (same 4 FPS normalization as the pipeline)...")
        normalized = VideoProcessor.normalize_video(str(args.video), str(Path(tmp) / "normalized.mp4"))
        extractor = RecordingExtractor(str(normalized))
        extractor.detect_board_automatically()
        print("Running the extractor...")
        decisions = record_decisions(extractor, Path(tmp) / "snapshots")

        cap = cv2.VideoCapture(str(normalized))
        fps = cap.get(cv2.CAP_PROP_FPS) or 4.0
        cap.release()

        def clock(idx):
            return f"{int(idx / fps // 60):02d}:{int(idx / fps % 60):02d}"

        if args.list:
            for n, d in enumerate(decisions):
                print(f"  #{n:<3} {clock(d['idx'])}  {'CAPTURED' if d['captured'] else 'rejected':<9} {d['reason']}")
            return

        chosen = {"captured": pick(decisions, args.captured, True), "rejected": pick(decisions, args.rejected, False)}
        chosen = {k: v for k, v in chosen.items() if v is not None}
        frames = read_frames(extractor, {d["idx"] for d in chosen.values()})

        out = args.out or OUTPUT_ROOT / args.video.stem
        out.mkdir(parents=True, exist_ok=True)

        detection = board_detection_panels(extractor, next(iter(frames.values())))
        grid(detection, 2, "Finding the board", BLUE).save(out / "board_detection.png")

        comparison = []
        for kind, decision in chosen.items():
            steps, heading = breakdown(extractor, frames[decision["idx"]], decision, clock(decision["idx"]))
            folder = out / kind
            folder.mkdir(exist_ok=True)
            for name, card in steps:
                card.save(folder / f"{name}.png")
            color = GREEN if kind == "captured" else RED
            grid([card for _, card in steps], 3, heading, color).save(out / f"{kind}_overview.png")
            comparison.append(grid([steps[i][1] for i in (0, 3, 4, 5)], 4, heading, color))
            print(f"  {heading}")

        if len(comparison) == 2:
            sheet = Image.new("RGB", (comparison[0].width, sum(c.height for c in comparison)), "white")
            sheet.paste(comparison[0], (0, 0))
            sheet.paste(comparison[1], (0, comparison[0].height))
            sheet.save(out / "comparison.png")
        print(f"Images saved to {out.resolve()}")


if __name__ == "__main__":
    main()


"""
.venv\Scripts\python.exe cv_breakdown.py data/raw/frac_exponent_ex_3.mp4
.venv\Scripts\python.exe cv_breakdown.py data/raw/frac_exponent_ex_3.mp4 --list
.venv\Scripts\python.exe cv_breakdown.py data/raw/frac_exponent_ex_3.mp4 --captured 5 --rejected 6

NOTE This file alone was generated by claude.ai and then manually edited and tweaked for the specific output needed for the final presentation. Although some
of the code is ai generated, I did still perform a thorough check on the flow and outputs and make personal changes.
"""