import cv2
import numpy as np
from collections import deque
from pathlib import Path

from ink import flatten_background


class BoardExtractor:
    """Handles automatic whiteboard region-of-interest (ROI) detection and ink-based keyframe extraction."""

    # How far a pixel may be from the board's background colour (OpenCV Lab) and still count as board
    SURFACE_TOLERANCE = np.array([45, 14, 14])

    def __init__(self, video_path: str):
        self.video_path = Path(video_path)
        self.roi_bbox = None
        self.surface_color = None       # background colour of the board, learned from the whole video
        self.min_surface_coverage = 0.0  # a frame showing less of that colour is not showing the board

    @staticmethod
    def _small_lab(frame: np.ndarray, width: int = 160) -> np.ndarray:
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (width, max(1, int(h * width / w))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)

    def _coverage(self, lab: np.ndarray, color: np.ndarray) -> float:
        """Share of the frame that is close to `color`."""
        return float(np.mean(np.all(np.abs(lab - color) <= self.SURFACE_TOLERANCE, axis=2)))

    @staticmethod
    def _dominant_color(lab: np.ndarray) -> np.ndarray:
        pixels = lab.reshape(-1, 3)
        bins = pixels // np.array([32, 12, 12])
        _, inverse, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
        return np.median(pixels[inverse.ravel() == counts.argmax()], axis=0).astype(np.int16)

    def _learn_surface(self, labs: list, min_candidate_coverage: float = 0.4) -> None:
        """
        Finds the background colour that fills the most of the video. A board, page or screen is a
        large flat area that stays on screen for most of a lecture, unlike an intro or a face camera.
        """
        best_score, best_color, best_coverages = 0.0, None, []
        for color in (self._dominant_color(lab) for lab in labs):
            coverages = [c for c in (self._coverage(lab, color) for lab in labs) if c >= min_candidate_coverage]
            if sum(coverages) > best_score:
                best_score, best_color, best_coverages = sum(coverages), color, coverages

        # With no clear surface the filter stays off and every frame is accepted
        self.surface_color = best_color
        self.min_surface_coverage = max(0.3, 0.6 * float(np.median(best_coverages))) if best_coverages else 0.0

    def _is_board_frame(self, frame: np.ndarray) -> bool:
        if self.surface_color is None:
            return True
        return self._coverage(self._small_lab(frame), self.surface_color) >= self.min_surface_coverage

    def _find_board_box(self, frame: np.ndarray):
        """Largest four-cornered, board-coloured outline in the frame as (x1, y1, x2, y2), or None."""
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edged = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
        contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for c in sorted(contours, key=cv2.contourArea, reverse=True):
            if cv2.contourArea(c) <= h * w * 0.15:
                break
            approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
            if len(approx) != 4:
                continue
            x, y, bw, bh = cv2.boundingRect(approx)
            inside = frame[y:y + bh, x:x + bw]
            if self.surface_color is None or self._coverage(self._small_lab(inside), self.surface_color) >= 0.5:
                return x, y, x + bw, y + bh
        return None

    def detect_board_automatically(self, num_samples: int = 40) -> tuple:
        """
        Detects the whiteboard/projection screen ROI from frames spread over the whole video. Only
        frames that show the board are considered, so an intro cannot decide the region. Falls back
        to the full frame unless a board outline shows up in at least a quarter of those frames.
        """
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {self.video_path.resolve()}")

        cap = cv2.VideoCapture(str(self.video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for idx in np.unique(np.linspace(0, max(0, total - 1), num_samples).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if ret and frame is not None:
                frames.append(frame)
        w_frame = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_frame = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()

        self.roi_bbox = (0, 0, w_frame, h_frame)
        if not frames:
            return self.roi_bbox

        self._learn_surface([self._small_lab(f) for f in frames])
        board_frames = [f for f in frames if self._is_board_frame(f)]
        boxes = [b for b in (self._find_board_box(f) for f in board_frames) if b is not None]
        if boxes and len(boxes) >= 0.25 * len(board_frames):
            self.roi_bbox = tuple(int(v) for v in np.median(boxes, axis=0))

            # Frames are judged inside the ROI from here on, so relearn the surface there
            x1, y1, x2, y2 = self.roi_bbox
            self._learn_surface([self._small_lab(f[y1:y2, x1:x2]) for f in frames])
        return self.roi_bbox

    @staticmethod
    def _analyze(board_roi: np.ndarray, ink_width: int = 960, ink_threshold: int = 200) -> tuple:
        """
        Per-frame analysis. Returns (ink mask, occlusion fraction), where occlusion is the share of
        the board covered by large dark blobs (a hand or pen): thin handwriting strokes vanish under
        a morphological opening, big blobs do not. The ink mask is kept at a fairly high resolution
        because shrinking the frame fades thin strokes into the background.
        """
        def flattened(width: int) -> np.ndarray:
            h, w = board_roi.shape[:2]
            scale = min(1.0, width / w)
            small = cv2.resize(board_roi, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
            return flatten_background(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))

        ink = np.where(flattened(ink_width) < ink_threshold, 255, 0).astype(np.uint8)
        # Drop isolated specks (compression noise) that the lenient threshold lets through
        _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
        ink[stats[labels, cv2.CC_STAT_AREA] < 6] = 0

        shadow = np.where(flattened(480) < 215, 255, 0).astype(np.uint8)
        blobs = cv2.morphologyEx(shadow, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        return ink, float(np.count_nonzero(blobs)) / blobs.size

    @staticmethod
    def _ink_change(a: np.ndarray, b: np.ndarray, kernel: np.ndarray) -> tuple:
        """(added, removed) ink pixel counts going from mask a to mask b, ignoring a few pixels of jitter."""
        added = np.count_nonzero(cv2.subtract(b, cv2.dilate(a, kernel)))
        removed = np.count_nonzero(cv2.subtract(a, cv2.dilate(b, kernel)))
        return added, removed

    def extract_keyframes(
        self,
        output_dir: str,
        stability_duration_sec: float = 3.0,
        ink_change_threshold: float = 0.002,
        min_changed_ink_fraction: float = 0.10,
        min_new_ink: float = 0.003,
        cooldown_sec: float = 4.0,
        max_wait_sec: float = 15.0,
        occlusion_window_sec: float = 4.0,
        max_clean_occlusion: float = 0.006,
        extra_wait_sec: float = 12.0,
    ) -> list:
        """
        Saves a snapshot of the board each time its writing reaches a new state. Two triggers:

        1. Settled: the ink has stayed essentially unchanged for `stability_duration_sec` (changed
           pixels below `ink_change_threshold` of the frame, measured against the start of the window
           so slow handwriting still counts as change). Working on ink rather than raw pixels makes
           this immune to lighting flicker, camera noise and shadows.
        2. Progress: no snapshot for `max_wait_sec`. Lecturers who write continuously with a hand in
           frame (e.g. a webcam over paper) never settle, so the least-occluded frame of the last
           `occlusion_window_sec` is taken instead. If even that frame has a hand over the board
           (occlusion above `max_clean_occlusion`), it waits up to `extra_wait_sec` more for a clear one.

        Either way a snapshot is kept only if, compared with the last saved one, at least
        `min_changed_ink_fraction` of the ink differs or new ink covers `min_new_ink` of the board
        (so a new line still counts on a crowded board). Blank boards are skipped, as are frames that
        do not show the board at all, such as an intro or a cut to a face camera.
        """
        if self.roi_bbox is None:
            self.detect_board_automatically()

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(self.video_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 4.0

        frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Clamp ROI to the frame; fall back to the full frame if it ends up empty
        xmin, ymin, xmax, ymax = self.roi_bbox
        xmin, xmax = max(0, xmin), min(frame_w, xmax)
        ymin, ymax = max(0, ymin), min(frame_h, ymax)
        if xmax <= xmin or ymax <= ymin:
            xmin, ymin, xmax, ymax = 0, 0, frame_w, frame_h

        kernel = np.ones((5, 5), np.uint8)
        required_stable_frames = int(stability_duration_sec * fps)
        cooldown_frames = int(cooldown_sec * fps)
        max_wait_frames = int(max_wait_sec * fps)
        extra_wait_frames = int(extra_wait_sec * fps)

        saved_snapshots = []
        last_saved_ink = None
        anchor_ink = None          # ink at the start of the current candidate-stable window
        stable_frames = 0
        evaluated = False          # this settled window has already been judged (saved or skipped)
        cooldown_left = 0
        next_progress_check = max_wait_frames
        progress_due_since = None  # frame at which a progress snapshot first became due
        recent = deque(maxlen=max(1, int(occlusion_window_sec * fps)))  # (idx, board_roi, ink, occlusion)

        def keep_if_new(idx: int, roi: np.ndarray, ink: np.ndarray) -> bool:
            """Saves the snapshot if it shows enough new/changed writing. Returns True if saved."""
            nonlocal last_saved_ink, cooldown_left
            ink_px = np.count_nonzero(ink)
            if ink_px < 0.0005 * ink.size:
                return False  # blank board: nothing written yet

            if last_saved_ink is None:
                changed, added = 1.0, ink_px
            else:
                added, removed = self._ink_change(last_saved_ink, ink, kernel)
                changed = (added + removed) / max(np.count_nonzero(last_saved_ink), ink_px)

            timestamp_sec = idx / fps
            minutes, seconds = int(timestamp_sec // 60), int(timestamp_sec % 60)
            if changed < min_changed_ink_fraction and added < min_new_ink * ink.size:
                print(f"[-] Skipping unchanged board state at [{minutes:02d}:{seconds:02d}]")
                return False

            filename = out_path / f"keyframe_{minutes:02d}m_{seconds:02d}s.jpg"
            if str(filename) in saved_snapshots:
                return False  # same second as an existing snapshot
            cv2.imwrite(str(filename), roi, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved_snapshots.append(str(filename))
            last_saved_ink = ink
            cooldown_left = cooldown_frames
            print(f"[+] New board state captured at [{minutes:02d}:{seconds:02d}] -> {filename.name}")
            return True

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            board_roi = frame[ymin:ymax, xmin:xmax]
            cooldown_left = max(0, cooldown_left - 1)
            if not self._is_board_frame(board_roi):
                # Forget the recent frames, and let the board settle again once it is back
                recent.clear()
                anchor_ink, stable_frames, evaluated = None, 0, False
                next_progress_check = max(next_progress_check, frame_idx + required_stable_frames)
                progress_due_since = None
                frame_idx += 1
                continue

            ink, occlusion = self._analyze(board_roi)
            recent.append((frame_idx, board_roi.copy(), ink, occlusion))

            if anchor_ink is None:
                anchor_ink = ink
            else:
                added, removed = self._ink_change(anchor_ink, ink, kernel)
                if (added + removed) / ink.size < ink_change_threshold:
                    stable_frames += 1
                else:
                    anchor_ink, stable_frames, evaluated = ink, 0, False

            if stable_frames >= required_stable_frames and not evaluated and cooldown_left == 0:
                evaluated = True
                if keep_if_new(frame_idx, board_roi, ink):
                    next_progress_check = frame_idx + max_wait_frames
                    progress_due_since = None

            elif frame_idx >= next_progress_check and cooldown_left == 0:
                # Writing never settled: take the clearest recent frame (least hand/pen in view),
                # waiting a little for a clear moment if a hand is still over the board
                if progress_due_since is None:
                    progress_due_since = frame_idx
                best_idx, best_roi, best_ink, best_occlusion = min(recent, key=lambda r: (r[3], -r[0]))
                if best_occlusion <= max_clean_occlusion or frame_idx - progress_due_since >= extra_wait_frames:
                    keep_if_new(best_idx, best_roi, best_ink)
                    next_progress_check = frame_idx + max_wait_frames
                    progress_due_since = None

            frame_idx += 1

        cap.release()
        print(f"[+] Extraction complete. Retained {len(saved_snapshots)} distinct keyframes.")
        return saved_snapshots
