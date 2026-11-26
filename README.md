# SynchroBoard: Lecture Video to Study PDF

Senior capstone project. SynchroBoard turns a recorded lecture into a study PDF that places each image of the board right after the speech that goes with it. Give it a video file or a YouTube link.

## Features

* Upload a video (`.mp4`, `.mov`, `.mkv`, `.webm`, `.m4v`; up to 1 GB) or paste a link (single videos up to 60 minutes)
* Speech transcription with Whisper (English; choose the `tiny`, `base` or `small` model)
* Automatic board snapshots when the writing changes, including videos where the writer's hand stays in frame
* Board region detection that skips intros and face-camera shots
* Transcript split at the snapshot times, so images sit next to the matching explanation
* Downloadable PDF with timestamps
* Temporary files are deleted after each run

## Setup

**Requirements:** Python 3.11 or 3.12 (developed on 3.11.9, Windows). No GPU or separate FFmpeg install is needed.

```powershell
git clone https://github.com/AnthonyIG45/Video-Lecture-Digitizer.git
cd Video-Lecture-Digitizer
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

* If `pip` fails with a certificate error, add `--use-feature=truststore`.
* `requirements.txt` pins the CPU build of PyTorch (`+cpu`), which is for Windows and Linux. On macOS, change that line to `torch==2.4.1`.
* The first run downloads the Whisper model, which is cached afterwards.

## Usage

```powershell
streamlit run app.py
```

Choose **Upload a file** or **Paste a link**, pick a speech model in the sidebar, press **Generate PDF**, then download the result.

To run without the web app, set `SOURCE_VIDEO` at the bottom of `main.py` and run `python main.py`. Output goes to `data/processed/`. Build the PDF from the resulting storyboard:

```python
from pdf_builder import build_pdf
build_pdf("data/processed/storyboards/<video-name>.json")
```

## How It Works

```
Video file or link
   |-- audio --> Whisper --> timed sentences ----------.
   |                                                    +--> storyboard.json --> PDF
   '-- 4 fps video --> board detection --> snapshots --'
```

1. **Audio** is extracted as 16 kHz mono and transcribed with word timestamps, then grouped into sentences.
2. **Board detection** samples 40 frames across the video to learn the board's background colour and region. Frames that don't show that surface are skipped.
3. **Snapshots** are based on an "ink mask" of the writing. One is considered when the board has been still for 3 seconds, or every 15 seconds during continuous writing (preferring a frame without a hand in the way). It is kept only if enough writing changed.
4. **Alignment:** each sentence goes with the first snapshot taken at or after the sentence's midpoint.
5. **PDF:** each passage of speech is followed by its board snapshot.

## Project Structure

| File | Purpose |
|---|---|
| `app.py` | Streamlit web interface |
| `main.py` | Runs the processing pipeline |
| `video_source.py` | Saves uploads and downloads links |
| `video_processor.py` | Audio extraction and video downsampling |
| `extractor.py` | Board detection and snapshot capture |
| `ink.py` | Ink mask helpers |
| `speech_to_text.py` | Transcription and transcript export |
| `storyboard.py` | Matches snapshots to speech; defines `storyboard.json` |
| `pdf_builder.py` | Builds the PDF |
| `workspace.py` | Temporary storage cleanup |
| `data/raw/` | Sample videos |

## Limitations

* Board writing appears only as images. It is not converted to text or equations (this was prototyped, but handwritten math recognition was too unreliable).
* Snapshot settings are tuned on only a few videos, so some videos produce too many or too few.
* Intro filtering is based on colour. A wall similar to the board colour can slip through, and content on a very different background may be skipped.
* Alignment is based on time. An explanation given well before or after the writing can land beside a neighbouring image.
* Speaker labels come from a simple loudness heuristic and are unreliable.
