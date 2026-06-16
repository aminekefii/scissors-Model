# Design: YOLO + Gemini Dangerous-Object Warning

**Date:** 2026-06-16
**Status:** Approved

## Goal
On a single input image: use the trained YOLO model (`my_model.pt`) to detect the
dangerous object (currently `scissors`), then call the Gemini vision API to produce a
concise, natural warning the system could speak or display.

This project is the **first of two**: here Gemini *explains* what YOLO *detects*. A
separate, Gemini-only project will follow later.

## Flow
1. Load image from `--source`.
2. Run YOLO inference. Collect detections above `--thresh` (class, confidence, box).
3. If no detection → print "No dangerous object detected." and exit (no API call → no cost).
4. If detected → send the **full image** to Gemini, with a prompt that:
   - tells Gemini what YOLO found (hint),
   - asks for a JSON response with fields `object`, `danger_level`, `warning`.
5. Parse JSON, print results. (Optional later: draw warning on image / text-to-speech.)

## Key decisions
- **Full image, not crop** — Gemini needs scene context to write a good warning; YOLO's
  finding is passed as a text hint to keep it focused.
- **Structured JSON output** (`object`, `danger_level` ∈ {low, medium, high}, `warning`) —
  reliable to parse; the `warning` field is the natural spoken sentence.
- **Prompt kept in one clearly-marked constant** at the top of the script, so wording can
  be tuned and re-run quickly — this is the "improve prompting" loop.

## Tech
- `google-genai` SDK, model `gemini-2.0-flash`.
- API key from `GEMINI_API_KEY` (loaded from gitignored `.env`). Never hardcoded/committed.
- New file `detect_and_warn.py`; existing `yolo.detect.py` untouched.

## Run
```bash
python detect_and_warn.py --source train/val_batch0_labels.jpg
```

## Out of scope (for now)
- Webcam/video integration (reuse this logic later).
- Bounding-box coords from Gemini, safety advice (can add to the JSON schema later).
- The separate Gemini-only project.
