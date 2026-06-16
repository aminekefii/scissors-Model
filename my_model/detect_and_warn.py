"""
detect_and_warn.py
==================
Step 1: YOLO detects a dangerous object in an image (my_model.pt -> 'scissors').
Step 2: Gemini looks at the same image and writes a short spoken warning,
        names the object, and rates how dangerous it is.

Usage:
    python detect_and_warn.py --source train/val_batch0_labels.jpg
    python detect_and_warn.py --source photo.jpg --thresh 0.5

Requires GEMINI_API_KEY in a .env file (already set up, gitignored).
"""

import os
import sys
import json
import argparse

from dotenv import load_dotenv
from ultralytics import YOLO
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# PROMPT  --  THIS IS THE PART YOU TUNE TO GET THE BEST WARNING TEXT.
# Edit the wording below, re-run, and compare Gemini's responses.
# ---------------------------------------------------------------------------
PROMPT_TEMPLATE = """You are a safety assistant for a real-time danger-detection system.

An object detector flagged this image and reported: {yolo_finding}.

Look at the image yourself and respond ONLY with JSON in exactly this shape:
{{
  "object": "<the dangerous object you see, e.g. 'scissors', 'knife', 'gun'>",
  "danger_level": "<one of: low, medium, high>",
  "warning": "<ONE short, natural sentence to be read ALOUD to warn a person nearby. Be calm, clear, and specific. Max ~15 words.>"
}}

Rules:
- The "warning" is spoken to a human, so make it sound natural, not robotic.
- If you can see WHO or WHAT is at risk (a child, a hand), mention it briefly.
- Do not add any text outside the JSON.
"""

GEMINI_MODEL = "gemini-2.5-flash"
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="YOLO detects, Gemini warns.")
    p.add_argument("--source", required=True, help="Path to an image file.")
    p.add_argument("--model", default="my_model.pt", help="Path to YOLO model.")
    p.add_argument("--thresh", type=float, default=0.5,
                   help="Min confidence to count a detection (default 0.5).")
    return p.parse_args()


def run_yolo(model_path, image_path, thresh):
    """Return a list of (classname, confidence) for detections above thresh."""
    if not os.path.exists(model_path):
        sys.exit(f"ERROR: model not found: {model_path}")
    if not os.path.exists(image_path):
        sys.exit(f"ERROR: image not found: {image_path}")

    model = YOLO(model_path, task="detect")
    labels = model.names
    results = model(image_path, verbose=False)
    boxes = results[0].boxes

    detections = []
    for i in range(len(boxes)):
        conf = boxes[i].conf.item()
        if conf > thresh:
            classname = labels[int(boxes[i].cls.item())]
            detections.append((classname, conf))
    return detections


def ask_gemini(image_path, yolo_finding):
    """Send the image + YOLO hint to Gemini, return parsed dict."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        sys.exit("ERROR: GEMINI_API_KEY not set (check your .env file).")

    client = genai.Client(api_key=api_key)

    with open(image_path, "rb") as f:
        image_bytes = f.read()

    prompt = PROMPT_TEMPLATE.format(yolo_finding=yolo_finding)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type="image/jpeg"),
            prompt,
        ],
        config=types.GenerateContentConfig(response_mime_type="application/json"),
    )

    raw = response.text.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"object": "?", "danger_level": "?",
                "warning": raw or "(Gemini returned no text)"}


def main():
    args = parse_args()

    # --- Step 1: YOLO ---
    detections = run_yolo(args.model, args.source, args.thresh)

    if not detections:
        print("No dangerous object detected. (Skipping Gemini call.)")
        return

    summary = ", ".join(f"{name} ({conf*100:.0f}%)" for name, conf in detections)
    print(f"YOLO: {summary}")

    # --- Step 2: Gemini ---
    finding = "; ".join(f"{name} with {conf*100:.0f}% confidence"
                        for name, conf in detections)
    result = ask_gemini(args.source, finding)

    print(f"Gemini -> object: {result.get('object')} | "
          f"danger: {result.get('danger_level')}")
    print(f'Warning: "{result.get("warning")}"')


if __name__ == "__main__":
    load_dotenv()
    main()
