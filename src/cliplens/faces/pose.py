"""Checks that an enrollment photo shows one face, turned the requested way."""

from __future__ import annotations

from .engine import FaceBox

POSES = ("straight", "left", "right")

# Nose offset from the middle of the eyes, in eye distances. Measured on a portrait rotated in 3D:
# about 0 facing the camera, 0.15 at 25 to 30 degrees, 0.35 at 45 and 0.6 at 60.
STRAIGHT_BELOW = 0.12
TURNED_ABOVE = 0.15
TOO_FAR_ABOVE = 0.9  # recognition gets unreliable towards a full profile
MIN_FACE_PIXELS = 80
# Smaller faces next to the main one are background, such as a poster.
BACKGROUND_AREA_RATIO = 0.25


def turn(face: FaceBox) -> float:
    """Positive when the person turned to their own left, which is the right side of the photo."""
    left_eye, right_eye, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
    eye_distance = max(1.0, float(abs(right_eye[0] - left_eye[0])))
    return float(nose[0] - (left_eye[0] + right_eye[0]) / 2) / eye_distance


def problem(faces: list[FaceBox], pose: str) -> str:
    """What to do differently, in words for the person in the photo. Empty when the photo is good."""
    if pose not in POSES:
        raise ValueError(f"Unknown pose {pose!r}")
    if not faces:
        return "No face found. Face the light and keep your whole head in the picture."
    main = max(faces, key=lambda f: f.area)
    if sum(f.area > main.area * BACKGROUND_AREA_RATIO for f in faces) > 1:
        return "More than one face found. Only one person should be in the picture."
    if main.bbox[2] - main.bbox[0] < MIN_FACE_PIXELS:
        return "Move closer to the camera."
    amount = turn(main)
    if pose == "straight":
        return "" if abs(amount) < STRAIGHT_BELOW else "Look straight at the camera."
    if pose == "right":
        amount = -amount
    if amount < -TURNED_ABOVE:
        return f"That is the other side. Turn your head to your {pose}."
    if amount < TURNED_ABOVE:
        return f"Turn your head a little more to your {pose}."
    return "Turn back a little, so both eyes are visible." if amount > TOO_FAR_ABOVE else ""
