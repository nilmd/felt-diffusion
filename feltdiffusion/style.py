# Compact CLIP prompt: SD1.5 has a much shorter prompt context than ChatGPT.
PROMPT = (
    "small colorful hand-drawn felt-tip marker doodle, preserve subjects and pose, "
    "simple playful organic shapes, vivid ink, visible short overlapping marker strokes, "
    "minimal faces, flat colors, isolated vignette, clean pure white background"
)
NEGATIVE = (
    "photograph, full scenery, detailed face, realistic lighting, crayon, pencil, "
    "watercolor, thick black outlines, vector, 3d, gradients, text, frame"
)

def subject_prompt(subject: str) -> str:
    """Short, content-anchored prompt for the E02 comparison (not a product UI)."""
    subject = subject.strip()
    if not subject or len(subject) > 100:
        raise ValueError("Provide a short subject description (1–100 characters).")
    return (
        f"hand-drawn felt-tip marker illustration of {subject}, "
        "isolated on pure white paper, colorful flat ink shapes, visible overlapping "
        "marker strokes, simple organic silhouette, naive sketchbook doodle, minimal detail"
    )
