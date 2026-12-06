"""Shared constants for the GLM-5.4 showcase film."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILD = os.path.join(ROOT, "build")
ASSETS = os.path.join(ROOT, "assets")
OUT = os.path.join(ROOT, "output")
FONT_DIR = os.path.join(ASSETS, "fonts")
VOICE_DIR = os.path.join(BUILD, "voice")
BLEND_DIR = os.path.join(BUILD, "blend")
TIMELINE = os.path.join(BUILD, "timeline.json")

W, H = 3840, 2160
FPS = 30

# Palette (RGB, 0-255)
BLACK = (5, 5, 5)
GREEN = (182, 255, 0)
WHITE = (255, 255, 255)
GRAY = (148, 148, 148)
DIM = (92, 92, 92)
FAINT = (44, 44, 44)
PANEL = (14, 14, 14)

FONTS = {
    "inter": os.path.join(FONT_DIR, "Inter-Variable.ttf"),
    "mono": os.path.join(FONT_DIR, "JetBrainsMono-Variable.ttf"),
    "grotesk": os.path.join(FONT_DIR, "SpaceGrotesk-Variable.ttf"),
}

# Verified facts (Source: https://docs.z.ai/guides/llm/glm-5.4, retrieved 2026-12-05)
SOURCE_LINE = "Source: docs.z.ai/guides/llm/glm-5.4"
