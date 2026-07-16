"""ai_designer package.

This package implements a prototype desktop application for AI‑assisted
interior and exterior design.  It exposes modules for project
management, image generation and editing, chat assistance and a Tk
interface.  See the README.md file for a high‑level overview and
instructions.
"""

from . import config as config
from . import project_manager as project_manager
from . import image_module as image_module
from . import chat_module as chat_module
from . import utils as utils

# Convenience entry point
def run() -> None:
    """Launch the GUI application via package."""
    from .main_app import main
    main()

__all__ = [
    "config",
    "project_manager",
    "image_module",
    "chat_module",
    "utils",
    "run",
]