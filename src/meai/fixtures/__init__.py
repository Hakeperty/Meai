"""Generated test material.

There is no real meeting recording to test against, so the repo builds its own:
a short multi-speaker Swedish conversation with a known ground-truth script,
plus supporting documents containing specific findable facts. Everything the
tests assert against comes from ``meeting_script.py``.
"""

from .meeting_script import GROUND_TRUTH, SCRIPT, Utterance  # noqa: F401
