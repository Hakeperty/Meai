"""meai — fully local Swedish meeting transcription and Q&A.

Importing this package redirects all third-party model/data caches into the
repo (see ``meai.paths``), so it must happen before torch or transformers.
"""

from __future__ import annotations

from . import paths  # noqa: F401  (import for its cache-redirection side effect)

__version__ = "0.1.0"
