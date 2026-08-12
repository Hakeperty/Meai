"""Retrieval over the attached documents.

Deliberate split of responsibility, and the reason this project has a RAG index
at all rather than putting everything in the prompt:

* the **meeting transcript** goes into the context in full, every time — recall
  of what was actually said needs to be nuanced, not retrieved piecemeal
* the **attached documents** are retrieved on demand — so memory stays flat as
  documents accumulate
"""

from .embed import Embedder  # noqa: F401
from .store import Hit, VectorStore  # noqa: F401
