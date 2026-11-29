"""Context compression applied to retrieved passages before generation.

``compression_method`` picks the method:

* ``extractive``: the query-overlap sentence filter (in the search orchestrator);
* ``abstractive``: an LLM rewrites each passage to the query's facts;
* ``llmlingua2``: LLMLingua-2 token classification (:mod:`.llmlingua`).
"""

from .llmlingua import (
    LLMLINGUA2_METHOD,
    LLMLingua2Compressor,
    LLMLinguaUnavailable,
    get_llmlingua2_compressor,
)

__all__ = [
    "LLMLINGUA2_METHOD",
    "LLMLingua2Compressor",
    "LLMLinguaUnavailable",
    "get_llmlingua2_compressor",
]
