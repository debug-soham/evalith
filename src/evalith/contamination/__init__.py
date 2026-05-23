"""Contamination checks: is this benchmark already in the training data?"""

from .canary import (
    BIGBENCH_CANARY,
    KNOWN_CANARIES,
    canary_guard,
    find_canaries,
    new_canary,
    strip_canaries,
)
from .index import NgramIndex
from .ngram import (
    jaccard,
    longest_common_token_run,
    ngram_hashes,
    ngrams,
    overlap_fraction,
    tokenize,
)
from .scan import (
    ContaminationReport,
    SampleFinding,
    probe_memorization,
    scan_task,
)

__all__ = [
    # n-gram primitives
    "tokenize",
    "ngrams",
    "ngram_hashes",
    "jaccard",
    "overlap_fraction",
    "longest_common_token_run",
    # index
    "NgramIndex",
    # canaries
    "BIGBENCH_CANARY",
    "KNOWN_CANARIES",
    "new_canary",
    "find_canaries",
    "strip_canaries",
    "canary_guard",
    # scanning
    "scan_task",
    "probe_memorization",
    "ContaminationReport",
    "SampleFinding",
]
