"""Standalone worker process for index building / candidate generation.

Invoked via `subprocess.run([sys.executable, __file__, input_pkl, output_pkl])` —
a PLAIN OS subprocess, not `multiprocessing.Pool`.

Why this exists (Entity_Resolution_Architecture.md Phase 14, Failure 8c): even
`multiprocessing.Pool(maxtasksperchild=1)` — chosen specifically so a fresh process
handled every index-build/candidate-generation task — was observed to accumulate an
abnormal number of OS handles (1.5M+, where a few hundred is normal) on this Windows
machine over repeated recycling, correlating with the process appearing to hang (low
CPU, no progress) rather than completing. A plain `subprocess.run()` call creates a
fully independent OS process with no shared pool/pipe machinery to leak across calls;
the OS unconditionally reclaims 100% of its resources (memory AND handles) the moment
it exits, which is the guarantee actually needed here.

Communicates via pickle files rather than stdout parsing because the payloads
(numpy string arrays, a fitted TfidfVectorizer, sparse matrices) are not
text-serializable and pickle is exact.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.blocking.candidate_generation import CandidateStats, build_or_load_index, generate_candidates_for_partition  # noqa: E402


def main() -> None:
    input_path, output_path = Path(sys.argv[1]), Path(sys.argv[2])
    with open(input_path, "rb") as f:
        task = pickle.load(f)

    if task["mode"] == "build":
        if not task["cache_path"].exists():
            build_or_load_index(task["entity_ids"], task["names"], task["addrs"], task["cfg"], task["cache_path"])
        result = {"ok": True}
    elif task["mode"] == "candgen":
        index = build_or_load_index(None, None, None, task["cfg"], task["cache_path"])
        stats = CandidateStats()
        result = generate_candidates_for_partition(
            task["s1_ids"], task["s1_names"], task["s1_addrs"], index, task["cfg"], stats, return_details=True
        )
    else:
        raise ValueError(f"unknown mode {task['mode']!r}")

    with open(output_path, "wb") as f:
        pickle.dump(result, f, protocol=pickle.HIGHEST_PROTOCOL)


if __name__ == "__main__":
    main()
