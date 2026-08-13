"""
Local skill retrieval for E5.

The proposal (§6) requires retrieval precision to be measured on the *local curated
library*, NOT GA's remote skill API. A core thesis constraint is: NO embedding pre-filter
(an embedding index reintroduces the text blind spot behavioural equivalence removes).

So retrieval here is a deliberately simple, deterministic lexical scorer over the skill
source code (skills are pure `.py` functions; SOPs are absent in this corpus). It ranks
skills by token overlap between the task question and the skill's identifier/source tokens.
This is enough to (a) decide which top-k skills to inject into the solver prompt, and
(b) compute precision@k. It is intentionally NOT semantic — the thesis argument is about
curation safety (dedup/deprecation/regret), not about building a better retriever.

Deterministic: same query + same library => same ranking (ties broken by skill_id).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from skill_model import Skill

_TOKEN = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
# Python/pandas boilerplate that carries no task signal — drop so overlap reflects intent.
_STOP = {
    "import", "pandas", "as", "pd", "numpy", "np", "def", "return", "df", "read_csv",
    "file_path", "self", "print", "the", "a", "an", "of", "and", "or", "in", "on", "for",
    "is", "to", "from", "with", "by", "value", "values", "col", "cols", "column", "columns",
    "data", "dataframe", "result", "using", "calculate", "compute", "find", "get",
}


def _tokenize(text: str) -> set[str]:
    return {t.lower() for t in _TOKEN.findall(text or "") if len(t) > 2} - _STOP


@dataclass
class Retrieved:
    skill: Skill
    score: float


class LexicalRetriever:
    """Token-overlap retriever over skill source. No embeddings (thesis constraint)."""

    def __init__(self, skills: list[Skill]):
        self.skills = list(skills)
        # Precompute each skill's token bag from its identifier + source code.
        self._bags: dict[str, set[str]] = {}
        for s in self.skills:
            src = ""
            try:
                src = s.source_code
            except OSError:
                pass
            name_tokens = _tokenize(s.script_path.stem)
            self._bags[s.skill_id] = _tokenize(src) | name_tokens

    def retrieve(self, query: str, k: int = 5) -> list[Retrieved]:
        """Return the top-k skills for `query`, most relevant first (deterministic)."""
        q = _tokenize(query)
        scored: list[Retrieved] = []
        for s in self.skills:
            bag = self._bags[s.skill_id]
            overlap = len(q & bag)
            # Jaccard-ish: reward overlap, lightly penalise huge bags so a generic skill
            # doesn't dominate purely by size.
            score = overlap / (len(q | bag) or 1)
            scored.append(Retrieved(skill=s, score=score))
        # Sort by score desc, then skill_id for a stable, reproducible order.
        scored.sort(key=lambda r: (-r.score, r.skill.skill_id))
        return scored[:k]
