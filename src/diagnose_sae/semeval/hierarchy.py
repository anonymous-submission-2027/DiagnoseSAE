"""The official SemEval-2023 Task 3 persuasion hierarchy: 23 techniques -> 6 parents.

English gold contains no spans for Appeal_to_Time, Appeal_to_Values,
Consequential_Oversimplification or Questioning_the_Reputation.
All six parents occur in all six languages, so the projection makes the label space
uniform across languages.

Scoring a technique by its first token alone would merge the six "Appeal to ..."
techniques, which belong to three different parents; the readout therefore scores full
technique names (readout.TechniqueReadout).
"""
from __future__ import annotations

PARENT: dict[str, list[str]] = {
    "Attack_on_Reputation": ["Name_Calling-Labeling", "Guilt_by_Association", "Doubt",
                             "Appeal_to_Hypocrisy", "Questioning_the_Reputation"],
    "Justification": ["Flag_Waving", "Appeal_to_Authority", "Appeal_to_Popularity",
                      "Appeal_to_Values", "Appeal_to_Fear-Prejudice"],
    "Distraction": ["Straw_Man", "Red_Herring", "Whataboutism"],
    "Simplification": ["Causal_Oversimplification", "False_Dilemma-No_Choice",
                       "Consequential_Oversimplification"],
    "Call": ["Slogans", "Conversation_Killer", "Appeal_to_Time"],
    "Manipulative_Wording": ["Loaded_Language", "Obfuscation-Vagueness-Confusion",
                             "Exaggeration-Minimisation", "Repetition"],
}

PARENTS: list[str] = list(PARENT)
CHILD_TO_PARENT: dict[str, str] = {c: p for p, v in PARENT.items() for c in v}


def project(values, *, strict: bool = True):
    """Map a per-row label list (or single label) from 23 techniques onto 6 parents.

    A row's parent set is the set of parents of its techniques, so a document
    naming two techniques from one category collapses to one parent -- the projection
    asks which kind of persuasion is present.
    """
    out = []
    for v in values:
        if v is None or (isinstance(v, float) and v != v):
            out.append(v)
            continue
        items = list(v) if isinstance(v, (list, tuple, set)) else [v]
        ps = []
        for x in items:
            p = CHILD_TO_PARENT.get(str(x))
            if p is None:
                if strict:
                    raise KeyError(f"technique not in the SemEval hierarchy: {x!r}")
                continue
            if p not in ps:
                ps.append(p)
        out.append(ps if isinstance(v, (list, tuple, set)) else (ps[0] if ps else None))
    return out
