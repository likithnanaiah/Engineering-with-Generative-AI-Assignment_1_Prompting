from typing import Literal
from pydantic import BaseModel, Field

ConflictType = Literal[
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
]


class ConflictAnalysis(BaseModel):
    conflicting_claim: str = Field(
        description="The core claim on which Paper A and Paper B disagree."
    )
    conflict_type: ConflictType = Field(
        description="One of the allowed conflict categories."
    )
    explanation: str = Field(
        description="Two to four sentences explaining the disagreement and why it arises."
    )


ZERO_SHOT_PROMPT = """You are analyzing two scientific papers to identify a substantive conflict.
Read Paper A and Paper B carefully and return JSON with:
- "conflicting_claim": the main claim on which the papers disagree
- "conflict_type": one of ["contradictory_results", "methodological_disagreement", "replication_failure", "definition_scope_mismatch", "effect_size_disagreement", "outdated_information"]
- "explanation": two to four sentences explaining the disagreement

Paper A:
{paper_a_text}

Paper B:
{paper_b_text}
"""

STRUCTURED_FEW_SHOT_PROMPT = """Compare Paper A and Paper B across:
1. Core claims
2. Experimental setup, scope, and evaluation metrics
3. Empirical findings and reasons for disagreement

Then return JSON with "conflicting_claim", "conflict_type", and "explanation" (2 to 4 sentences).
Allowed "conflict_type" values:
contradictory_results, methodological_disagreement, replication_failure, definition_scope_mismatch, effect_size_disagreement, outdated_information

Example output:
{{
  "conflicting_claim": "Method X reliably beats baseline Y across all settings.",
  "conflict_type": "definition_scope_mismatch",
  "explanation": "Paper A reports strong gains for Method X on structured benchmarks. Paper B tests Method X on noisy real-world data and finds no advantage over simpler baselines. The difference stems from dataset conditions and evaluation scope rather than a direct contradiction on identical inputs."
}}

Paper A:
{paper_a_text}

Paper B:
{paper_b_text}
"""