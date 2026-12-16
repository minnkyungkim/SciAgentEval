# SciAgentEval | Project owner and maintainer: Minnkyung Kim (2026). Rights and attribution: see NOTICE.md.
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
Label = Literal["yes", "no", "maybe"]
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
class Task(Strict):
    pmid: str
    question: str
    sections: tuple[str, ...]
    year: str
    @model_validator(mode="after")
    def valid(self):
        if not self.pmid.isdigit() or not self.question.strip() or not self.sections or any(not s.strip() for s in self.sections):
            raise ValueError("nonempty question/evidence and numeric PMID required")
        return self
class Gold(Strict):
    pmid: str
    label: Label
class Prediction(Strict):
    pmid: str
    system: str
    answer: Label
    probabilities: dict[Label, float]
    citation_index: int = Field(ge=0)
    @model_validator(mode="after")
    def valid_probability(self):
        if set(self.probabilities) != {"yes","no","maybe"} or any(not 0 <= p <= 1 for p in self.probabilities.values()) or abs(sum(self.probabilities.values())-1)>1e-6:
            raise ValueError("invalid simplex")
        if self.probabilities[self.answer] < max(self.probabilities.values()) - 1e-9:
            raise ValueError("answer must be an argmax")
        return self
class Candidate(Strict):
    answer: Label
    response: str
class JudgeTask(Strict):
    pair_id: str
    question: str
    evidence: tuple[str, ...]
    A: Candidate
    B: Candidate
class Judgment(Strict):
    pair_id: str
    choice: Literal["A","B","abstain"]
    confidence: Literal["low","medium","high"]
    evidence_index: int | None = Field(default=None, ge=0)
    reason: str = Field(min_length=3, max_length=350)
