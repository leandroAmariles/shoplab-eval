"""A fake chat preview for the intent comparison: each variant routes the questions the way the test says."""

from collections.abc import Sequence
from dataclasses import dataclass, field

from shoplab_eval.golden import ConversationTurnInput, GoldenCase
from shoplab_eval.retrieval_compare import IntentPreviewInfo, RetrievalPreviewResult


@dataclass
class Routing:
    """What one variant answers for one question."""

    docs: list[str]
    intent: str | None = "policy"
    fallback: str = "none"
    classify_millis: int = 10
    tokens_in: int | None = None
    tokens_out: int | None = None
    model_version: str | None = None
    predicted_class: str | None = None
    relaxed: bool = False


@dataclass
class FakeIntentPreview:
    """``answers[variant][question]`` is the routing; a variant without entry answers like ``none``."""

    answers: dict[str, dict[str, Routing]]
    default_docs: dict[str, list[str]]
    omit_block_for: set[str] = field(default_factory=set)
    calls: list[tuple[str, int, str | None]] = field(default_factory=list)

    def preview(
        self,
        question: str,
        history: Sequence[ConversationTurnInput],
        limit: int,
        search_mode: str = "VECTOR",
        rerank: bool | None = None,
        classifier: str | None = None,
    ) -> RetrievalPreviewResult:
        self.calls.append((question, limit, classifier))
        routing = self.answers.get(classifier or "none", {}).get(question)
        if classifier is None or classifier in self.omit_block_for:
            docs = routing.docs if routing else self.default_docs[question]
            return RetrievalPreviewResult(question, (question,), False, None, tuple(docs[:limit]))
        if routing is None:
            docs = self.default_docs[question]
            info = IntentPreviewInfo(classifier, None, None, None, None, "disabled", False, False, 0)
            return RetrievalPreviewResult(question, (question,), False, None, tuple(docs[:limit]), intent=info)
        filtered = routing.fallback == "none"
        info = IntentPreviewInfo(
            classifier=classifier,
            predicted_class=routing.predicted_class,
            intent=routing.intent if filtered else None,
            confidence=0.9 if filtered else 0.0,
            model_version=routing.model_version,
            fallback=routing.fallback,
            filtered=filtered,
            relaxed=routing.relaxed,
            classify_millis=routing.classify_millis,
            tokens_in=routing.tokens_in,
            tokens_out=routing.tokens_out,
        )
        return RetrievalPreviewResult(question, (question,), False, None, tuple(routing.docs[:limit]), intent=info)


def golden_case(case_id: str, question: str, expected: str, category: str = "payments") -> GoldenCase:
    return GoldenCase(
        id=case_id,
        question=question,
        reference_answer="respuesta",
        expected_documents=(expected,),
        category=category,
    )
