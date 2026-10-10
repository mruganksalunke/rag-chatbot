from dataclasses import dataclass, field
from typing import List, Dict, Any


@dataclass
class ConversationTurn:
    """
    One completed conversation turn.

    result_test_names stores test entities returned or discussed
    in the turn. These names are context only; they are not a
    factual authority.
    """

    user_question: str
    resolved_question: str
    assistant_answer: str
    route: str
    result_test_names: List[str] = field(default_factory=list)

    def to_context_dict(self) -> Dict[str, Any]:
        return {
            "user_question": self.user_question,
            "resolved_question": self.resolved_question,
            "assistant_answer": self.assistant_answer,
            "route": self.route,
            "result_test_names": list(self.result_test_names),
        }


class SessionState:
    """
    In-memory working memory for one chatbot session.

    PennCNB facts must still come from the structured catalog
    or retrieved approved documents. Session state is used only
    to resolve conversational references.
    """

    def __init__(self, max_turns=8):
        self.max_turns = max_turns
        self.turns = []

    def add_turn(
        self,
        user_question,
        resolved_question,
        assistant_answer,
        route,
        result_test_names=None,
    ):
        turn = ConversationTurn(
            user_question=user_question,
            resolved_question=resolved_question,
            assistant_answer=assistant_answer,
            route=route,
            result_test_names=list(result_test_names or []),
        )

        self.turns.append(turn)

        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns:]

    def clear(self):
        self.turns = []

    def has_history(self):
        return bool(self.turns)

    def recent_turns(self, limit=6):
        return self.turns[-limit:]

    def recent_context(self, limit=6):
        return [
            turn.to_context_dict()
            for turn in self.recent_turns(limit=limit)
        ]

    def recent_test_names(self, limit=6):
        """
        Return unique test names seen in recent result sets,
        preserving most-recent conversational order.
        """

        names = []
        seen = set()

        for turn in reversed(self.recent_turns(limit=limit)):
            for name in turn.result_test_names:
                if name in seen:
                    continue

                seen.add(name)
                names.append(name)

        return names
