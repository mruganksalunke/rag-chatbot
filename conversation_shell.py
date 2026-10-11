"""Lightweight conversational shell for the PennCNB assistant.

This module handles only non-factual interface conversation such as greetings,
identity, capabilities, help, thanks, goodbye, and a small set of casual
small-talk prompts. It deliberately defaults everything else to the grounded
PennCNB knowledge pipeline.

No PennCNB factual claims are answered here.
"""

import re


ROUTE_NAME = "conversation_shell"


RESPONSES = {
    "greeting": (
        "Hi! I’m the PennCNB Knowledge Assistant. I can help with PennCNB "
        "tests, administration procedures, ProctTrack, assessment workflows, "
        "test durations and domains, and other topics covered by the approved "
        "PennCNB resources. What would you like to know?"
    ),
    "identity": (
        "I’m the PennCNB Knowledge Assistant. I’m designed to answer questions "
        "using approved PennCNB documentation and structured reference data, "
        "and I cite the sources used for factual answers. Ask me about a test, "
        "administration procedure, ProctTrack, or another PennCNB workflow."
    ),
    "capabilities": (
        "I can help with PennCNB tests and their characteristics, test domains "
        "and listed durations, administration procedures, ProctTrack and "
        "assessment tracking, local-laptop workflows, support procedures, and "
        "other topics covered by the PennCNB resources available to me."
    ),
    "help": (
        "You can ask questions such as “How do I skip a test?”, “What does the "
        "Penn N-Back Test measure?”, “How do I use ProctTrack?”, or “Which tests "
        "take more than 5 minutes?”. You can also ask follow-up questions like "
        "“Which of those is shortest?” or “Can you tell me more about how to use "
        "it?”"
    ),
    "thanks": (
        "You’re welcome. If you have another PennCNB question, feel free to ask."
    ),
    "goodbye": (
        "Take care. You can come back anytime if you need help with PennCNB "
        "documentation, tests, or administration procedures."
    ),
    "casual_out_of_scope": (
        "I’m primarily designed to help with PennCNB questions rather than "
        "general conversation. Try asking me about a PennCNB test, an "
        "administration procedure, ProctTrack, assessment tracking, or another "
        "topic covered by the available PennCNB resources."
    ),
}


def _normalize(text):
    if not isinstance(text, str):
        return ""

    text = text.strip().lower()
    text = text.replace("’", "'")
    text = re.sub(r"[!?.,;:]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _matches_any(text, patterns):
    return any(
        re.fullmatch(pattern, text, flags=re.IGNORECASE)
        for pattern in patterns
    )


GREETING_PATTERNS = [
    r"(?:hi|hello|hey)",
    r"(?:hi|hello|hey) there",
    r"good (?:morning|afternoon|evening)",
    r"greetings",
]

IDENTITY_PATTERNS = [
    r"who are you",
    r"what are you",
    r"what is this",
    r"what is this (?:assistant|chatbot|bot)",
    r"who is this",
    r"what(?:'s| is) your name",
    r"are you (?:a )?(?:bot|chatbot|assistant)",
]

CAPABILITY_PATTERNS = [
    r"what can you do",
    r"what can you help (?:me )?with",
    r"what do you help (?:me )?with",
    r"how can you help(?: me)?",
    r"what kinds? of questions can i ask(?: you)?",
    r"what questions can i ask(?: you)?",
    r"what can i ask(?: you)?",
    r"what do you know about",
]

HELP_PATTERNS = [
    r"help",
    r"help me",
    r"i need help",
    r"how do i use (?:this|the chatbot|the assistant)",
    r"how should i use (?:this|the chatbot|the assistant)",
    r"give me some examples",
    r"show me some example questions",
]

THANKS_PATTERNS = [
    r"thanks",
    r"thank you",
    r"thanks a lot",
    r"thank you very much",
    r"got it thanks",
    r"got it thank you",
    r"perfect thanks",
    r"perfect thank you",
    r"that(?:'s| is) helpful",
    r"appreciate it",
]

GOODBYE_PATTERNS = [
    r"bye",
    r"goodbye",
    r"see you",
    r"see you later",
    r"talk to you later",
    r"take care",
]

CASUAL_PATTERNS = [
    r"how are you",
    r"how(?:'s| is) it going",
    r"what(?:'s| is) up",
    r"tell me a joke",
    r"say something funny",
    r"what(?:'s| is) your favorite color",
    r"where are you from",
]


def classify_conversation_intent(message):
    """Return a shell intent for clear conversational messages.

    The classifier is intentionally conservative. If a message does not match
    one of the bounded conversational forms below, None is returned and the
    message proceeds through the normal grounded PennCNB pipeline.
    """

    text = _normalize(message)

    if not text:
        return None

    if _matches_any(text, GREETING_PATTERNS):
        return "greeting"

    if _matches_any(text, IDENTITY_PATTERNS):
        return "identity"

    if _matches_any(text, CAPABILITY_PATTERNS):
        return "capabilities"

    if _matches_any(text, HELP_PATTERNS):
        return "help"

    if _matches_any(text, THANKS_PATTERNS):
        return "thanks"

    if _matches_any(text, GOODBYE_PATTERNS):
        return "goodbye"

    if _matches_any(text, CASUAL_PATTERNS):
        return "casual_out_of_scope"

    return None


def get_conversation_shell_response(message):
    """Return a deterministic shell response or None for knowledge questions."""

    intent = classify_conversation_intent(message)

    if intent is None:
        return None

    return {
        "intent": intent,
        "route": ROUTE_NAME,
        "answer": RESPONSES[intent],
    }
