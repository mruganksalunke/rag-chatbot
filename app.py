import os
import time
import traceback

import streamlit as st
from dotenv import load_dotenv


st.set_page_config(
    page_title="PennCNB Knowledge Assistant",
    page_icon="🧠",
    layout="centered",
)


# --------------------------------------------------
# Secrets / environment
# --------------------------------------------------

load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    try:
        streamlit_key = st.secrets["OPENAI_API_KEY"]
    except Exception:
        streamlit_key = None

    if streamlit_key:
        os.environ["OPENAI_API_KEY"] = str(streamlit_key)

if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY is not configured. Add it to your local .env "
        "file or to the app's Streamlit secrets."
    )
    st.stop()


# Import the PennCNB application only after the API key is available.
# chatbot.py and search.py initialize their OpenAI clients at import time.
try:
    from chatbot import process_question
    from session_state import SessionState
except Exception:
    traceback.print_exc()
    st.error(
        "The PennCNB assistant could not initialize. Check the server logs "
        "for the startup error."
    )
    st.stop()


# --------------------------------------------------
# Session helpers
# --------------------------------------------------


def new_backend_session():
    return SessionState()


def reset_conversation():
    st.session_state.backend_session = new_backend_session()
    st.session_state.messages = []


def ensure_session_state():
    if "backend_session" not in st.session_state:
        st.session_state.backend_session = new_backend_session()

    if "messages" not in st.session_state:
        st.session_state.messages = []


# --------------------------------------------------
# Safe debug summary
# --------------------------------------------------


def evidence_refinement_summary(trace):
    assessment = trace.get("evidence_assessment")

    if not assessment:
        return None

    initial = assessment.get("initial", {})
    after_continuity = assessment.get(
        "after_continuity",
        initial,
    )
    final = assessment.get("final", {})
    continuity = assessment.get(
        "continuity_expansions",
        [],
    )
    retries = assessment.get(
        "retrieval_retries",
        [],
    )

    continuity_new = sum(
        len(item.get("new_evidence_ids", []))
        for item in continuity
    )

    return {
        "initial": initial.get("overall_status"),
        "continuity_attempted": assessment.get(
            "continuity_attempted",
            False,
        ),
        "continuity_new": continuity_new,
        "after_continuity": after_continuity.get(
            "overall_status"
        ),
        "retry_attempted": assessment.get(
            "retry_attempted",
            False,
        ),
        "retries": len(retries),
        "final": final.get("overall_status"),
    }


def verifier_summary(trace):
    verification = trace.get("answer_verification")

    if not isinstance(verification, dict):
        return None

    for key in (
        "final_decision",
        "decision",
        "status",
    ):
        value = verification.get(key)
        if value is not None:
            return value

    return None


def build_debug_summary(trace, runtime_seconds):
    summary = {
        "route": trace.get("route"),
        "conversation_intent": trace.get("conversation_intent"),
        "resolved_question": trace.get("resolved_question"),
        "result_test_names": trace.get("result_test_names", []),
        "evidence_items": len(trace.get("evidence", []) or []),
        "verifier": verifier_summary(trace),
        "runtime_seconds": round(runtime_seconds, 2),
    }

    dynamic_result = trace.get("dynamic_structured_result")
    if isinstance(dynamic_result, dict):
        summary["structured_dataset"] = dynamic_result.get("dataset_id")
        summary["structured_matches"] = dynamic_result.get("matched_record_count")

    refinement = evidence_refinement_summary(trace)
    if refinement:
        summary["evidence_refinement"] = refinement

    return summary


def render_debug(summary):
    if not summary:
        return

    st.markdown(f"**Route:** `{summary.get('route')}`")

    if summary.get("conversation_intent"):
        st.markdown(
            "**Conversation intent:** "
            f"`{summary['conversation_intent']}`"
        )

    st.markdown(
        "**Resolved question:** "
        f"{summary.get('resolved_question') or '—'}"
    )
    st.markdown(
        "**Evidence items:** "
        f"{summary.get('evidence_items', 0)}"
    )
    st.markdown(
        "**Verifier:** "
        f"`{summary.get('verifier') or 'n/a'}`"
    )
    st.markdown(
        "**Runtime:** "
        f"{summary.get('runtime_seconds', 0):.2f} seconds"
    )

    if summary.get("structured_dataset"):
        st.markdown(
            "**Structured dataset:** "
            f"`{summary['structured_dataset']}` "
            f"({summary.get('structured_matches', 0)} matching records)"
        )

    names = summary.get("result_test_names", [])
    if names:
        st.markdown(
            "**Result test names:** "
            + ", ".join(names)
        )

    refinement = summary.get("evidence_refinement")
    if refinement:
        st.markdown("**Evidence refinement:**")
        st.json(refinement)


# --------------------------------------------------
# UI
# --------------------------------------------------

ensure_session_state()

st.title("PennCNB Knowledge Assistant")
st.caption(
    "Internal testing interface for answers grounded in approved "
    "PennCNB resources."
)

with st.sidebar:
    st.header("Testing controls")

    show_debug = st.checkbox(
        "Show debug details",
        value=False,
        help=(
            "Shows routing, evidence status, verifier outcome, and runtime. "
            "It does not expose model chain-of-thought."
        ),
    )

    if st.button(
        "New conversation",
        use_container_width=True,
    ):
        reset_conversation()
        st.rerun()

    st.divider()
    st.caption(
        "For documentation testing only. Do not enter participant-level "
        "or other sensitive research data."
    )

if not st.session_state.messages:
    st.info(
        "Ask a question about PennCNB tests, administration, procedures, "
        "or the approved reference material."
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if (
            show_debug
            and message["role"] == "assistant"
            and message.get("debug")
        ):
            with st.expander("Debug details"):
                render_debug(message["debug"])

prompt = st.chat_input("Ask a PennCNB question")

if prompt:
    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt,
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            started = time.perf_counter()

            try:
                trace = process_question(
                    prompt,
                    session_state=(
                        st.session_state.backend_session
                    ),
                )
                runtime = time.perf_counter() - started
                answer = trace["answer"]
                debug_summary = build_debug_summary(
                    trace,
                    runtime,
                )

            except Exception as exc:
                runtime = time.perf_counter() - started
                traceback.print_exc()

                answer = (
                    "The assistant encountered an internal error while "
                    "processing that question. Please try again or contact "
                    "the test administrator."
                )

                debug_summary = {
                    "route": "error",
                    "resolved_question": prompt,
                    "result_test_names": [],
                    "evidence_items": 0,
                    "verifier": None,
                    "runtime_seconds": round(runtime, 2),
                    "error_type": type(exc).__name__,
                }

        st.markdown(answer)

        if show_debug:
            with st.expander("Debug details"):
                render_debug(debug_summary)
                if debug_summary.get("error_type"):
                    st.markdown(
                        "**Error type:** "
                        f"`{debug_summary['error_type']}`"
                    )

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer,
            "debug": debug_summary,
        }
    )
