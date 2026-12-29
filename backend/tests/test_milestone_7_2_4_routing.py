"""Milestone 7.2.4 — Deterministic conversational intent routing regression tests (55+ cases)."""

import pytest

from app.voice.routing import is_termination_command, route_utterance

DENTAL_TOOLS = {"check_appointment_availability", "prepare_appointment_booking"}
PROPERTY_TOOLS = {"search_properties", "get_property_details", "check_property_availability"}


# --- 1. Conversation termination (explicit final only) ---
@pytest.mark.parametrize(
    "text",
    [
        "End this conversation.",
        "End the call.",
        "Disconnect the call.",
        "Please hang up.",
        "Stop this call.",
        "Hang up.",
        "Hang up now.",
        "Please end this conversation.",
        "Okay, end the call.",
        "End the session please.",
        "Close this call.",
        "Terminate the conversation.",
        "Disconnect now.",
        "I'm done, please hang up.",
        "That's all, end the call.",
        "Goodbye, please end the conversation.",
    ],
)
def test_termination_commands_route_and_skip_rag(text: str) -> None:
    dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.category == "conversation_termination"
    assert dec.terminate_call is True
    assert dec.should_retrieve is False
    # Never terminate on interim transcripts alone.
    assert is_termination_command(text, is_final=False) is False
    interim_dec = route_utterance(text, is_final=False, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert interim_dec.terminate_call is False


# --- 2. Non-termination lookalikes (must NOT terminate!) ---
@pytest.mark.parametrize(
    "text",
    [
        "Stop.",
        "Wait.",
        "Don't end the call.",
        "Please do not end the conversation.",
        "How do I end this conversation?",
        "Can we stop discussing appointments?",
        "Wait, don't hang up.",
        "What happens if I disconnect the call?",
    ],
)
def test_non_termination_lookalikes_do_not_terminate(text: str) -> None:
    assert is_termination_command(text, is_final=True) is False
    dec = route_utterance(text, is_final=True, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.terminate_call is False


# --- 3. Explicit stop / pause ---
@pytest.mark.parametrize(
    "text",
    [
        "Stop.",
        "Wait.",
        "Pause.",
        "Hold on.",
        "One second.",
        "Wait please.",
        "Let me finish.",
        "Stop talking.",
    ],
)
def test_explicit_stop_pause_skips_rag(text: str) -> None:
    dec = route_utterance(text, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.category == "explicit_stop_pause"
    assert dec.pause_only is True
    assert dec.terminate_call is False
    assert dec.should_retrieve is False


# --- 4. Clear conversational statements that MUST skip RAG ---
@pytest.mark.parametrize(
    ("text", "expected_category"),
    [
        ("Hello, how are you?", "greeting_small_talk"),
        ("Hi there, how are you doing?", "greeting_small_talk"),
        ("Good morning!", "greeting_small_talk"),
        ("Hey, how's it going?", "greeting_small_talk"),
        ("Good afternoon, how are you today?", "greeting_small_talk"),
        ("Who are you?", "greeting_small_talk"),
        ("My name is Tufail Ahmed.", "personal_introduction"),
        ("Actually, my name is Ahmed.", "personal_introduction"),
        ("I'm Tufail Ahmed.", "personal_introduction"),
        ("You can call me Tufail.", "personal_introduction"),
        ("Change my name to Rahul Sharma.", "personal_introduction"),
        ("I live in Guwahati in Assam.", "personal_location_statement"),
        ("I'm from Bengaluru.", "personal_location_statement"),
        ("I stay in Six Mile.", "personal_location_statement"),
        ("I am based in Hyderabad.", "personal_location_statement"),
        ("Thank you.", "contextual_acknowledgement"),
        ("Thanks a lot!", "contextual_acknowledgement"),
        ("Okay, that sounds good.", "contextual_acknowledgement"),
        ("Got it, thanks.", "contextual_acknowledgement"),
        ("Alright, perfect.", "contextual_acknowledgement"),
        ("Sounds great.", "contextual_acknowledgement"),
        ("No problem.", "contextual_acknowledgement"),
        ("What did I just say?", "contextual_acknowledgement"),
    ],
)
def test_conversational_statements_skip_rag(text: str, expected_category: str) -> None:
    dec = route_utterance(text, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.category == expected_category
    assert dec.should_retrieve is False


# --- 5. Knowledge & mixed questions that MUST preserve RAG ---
@pytest.mark.parametrize(
    "text",
    [
        "Where is your clinic located?",
        "Do you provide treatment in Guwahati?",
        "What is the root canal price?",
        "How much does a root canal cost?",
        "What is the cancellation policy?",
        "Does the price include a crown?",
        "Hello, what are your opening hours?",
        "I live in Guwahati. Do you have a branch here?",
        "Do you accept dental insurance?",
        "What are the aftercare steps after an extraction?",
        "Are there any hidden fees for dental cleaning?",
        "How much is a root canal and do you have slots tomorrow?",
        "What is your cancellation policy if I book an appointment tomorrow?",
        "Tell me about your clinic services.",
        "Can you explain the warranty on implants?",
    ],
)
def test_knowledge_and_mixed_questions_preserve_rag(text: str) -> None:
    dec = route_utterance(text, has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert dec.should_retrieve is True
    assert dec.category in ("knowledge_request", "mixed_knowledge_and_business")


# --- 6. Context-bound tool & pending booking routing ---
@pytest.mark.parametrize(
    ("text", "kwargs", "expected_cat", "expected_rag"),
    [
        ("Yes.", {"has_pending_booking": True}, "pending_booking_response", False),
        ("No, cancel it.", {"has_pending_booking": True}, "pending_booking_response", False),
        ("No, what is the cancellation fee?", {"has_pending_booking": True}, "knowledge_request", True),
        ("The first one please.", {"has_recent_slots": True}, "business_tool_request", False),
        ("Make it 4 PM instead.", {"has_recent_slots": True}, "business_tool_request", False),
        ("Do you have appointment tomorrow?", {}, "business_tool_request", False),
        ("When do you have appointment availability?", {}, "business_tool_request", False),
        ("Tufail Ahmed", {"last_assistant_text": "What name should I put the appointment under?"}, "business_tool_request", False),
        ("9876543210", {"last_assistant_text": "What is your phone number?"}, "business_tool_request", False),
    ],
)
def test_contextual_tool_and_booking_routing(
    text: str, kwargs: dict, expected_cat: str, expected_rag: bool
) -> None:
    dec = route_utterance(text, has_ready_documents=True, enabled_tools=DENTAL_TOOLS, **kwargs)
    assert dec.category == expected_cat
    assert dec.should_retrieve is expected_rag


def test_property_tool_routing() -> None:
    dec = route_utterance(
        "Show me 2 BHK apartments under 60 lakh.",
        has_ready_documents=True,
        enabled_tools=PROPERTY_TOOLS,
    )
    assert dec.category == "business_tool_request"
    assert dec.should_retrieve is False


def test_session_memory_present_tense_skips_rag_but_preserves_knowledge() -> None:
    mem = route_utterance("What is my name?", has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert mem.should_retrieve is False
    assert mem.skip_reason == "session_memory"

    mem2 = route_utterance("What's my name?", has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert mem2.should_retrieve is False
    assert mem2.skip_reason == "session_memory"

    know = route_utterance("What is my eligibility?", has_ready_documents=True, enabled_tools=DENTAL_TOOLS)
    assert know.should_retrieve is True
    assert know.category == "knowledge_request"
