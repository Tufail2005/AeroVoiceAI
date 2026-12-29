"""Authoritative deterministic context-aware conversational intent router.

Milestone 7.4.3 redesign:
- Positive knowledge-intent detection: RAG executes ONLY when the utterance
  (or active knowledge follow-up context) requests authorized business facts.
- Default for unrecognized / ambiguous conversation is NO retrieval.
- Lightweight clause-aware analysis strips greetings, agent name, politeness,
  and introduction prefixes for primary-intent analysis while NEVER mutating
  the original transcript.
- Zero external LLM calls, zero embedding calls, zero heavy local models.

Precedence order:
 1. Explicit conversation termination (final transcripts only, never negated).
 2. Explicit stop/pause & unfinished speech fragments.
 3. Session memory meta-questions ("what is my name?", "what did I just say?").
 4. Booking & cancellation safety responses (pending approval, refusal,
    cancellation request, beneficiary/patient correction).
 5. Explicit business knowledge requests & mixed knowledge + workflow requests.
 6. Active workflow responses (slot/time/ordinal/property/name/phone selection).
 7. Business tool requests (availability search, booking intent, property search).
 8. Compound / pure personal statements & introductions.
 9. Ordinary symptoms & third-party concerns (STT-tolerant, no RAG).
10. Greetings, small talk, & contextual acknowledgements.
11. Unresolved conversation (conversational/workflow/knowledge ambiguity).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Literal

ToolExecutionPolicy = Literal[
    "FORBIDDEN",
    "OPTIONAL",
    "REQUIRED_READ_ONLY",
    "WORKFLOW_CONTROLLED",
]

IntentCategory = Literal[
    "conversation_termination",
    "explicit_stop_pause",
    "incomplete_utterance",
    "conversational_correction",
    "personal_statement",
    "greeting_small_talk",
    "personal_introduction",
    "personal_location_statement",
    "contextual_acknowledgement",
    "pending_booking_response",
    "business_tool_request",
    "knowledge_request",
    "mixed_knowledge_and_business",
    "ambiguous_request",
]

_STRIP_NON_WORDS_RE = re.compile(r"[^a-z0-9'\s]+")

# --- 1. Explicit conversation termination (final transcripts only) ---
_TERMINATION_EXACT_RE = re.compile(
    r"^(?:(?:please|okay|ok|alright|thanks|thank you|bye|goodbye)\s+)?"
    r"(?:"
    r"end (?:this|the) (?:conversation|call|session|chat)"
    r"|disconnect(?: (?:this|the|my)?\s*(?:call|conversation|session))?(?: now| please)?"
    r"|hang up(?: (?:the )?(?:call|phone|now))?"
    r"|stop (?:this|the) (?:call|conversation|session)"
    r"|close (?:this|the) (?:call|conversation|session)"
    r"|terminate (?:this|the) (?:call|conversation|session)"
    r"|i(?:'m| am) done(?:,? (?:please )?(?:end (?:the |this )?(?:call|conversation)|hang up|goodbye|bye))?"
    r"|that(?:'s| is) all(?:,? (?:please )?(?:end (?:the |this )?(?:call|conversation)|hang up|goodbye|bye))"
    r"|(?:bye|goodbye)[,\s]+(?:please )?(?:end (?:the |this )?(?:call|conversation)|hang up|disconnect)"
    r")"
    r"(?: now| please)?$"
)
_TERMINATION_NEGATION_OR_META_RE = re.compile(
    r"\b(?:don't|do not|dont|not yet|never|how do i|how can i|how to|can you explain|"
    r"what happens if|why did|if i|discussing|talking about|about)\b"
)

# --- 2. Explicit stop / pause (must not terminate call) ---
_EXPLICIT_PAUSE_PHRASES = frozenset(
    {
        "stop",
        "wait",
        "pause",
        "wait please",
        "please stop",
        "hold on",
        "one second",
        "give me a second",
        "just a second",
        "just a moment",
        "let me finish",
        "stop talking",
        "pause for a second",
    }
)

# --- Clause-aware prefix stripping (never mutates original transcript) ---
_LEADING_GREETING_WORDS_RE = re.compile(
    r"^(?:(?:hi|hello|hey|good morning|good afternoon|good evening|namaste|ok|okay|alright|"
    r"thanks|thank you|oh|well|so|actually|uh|um|yeah|yes|please)(?:\s+(?:there|again))?\s+)+",
    re.IGNORECASE,
)
_LEADING_INTRO_CLAUSE_RE = re.compile(
    r"^(?:(?:my name is|i go by|you can call me|call me|this is|i am|i'm|myself)\s+"
    r"[a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,2}"
    r"(?:\s+from\s+[a-z][a-z'\-]*){0,1}"
    r"(?:\s+(?:and|also|but)\s+|\s*[,;]\s*|\s+(?=(?:do|does|did|are|is|can|could|would|will|what|when|where|how|who|why|i\s+(?:need|want|have|'d|'m|am)|check|book|show|find|tell|cancel))))",
    re.IGNORECASE,
)
_LEADING_CALLING_FOR_CLAUSE_RE = re.compile(
    r"^(?:i(?:'m| am)\s+)?(?:calling|asking|checking)\s+(?:for|on behalf of|regarding|about)\s+"
    r"(?:my\s+)?[a-z][a-z'\-]*(?:'s)?(?:\s+[a-z][a-z'\-]*){0,2}"
    r"(?:\s+(?:and|also|but)\s+|\s+(?=(?:do|does|did|are|is|can|could|would|will|what|when|where|how|who|why|check|book|show|find|tell)))",
    re.IGNORECASE,
)

# --- Pure greeting / small talk ---
_GREETING_ONLY_RE = re.compile(
    r"^(?:hi|hello|hey|namaste|good morning|good afternoon|good evening|hi there|hello there|hey there)"
    r"(?:\s+(?:there|again|aero|assistant))?"
    r"(?:\s+(?:how are you(?: doing(?: today)?| today)?|how's it going|how is it going|how do you do|what's up|how have you been|nice to meet you|hope you're doing well))?$"
)
_SMALL_TALK_ONLY_RE = re.compile(
    r"^(?:how are you(?: doing(?: today)?| today)?|how's it going|how is it going|"
    r"what(?:'s| is) your name|who are you|nice to meet you|hope you're doing well|"
    r"i(?:'m| am) (?:doing )?(?:good|fine|great|well|okay)(?: thanks| thank you)?)$"
)

# --- Contextual acknowledgements ---
_ACKNOWLEDGEMENT_TOKEN = (
    r"(?:ok|okay|alright|sure|great|nice|cool|good|got it|understood|i see|"
    r"sounds good|sounds great|that sounds good|that sounds great|that's fine|"
    r"no problem|perfect|wonderful|awesome|fine|right|makes sense|"
    r"thanks|thank you|thanks a lot|thank you so much|many thanks|appreciate it|"
    r"very much|so much|a lot|bye|goodbye|see you|have a (?:good|great|nice) day)"
)
_ACKNOWLEDGEMENT_RE = re.compile(rf"^{_ACKNOWLEDGEMENT_TOKEN}(?:\s+{_ACKNOWLEDGEMENT_TOKEN})*$")

# --- Personal introduction (name statement / correction) ---
_PERSONAL_INTRO_RE = re.compile(
    r"^(?:(?:actually|sorry|no|oh)\s+)?"
    r"(?:my name is|i go by|you can call me|call me|it's|this is|i am|i'm|myself|change my name to|my full name is)"
    r"\s+[a-z][a-z'\-]*(?:\s+[a-z][a-z'\-]*){0,3}"
    r"(?:\s+from\s+[a-z][a-z'\-]{1,25})?$"
)
_CALLING_FOR_ONLY_RE = re.compile(
    r"^(?:i(?:'m| am)\s+)?(?:calling|asking)\s+(?:for|on behalf of|regarding|about)\s+"
    r"(?:my\s+)?(?:friend|brother|sister|wife|husband|mom|mother|dad|father|son|daughter|"
    r"kid|child|colleague|partner|relative|parent|cousin|uncle|aunt|myself|me)"
    r"(?:'s\s+[a-z]+)?(?:\s+[a-z][a-z'\-]*){0,2}$"
)

# --- Personal location statement (NOT a business location / branch query) ---
_PERSONAL_LOCATION_RE = re.compile(
    r"^(?:(?:actually|oh|well)\s+)?"
    r"(?:i live in|i'm living in|i am living in|i stay in|i'm from|i am from|"
    r"i(?:'m| am) based in|i come from|i reside in|my city is|my location is|"
    r"i just moved to|i(?:'m| am) calling from)"
    r"\s+[a-z][a-z\s'\-]{1,40}$"
)

# --- Positive Knowledge Intent Signals (domain entities alone are NOT sufficient!) ---
# Strong factual nouns that almost always indicate a business-knowledge query.
_STRONG_KNOWLEDGE_NOUN_RE = re.compile(
    r"\b(?:policy|policies|cancellation|refund|refunds|refundable|fee|fees|cost|costs|price|prices|pricing|"
    r"charge|charges|rate|rates|hours|timing|timings|opening hours|working hours|business hours|"
    r"address|located|location|branch|branches|directions|parking|situated|"
    r"duration|insurance|insured|claim|claims|deductible|eligible|eligibility|qualify|"
    r"requirement|requirements|warranty|guarantee|discount|discounts|cheaper|covered|coverage|"
    r"document|documents|brochure|pdf|terms|condition|conditions|package|packages|"
    r"included|include|includes|additional|extra|advance|deposit|gst|tax|emi|"
    r"payment|payments|upi|cash|credit card|debit card|aftercare|preparation|prepare|"
    r"reports|holidays|public holidays|pediatric|emergency dental)\b"
)
# Factual question/request patterns (even without strong nouns above).
_KNOWLEDGE_PHRASE_RE = re.compile(
    r"\b(?:how much|how long|where is|where are|when do you (?:open|close)|"
    r"what time (?:do you|does the clinic|does your)|"
    r"are you (?:open|closed)|is the clinic open|"
    r"do you (?:provide|offer|accept|take|have a branch|charge|give discounts|do)|"
    r"does (?:the|it|that) (?:price|package|plan|cleaning|root canal|consultation|insurance) (?:include|cover)|"
    r"(?:is|are) (?:it|that|the [a-z]+|[a-z]+s?) (?:included|covered|refundable|free|extra|additional|required)|"
    r"tell me about (?:your |the )?(?:clinic|office|services|treatments|dentists|doctors|dr\.?\s+[a-z]+|experience|plans|packages)|"
    r"who are (?:the |your )?(?:dentists|doctors|specialists)|"
    r"what (?:services|treatments|procedures|documents|payment methods) (?:do you|should i|are)|"
    r"what happens if i (?:reschedule|cancel|miss|am late)|"
    r"can you explain|according to|explain the|can i get a refund)\b"
)
# "cancel" as a policy/refund question (vs a live cancellation action).
_CANCEL_KNOWLEDGE_RE = re.compile(
    r"\b(?:cancel\w*\s+(?:policy|policies|fee|fees|charge|charges|rules?|terms|window)|"
    r"if i cancel|when i cancel|before cancelling|refund.*cancel)\b"
)
# Short knowledge follow-ups valid ONLY when last_knowledge_subject is set.
_KNOWLEDGE_FOLLOWUP_RE = re.compile(
    r"^(?:and|what about|how about|is that|does that|does it|any|also)\b.*"
    r"\b(?:saturday|sunday|monday|tuesday|wednesday|thursday|friday|weekend|weekday|"
    r"cleaning|root canal|crown|consultation|whitening|implant|braces|extraction|"
    r"timing|timings|hours|price|cost|fee|gst|tax|extra|hidden|included|include|"
    r"cover|covered|refundable|refund|charges?|discount)\b"
)

# --- Explicit date / availability intent precedence (M7.4.3.6) ---
_EXPLICIT_DATE_PHRASE_RE = re.compile(
    r"\b("
    r"day after tomorrow"
    r"|tomorrow(?:\s+(?:morning|afternoon|evening))?"
    r"|today(?:\s+(?:morning|afternoon|evening))?"
    r"|this\s+(?:morning|afternoon|evening)"
    r"|tonight"
    r"|(?:next|this)\s+(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)"
    r"|(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?:\s+(?:the\s+)?\d{1,2}(?:st|nd|rd|th)?)?"
    r"|\d{4}-\d{2}-\d{2}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)(?:\s+\d{4})?"
    r"|(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?(?:\s+\d{4})?"
    r")\b",
    re.IGNORECASE,
)
_EXPLICIT_AVAILABILITY_QUESTION_RE = re.compile(
    r"\b(?:"
    r"do you have (?:any |an |another |some )?(?:appointment|appointments|slot|slots|opening|openings|consultation|cleaning|time)"
    r"|are there (?:any )?(?:appointment|appointments|slot|slots|opening|openings|times?)"
    r"|check (?:the )?(?:availability|available|slot|slots|appointment|appointments)"
    r"|what (?:slot|slots|time|times|appointment|appointments) (?:are|is) (?:available|open|free)"
    r"|show (?:me )?(?:another |the )?(?:appointment|appointments|slot|slots|consultation|cleaning|root canal|availability)"
    r"|is (?:the |that |dr\.?\s+[a-z]+|(?:first|second|third|other)\s+(?:doctor|dentist)|doctor|dentist)(?:\s+[a-z]+)? (?:available|free|open)"
    r"|what about\b"
    r"|how about\b"
    r"|any (?:appointment|appointments|slot|slots|opening|openings) (?:for|on|tomorrow|today|next|this)"
    r"|available (?:for|on|tomorrow|today|next|this)"
    r"|can i (?:get|have|see) (?:an |another )?(?:appointment|slot|consultation)"
    r")\b",
    re.IGNORECASE,
)
_EXPLICIT_DATE_CHANGE_RE = re.compile(
    r"\b(?:actually|instead|make it|move it to|change (?:it |the date )?to|switch (?:it )?to)\b",
    re.IGNORECASE,
)
_POST_CANCEL_RECHECK_ROUTE_RE = re.compile(
    r"\b(?:"
    r"(?:cancell?ed|previous|last|earlier|that|same)\s+(?:slot|appointment|time|booking)"
    r"|slot\s+i\s+(?:just\s+)?cancell?ed"
    r")\b.*\b(?:available|free|open|again|still|get|book|recheck)\b"
    r"|\b(?:can i get|is)\s+(?:that|the)\s+(?:same|cancell?ed|previous|earlier)\s+(?:slot|appointment|time)\b"
    r"|\bwhat\s+about\s+(?:the\s+)?(?:appointment|slot|booking)\s+i\s+(?:just\s+)?cancell?ed\b",
    re.IGNORECASE,
)

# --- Business tool cues ---
_DENTAL_TOOL_RE = re.compile(
    r"\b(?:appointment|appointments|slot|slots|book|booking|schedule|reschedule|"
    r"availability|available|opening(?!\s+hours)|openings|next available|earliest|"
    r"check (?:tomorrow|today|monday|tuesday|wednesday|thursday|friday|saturday|sunday|dr\.?|"
    r"availability|available|slots|appointments|for another day))\b"
)
_PROPERTY_TOOL_RE = re.compile(
    r"\b(?:bhk|bedroom|bedrooms|apartment|apartments|flat|flats|villa|villas|"
    r"property|properties|listing|listings|lakh|lakhs|crore|crores|"
    r"rent|buy|budget|under|below|furnished|semi-furnished|unfurnished|sqft|square feet)\b"
)

# --- Context-bound follow-up helpers ---
_DENTAL_CHANGE_RE = re.compile(
    r"\b(?:make it|move it|change it|reschedule|switch to|switch it|do|actually|instead|what about|how about)\b.*"
    r"\b(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|tomorrow|today|day after|morning|afternoon|evening|weekend|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b"
)
_ORDINAL_SELECTION_RE = re.compile(
    r"\b(?:first|second|third|fourth|fifth|last|option\s*[1-5]|number\s*[1-5]|slot\s*[1-5]|"
    r"the\s+[1-5](?:st|nd|rd|th)|one\s+at)\b"
)
_TIME_OR_DATE_REPLY_RE = re.compile(
    r"\b(?:\d{1,2}:\d{2}(?:\s*(?:am|pm|a\.m\.|p\.m\.))?|\d{1,2}\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock)|"
    r"tomorrow|today|day after|morning|afternoon|evening|weekend|"
    r"(?:at\s+)?(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
    r"(?:\s+(?:fifteen|thirty|forty[\s-]?five|o'?clock|am|pm|a\.m\.|p\.m\.|in the morning|in the afternoon|in the evening))?|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)(?![a-z])"
)
_CONTEXTUAL_SLOT_ACCEPTANCE_RE = re.compile(
    r"\b(?:this (?:one|slot)|that (?:one|slot)|that appointment|prefer (?:this|that)(?: (?:one|slot))?|"
    r"go with (?:it|this|that|the (?:first|second|third|last|previous) (?:one|slot))|"
    r"make it the (?:first|second|third|last) (?:one|slot)|"
    r"take (?:it|this|that|the (?:morning|afternoon|evening|first|second|third|last|previous|\d{1,2}(?::\d{2})?\s*(?:am|pm)) (?:one|slot))|"
    r"the previous one|earlier one|"
    r"(?:appointment|slot)\s+with\s+(?:dr\.?\s+)?[a-z]+)\b"
)
_NAME_PROMPT_RE = re.compile(
    r"\b(?:your name|what name|full name|whose name|under what name|name for the|name please|who is this for)\b"
)
_PHONE_PROMPT_RE = re.compile(
    r"\b(?:phone number|contact number|mobile number|your number|reach you)\b"
)
_PHONE_REPLY_RE = re.compile(r"^\+?[\d\s\-()]{7,15}$")
_FILTER_PROMPT_RE = re.compile(
    r"\b(?:budget|price range|which city|which area|which location|how many bedrooms|how many bhk|location)\b"
)
_CONFIRM_OR_DECLINE_RE = re.compile(
    r"^(?:yes|yeah|yep|sure|okay|ok|alright|please|go ahead|go for it|confirm|book it|confirm it|"
    r"can you confirm|no|nope|nah|don't book|do not book|don't want to book|do not want to book|"
    r"actually\s+(?:i\s+)?(?:don't|do not)\s+want\s+to\s+book|"
    r"actually\s+i(?:'ve|\s+have)?\s+changed\s+my\s+mind|i(?:'ve|\s+have)?\s+changed\s+my\s+mind|"
    r"leave it|cancel|cancel it|keep it|never mind|nevermind|forget it)\b"
)
_STRUCTURED_FILTER_RE = re.compile(
    r"\b(?:under|below|around|up to|budget|max|within)\s+(?:₹|\$|rs\.?\s*)?\d+(?:\.\d+)?\s*(?:lakh|lakhs|lac|crore|crores|cr|k|m)?\b"
    r"|\b\d+\s*(?:bhk|bedroom|bedrooms|bed|beds)\b"
)

_SESSION_MEMORY_PHRASES = frozenset(
    {
        "what did i just say",
        "repeat what i said",
        "can you repeat that",
        "say that again",
        "say that again please",
        "did i tell you my name already",
    }
)

_CONVERSATIONAL_CORRECTION_RE = re.compile(
    r"^(?:no[, ]+|sorry[, ]+|actually[, ]+|wait[, ]+|oh[, ]+)?"
    r"(?:i meant|i didn't mean|i did not mean|i said|what i meant was|not that[, ]+i meant|"
    r"correction|let me correct that)\b"
)

# STT-tolerant symptom / third-party concern statement (never triggers RAG alone).
_SYMPTOM_OR_CONCERN_RE = re.compile(
    r"\b(?:tooth\s*pain|teeth\s+pain|teeth\s+is\s+paining|paining|toothache|ache|aching|"
    r"hurts|hurting|swollen|swelling|bleeding|cavity|sensitive|sensitivity|"
    r"throbbing|molar|gum|gums|jaw|dental\s+problems?|unable\s+to\s+sleep|"
    r"couldn'?t\s+sleep|unable\s+to\s+eat|cannot\s+chew|can'?t\s+chew|"
    r"broke\s+(?:his|her|my|a)\s+(?:tooth|front\s+tooth)|tooth\s+is\s+shaking|"
    r"facing\s+some\s+pain|expecting\s+tooth\s+pain|experiencing\s+tooth)\b"
)

_PERSONAL_SYMPTOM_START_RE = re.compile(
    r"^(?:(?:actually|well|so|oh|and|yeah|yes|one of)\s+)*"
    r"(?:i have|i think i have|i've got|i got|i'm (?:having|experiencing|expecting|facing|feeling)|"
    r"i am (?:having|experiencing|expecting|facing|feeling)|my\s+(?:teeth|tooth|gum|gums|jaw|molar)|"
    r"it(?:'s|\s+is|\s+been)|it\s+(?:hurts|aches|started|began)|pain\s+started|started\s+|"
    r"(?:one\s+of\s+my\s+friends|my\s+(?:friend|brother|sister|wife|husband|mom|mother|dad|father|son|daughter|kid|child|colleague|partner|relative|parent|cousin|uncle|aunt)|he(?:'s)?|she(?:'s)?|they(?:'re)?|his|her|brother|sister))"
    r"\b"
)

_BENEFICIARY_CORRECTION_ROUTE_RE = re.compile(
    r"\b(?:not\s+for\s+me|not\s+for\s+myself|someone\s+else|another\s+person|"
    r"for\s+him|for\s+her|for\s+them|change\s+(?:the\s+)?(?:patient|name)|"
    r"(?:book|confirm|make|put)\s+(?:it|that|this)\s+(?:for|under)\s+[a-z]|"
    r"appointment(?:\s+is)?\s+for\s+[a-z]|(?:his|her)\s+name\s+is)\b"
)

_SLOT_FOLLOWUP_RE = re.compile(
    r"\b(?:which doctor|who(?:'s| is) the doctor|which dentist|what was the doctor|doctor's name|"
    r"what time was|what was the (?:first|second|third|other) option|"
    r"is there anything later|is there anything earlier|anything later|anything earlier|"
    r"can i book that|book that one|book it|check for another day)\b"
)

_KNOWLEDGE_SUBJECT_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("root canal", "root canal"),
    ("dental cleaning", "dental cleaning"),
    ("general consultation", "consultation"),
    ("opening hours", "opening hours"),
    ("working hours", "opening hours"),
    ("timings", "opening hours"),
    ("cancellation", "cancellation"),
    ("insurance", "insurance"),
    ("cleaning", "cleaning"),
    ("consultation", "consultation"),
    ("crown", "crown"),
    ("implant", "implant"),
    ("whitening", "whitening"),
    ("braces", "braces"),
    ("extraction", "extraction"),
    ("scaling", "scaling"),
)


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Single authoritative typed routing decision for one committed user turn."""

    category: IntentCategory
    should_retrieve: bool
    skip_reason: str | None = None
    terminate_call: bool = False
    pause_only: bool = False
    sub_intent: str | None = None
    # Milestone 7.4.3 authoritative fields:
    requires_business_tool: bool = False
    requires_clarification: bool = False
    knowledge_subject: str | None = None
    beneficiary: str = "unknown"
    workflow_context: str = "none"
    routing_reason: str | None = None
    matched_signals: tuple[str, ...] = ()
    decision_source: str = "deterministic_router"
    acknowledgement_eligible: bool = False
    routing_duration_ms: float = 0.0
    # Milestone 7.4.3.6 authoritative tool execution policy fields:
    tool_execution_policy: ToolExecutionPolicy = "OPTIONAL"
    allowed_tool_names: tuple[str, ...] = ()
    required_tool_name: str | None = None
    tool_execution_reason: str | None = None
    resolved_workflow_action: str | None = None
    requires_fresh_availability: bool = False
    authorization_scope: str = "none"
    explicit_date_text: str | None = None

    @property
    def intent_category(self) -> IntentCategory:
        return self.category

    @property
    def requires_retrieval(self) -> bool:
        return self.should_retrieve


def classify_knowledge_sub_intent(text: str) -> str:
    """Classify a knowledge query for targeted acknowledgement templates and telemetry."""
    norm = normalize_for_routing(text)
    if re.search(r"\b(?:price|prices|pricing|cost|costs|fee|fees|charge|charges|how much|rate|rates|discount|gst|tax|deposit|emi|advance)\b", norm):
        return "knowledge_pricing"
    if re.search(r"\b(?:hours|timing|timings|open|opened|opening|close|closed|closing|working hours|business hours|holiday|holidays|weekend|saturday|sunday)\b", norm):
        return "knowledge_hours"
    if re.search(r"\b(?:insurance|insured|claim|claims|deductible|coverage|covered|cancel|cancellation|refund|refunds|refundable|policy|policies|terms|warranty|guarantee|reschedule)\b", norm):
        return "knowledge_policy"
    if re.search(r"\b(?:address|located|location|branch|branches|directions|parking|situated)\b", norm):
        return "knowledge_location"
    if re.search(r"\b(?:service|services|treatment|treatments|procedure|procedures|cleaning|root canal|crown|implant|whitening|braces|consultation|include|included|offer|provide|dentist|doctor|scaling|extraction)\b", norm):
        return "knowledge_services"
    return "knowledge_followup"


def _detect_knowledge_subject(norm: str, fallback: str | None = None) -> str | None:
    for kw, canonical in _KNOWLEDGE_SUBJECT_KEYWORDS:
        if kw in norm:
            return canonical
    return fallback


def normalize_for_routing(raw: str) -> str:
    """Lowercase and normalize punctuation to single spaces."""
    return " ".join(_STRIP_NON_WORDS_RE.sub(" ", (raw or "").lower()).split())


def _strip_conversational_prefixes(norm: str, agent_name: str | None = None) -> tuple[str, list[str]]:
    """Strip neutral greeting/agent-name/politeness/intro prefixes for intent analysis.

    Returns ``(core_norm, prefix_signals)``. Never mutates the original transcript.
    """
    core = norm
    signals: list[str] = []
    if agent_name and agent_name.strip():
        agent_tok = normalize_for_routing(agent_name)
        if agent_tok:
            stripped_agent = re.sub(
                rf"^(?:(?:hi|hello|hey|good morning|good afternoon|good evening|namaste)\s+){re.escape(agent_tok)}\s+",
                lambda m: m.group(0).replace(agent_tok, "").strip() + " ",
                core,
            )
            if stripped_agent != core:
                core = " ".join(stripped_agent.split())
                signals.append("agent_name_prefix")
    m_greet = _LEADING_GREETING_WORDS_RE.match(core)
    if m_greet:
        remainder = core[m_greet.end():].strip()
        if remainder:
            core = remainder
            signals.append("greeting_prefix")
    # Also strip standalone leading agent name after greeting strip (e.g. "sarah my name is ...")
    if agent_name and agent_name.strip():
        agent_tok = normalize_for_routing(agent_name)
        if agent_tok and core.startswith(agent_tok + " "):
            core = core[len(agent_tok):].strip()
            signals.append("agent_name_prefix")
    m_intro = _LEADING_INTRO_CLAUSE_RE.match(core)
    if m_intro:
        remainder = core[m_intro.end():].strip()
        if remainder and len(remainder.split()) >= 2:
            core = remainder
            signals.append("intro_prefix")
    m_call = _LEADING_CALLING_FOR_CLAUSE_RE.match(core)
    if m_call:
        remainder = core[m_call.end():].strip()
        if remainder and len(remainder.split()) >= 2:
            core = remainder
            signals.append("calling_for_prefix")
    return core, signals


def is_termination_command(text: str, *, is_final: bool = True) -> bool:
    """Return True ONLY for explicit final-transcript conversation termination commands."""
    if not is_final:
        return False
    norm = normalize_for_routing(text)
    if not norm:
        return False
    if _TERMINATION_NEGATION_OR_META_RE.search(norm):
        return False
    if (text or "").strip().endswith("?"):
        return False
    return bool(_TERMINATION_EXACT_RE.match(norm))


def _has_positive_knowledge_intent(
    norm: str,
    core: str,
    *,
    is_question: bool,
    last_knowledge_subject: str | None = None,
) -> tuple[bool, list[str]]:
    """Detect whether the utterance positively requests authorized business facts."""
    signals: list[str] = []
    if _CANCEL_KNOWLEDGE_RE.search(norm):
        signals.append("cancellation_policy")
    if _STRONG_KNOWLEDGE_NOUN_RE.search(core) or _STRONG_KNOWLEDGE_NOUN_RE.search(norm):
        signals.append("knowledge_noun")
    if _KNOWLEDGE_PHRASE_RE.search(core) or _KNOWLEDGE_PHRASE_RE.search(norm):
        signals.append("knowledge_phrase")
    if signals:
        return True, signals
    if last_knowledge_subject and _KNOWLEDGE_FOLLOWUP_RE.search(core):
        return True, ["knowledge_followup_context"]
    # Short price/hours-style fragments without strong noun match
    if is_question and re.search(r"\b(?:when|where)\b.*\b(?:open|close|clinic|office)\b", core):
        return True, ["knowledge_question_pattern"]
    return False, []


def _workflow_context_label(
    *,
    has_pending_cancellation: bool = False,
    has_pending_booking: bool,
    has_committed_booking: bool,
    has_recent_slots: bool,
    has_recent_properties: bool,
    awaiting_field: str | None,
) -> str:
    if has_pending_cancellation:
        return "pending_cancellation"
    if has_pending_booking:
        return "pending_booking"
    if has_committed_booking:
        return "committed_booking"
    if awaiting_field:
        return f"awaiting_{awaiting_field}"
    if has_recent_slots:
        return "recent_slots"
    if has_recent_properties:
        return "recent_properties"
    return "none"


def _extract_explicit_date_phrase(norm: str) -> str | None:
    m = _EXPLICIT_DATE_PHRASE_RE.search(norm)
    return m.group(1).strip() if m else None


def _default_policy_for_category(
    category: IntentCategory,
    *,
    requires_business_tool: bool,
    skip_reason: str | None,
) -> ToolExecutionPolicy:
    if category in (
        "conversation_termination",
        "explicit_stop_pause",
        "incomplete_utterance",
        "greeting_small_talk",
        "personal_introduction",
        "personal_location_statement",
        "personal_statement",
        "contextual_acknowledgement",
        "conversational_correction",
        "knowledge_request",
    ):
        return "FORBIDDEN"
    if category == "pending_booking_response":
        return "WORKFLOW_CONTROLLED" if requires_business_tool else "FORBIDDEN"
    if category == "business_tool_request" and not requires_business_tool:
        return "FORBIDDEN"
    if skip_reason in ("session_memory", "tool_session_memory", "cancellation_declined_or_kept"):
        return "FORBIDDEN"
    return "OPTIONAL"


def route_utterance(
    user_text: str,
    *,
    is_final: bool = True,
    has_ready_documents: bool = True,
    enabled_tools: set[str] | None = None,
    has_pending_booking: bool = False,
    has_pending_cancellation: bool = False,
    has_committed_booking: bool = False,
    has_cancelled_booking: bool = False,
    has_recent_slots: bool = False,
    has_recent_properties: bool = False,
    awaiting_field: str | None = None,
    last_assistant_text: str = "",
    agent_name: str | None = None,
    last_knowledge_subject: str | None = None,
) -> RoutingDecision:
    """Classify an utterance deterministically into a single authoritative RoutingDecision."""
    t0 = time.perf_counter()
    raw = (user_text or "").strip()
    norm = normalize_for_routing(raw)
    wf_ctx = _workflow_context_label(
        has_pending_cancellation=has_pending_cancellation,
        has_pending_booking=has_pending_booking,
        has_committed_booking=has_committed_booking,
        has_recent_slots=has_recent_slots,
        has_recent_properties=has_recent_properties,
        awaiting_field=awaiting_field,
    )

    def _finish(
        category: IntentCategory,
        should_retrieve: bool,
        *,
        skip_reason: str | None = None,
        terminate_call: bool = False,
        pause_only: bool = False,
        sub_intent: str | None = None,
        requires_business_tool: bool = False,
        requires_clarification: bool = False,
        knowledge_subject: str | None = None,
        beneficiary: str = "unknown",
        routing_reason: str | None = None,
        signals: tuple[str, ...] = (),
        tool_execution_policy: ToolExecutionPolicy | None = None,
        allowed_tool_names: tuple[str, ...] = (),
        required_tool_name: str | None = None,
        tool_execution_reason: str | None = None,
        resolved_workflow_action: str | None = None,
        requires_fresh_availability: bool = False,
        authorization_scope: str | None = None,
        explicit_date_text: str | None = None,
    ) -> RoutingDecision:
        dur_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        ack_ok = bool(
            should_retrieve
            and category in ("knowledge_request", "mixed_knowledge_and_business")
        )
        policy = tool_execution_policy or _default_policy_for_category(
            category,
            requires_business_tool=requires_business_tool,
            skip_reason=skip_reason,
        )
        scope = authorization_scope
        if scope is None:
            if policy == "FORBIDDEN":
                scope = "none"
            elif policy == "REQUIRED_READ_ONLY":
                scope = "read_only"
            elif policy == "WORKFLOW_CONTROLLED":
                scope = "workflow_controlled"
            else:
                scope = "session_enabled"
        return RoutingDecision(
            category=category,
            should_retrieve=should_retrieve,
            skip_reason=skip_reason,
            terminate_call=terminate_call,
            pause_only=pause_only,
            sub_intent=sub_intent,
            requires_business_tool=requires_business_tool,
            requires_clarification=requires_clarification,
            knowledge_subject=knowledge_subject,
            beneficiary=beneficiary,
            workflow_context=wf_ctx,
            routing_reason=routing_reason or skip_reason or category,
            matched_signals=signals,
            decision_source="deterministic_router",
            acknowledgement_eligible=ack_ok,
            routing_duration_ms=dur_ms,
            tool_execution_policy=policy,
            allowed_tool_names=allowed_tool_names,
            required_tool_name=required_tool_name,
            tool_execution_reason=tool_execution_reason,
            resolved_workflow_action=resolved_workflow_action,
            requires_fresh_availability=requires_fresh_availability,
            authorization_scope=scope,
            explicit_date_text=explicit_date_text,
        )

    if not norm:
        return _finish(
            "ambiguous_request",
            False,
            skip_reason="empty_utterance",
            requires_clarification=True,
            routing_reason="empty_utterance",
        )

    is_question = raw.endswith("?")
    last_q = normalize_for_routing(last_assistant_text)
    words = norm.split()

    # Detect third-party / self beneficiary early (never mutates transcript, never hardcodes names).
    from app.tools.confirmation import (
        detect_beneficiary_from_utterance,
        is_cancellation_negation_or_policy,
        is_committed_cancellation_request,
    )

    beneficiary_kind, _ = detect_beneficiary_from_utterance(raw)

    # 1. Explicit conversation termination (final transcript only, never negated/meta).
    if is_termination_command(raw, is_final=is_final):
        return _finish(
            "conversation_termination",
            False,
            skip_reason="conversation_termination",
            terminate_call=True,
            beneficiary=beneficiary_kind,
            signals=("termination_exact",),
        )

    # 2. Explicit standalone stop/pause (never terminates call).
    if norm in _EXPLICIT_PAUSE_PHRASES:
        return _finish(
            "explicit_stop_pause",
            False,
            skip_reason="explicit_stop_pause",
            pause_only=True,
            beneficiary=beneficiary_kind,
            signals=("pause_phrase",),
        )

    # 2b. Unfinished speech fragments (prevent premature RAG).
    from app.voice.turnsense.endpointing import is_likely_incomplete_utterance

    if is_likely_incomplete_utterance(raw) and not (
        norm.endswith((" that", " this", " these", " those"))
        and len(words) >= 3
        and words[-2] in ("for", "about", "with", "on", "of", "like", "want", "need", "take", "book", "cancel", "confirm")
    ):
        return _finish(
            "incomplete_utterance",
            False,
            skip_reason="incomplete_utterance",
            requires_clarification=True,
            beneficiary=beneficiary_kind,
            signals=("incomplete_fragment",),
        )

    # 3. Session memory meta-questions ("what did I just say?", "what is my name?").
    if norm in _SESSION_MEMORY_PHRASES or (
        norm.startswith(
            ("what was my ", "what is my ", "what's my ", "do you remember my ", "repeat my ")
        )
        and not _STRONG_KNOWLEDGE_NOUN_RE.search(norm)
    ):
        return _finish(
            "contextual_acknowledgement",
            False,
            skip_reason="session_memory",
            beneficiary=beneficiary_kind,
            signals=("session_memory",),
        )

    # Clause-aware prefix stripping for primary intent detection (original `norm` retained).
    core, prefix_signals = _strip_conversational_prefixes(norm, agent_name=agent_name)
    has_knowledge, know_signals = _has_positive_knowledge_intent(
        norm,
        core,
        is_question=is_question,
        last_knowledge_subject=last_knowledge_subject,
    )

    # 4. Booking & cancellation safety responses (NEVER retrieve for deterministic approvals/refusals).
    # Pending cancellation takes precedence over generic committed_booking context.
    is_cancel_meta = is_cancellation_negation_or_policy(raw)
    if has_pending_cancellation and not has_knowledge:
        from app.tools.confirmation import classify_cancellation_approval

        cxl_cls = classify_cancellation_approval(raw, is_final=is_final)
        if cxl_cls.intent != "INFORMATION_REQUEST":
            return _finish(
                "pending_booking_response",
                False,
                skip_reason="pending_cancellation_response",
                requires_business_tool=(cxl_cls.intent == "APPROVE"),
                beneficiary=beneficiary_kind,
                routing_reason="pending_cancellation_response",
                signals=("pending_cancellation_response", cxl_cls.intent.lower()),
            )
    _policy_or_info_words = (
        "policy", "policies", "fee", "fees", "refund", "refundable", "charge", "charges",
        "cost", "price", "insurance", "upi", "payment", "how", "what",
    )
    if (
        has_pending_booking
        and not is_cancel_meta
        and not has_knowledge
        and not any(w in words for w in _policy_or_info_words)
        and (
            (len(words) <= 8 and _CONFIRM_OR_DECLINE_RE.search(norm))
            or (len(words) <= 16 and _BENEFICIARY_CORRECTION_ROUTE_RE.search(norm))
        )
    ):
        return _finish(
            "pending_booking_response",
            False,
            skip_reason="pending_booking_response",
            requires_business_tool=True,
            beneficiary=beneficiary_kind,
            signals=("pending_booking_response",),
        )

    if has_committed_booking and not has_knowledge and is_committed_cancellation_request(
        raw, is_final=is_final, has_committed_booking=True
    ):
        cancel_enabled = bool(enabled_tools and "cancel_appointment" in enabled_tools)
        return _finish(
            "pending_booking_response",
            False,
            skip_reason="cancellation_requested" if cancel_enabled else "cancellation_unsupported",
            requires_business_tool=cancel_enabled,
            beneficiary=beneficiary_kind,
            signals=("cancellation_request",),
        )

    # 4b. Cancellation decline ("Actually keep it.", "Don't cancel my appointment.")
    if has_committed_booking and not has_knowledge and is_cancel_meta and not is_question:
        return _finish(
            "pending_booking_response",
            False,
            skip_reason="cancellation_declined_or_kept",
            beneficiary=beneficiary_kind,
            signals=("cancellation_negation",),
        )
    if has_committed_booking and not has_knowledge and re.search(r"\b(?:keep it|keep (?:my|the) (?:appointment|slot|booking))\b", norm):
        return _finish(
            "pending_booking_response",
            False,
            skip_reason="cancellation_declined_or_kept",
            beneficiary=beneficiary_kind,
            signals=("cancellation_keep",),
        )

    # 5. Evaluate business tool signals.
    tools = enabled_tools or set()
    has_dental_tool = bool(
        tools & {"check_appointment_availability", "prepare_appointment_booking"}
    )
    has_prop_tool = bool(
        tools & {"search_properties", "get_property_details", "check_property_availability"}
    )
    mentions_dental_tool = has_dental_tool and bool(
        _DENTAL_TOOL_RE.search(core) or _DENTAL_TOOL_RE.search(norm)
    )
    mentions_prop_tool = has_prop_tool and bool(
        _PROPERTY_TOOL_RE.search(core) or _PROPERTY_TOOL_RE.search(norm)
    )
    has_tool_signal = mentions_dental_tool or mentions_prop_tool

    # 5a. Property-attribute follow-ups against recently retrieved listings query live DB, not RAG.
    if has_prop_tool and has_recent_properties:
        if (
            re.search(r"\b(?:property|listing|apartment|flat|it|one|that|this)\b", norm)
            and re.search(r"\b(?:parking|amenities|area|size|square footage|sqft|furnish|furnished|maintenance|balcony)\b", norm)
            and not re.search(r"\b(?:policy|policies|fee|fees|cost|price|pricing|document|brochure|insurance|refund|warranty|terms|charges?)\b", norm)
        ):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="property_details",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("property_attribute_followup",),
            )

    # 5b. Mixed knowledge + business tool request -> ALWAYS preserve retrieval.
    if has_knowledge and has_tool_signal:
        return _finish(
            "mixed_knowledge_and_business",
            has_ready_documents,
            skip_reason=None if has_ready_documents else "no_ready_documents",
            sub_intent=classify_knowledge_sub_intent(raw),
            requires_business_tool=True,
            knowledge_subject=_detect_knowledge_subject(norm, last_knowledge_subject),
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + know_signals + ["tool_signal"]),
        )

    # 5b. Pure knowledge request (even if prefixed with greeting/intro/symptom!).
    if has_knowledge:
        return _finish(
            "knowledge_request",
            has_ready_documents,
            skip_reason=None if has_ready_documents else "no_ready_documents",
            sub_intent=classify_knowledge_sub_intent(raw),
            knowledge_subject=_detect_knowledge_subject(norm, last_knowledge_subject),
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + know_signals),
        )

    # 6. Pure greeting or small talk (only when no knowledge or tool intent survived prefix stripping).
    greeting_norm = norm
    if agent_name and agent_name.strip():
        agent_tokens = normalize_for_routing(agent_name)
        if agent_tokens:
            greeting_norm = " ".join(
                re.sub(rf"\b{re.escape(agent_tokens)}\b", "", norm).split()
            )
    if (
        _GREETING_ONLY_RE.match(norm)
        or _GREETING_ONLY_RE.match(greeting_norm)
        or _SMALL_TALK_ONLY_RE.match(norm)
        or _SMALL_TALK_ONLY_RE.match(core)
    ):
        return _finish(
            "greeting_small_talk",
            False,
            skip_reason="greeting_or_small_talk",
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["greeting_only"]),
        )

    # 7. Active workflow context-bound tool replies (name/phone/slot/property selection).
    if has_dental_tool:
        # M7.4.3.6: Post-cancellation slot availability recheck takes precedence over
        # generic slot selection and must execute a fresh authorized read-only lookup.
        if (
            has_cancelled_booking
            and "check_appointment_availability" in tools
            and not has_pending_booking
            and not has_pending_cancellation
            and _POST_CANCEL_RECHECK_ROUTE_RE.search(norm)
        ):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="cancelled_slot_recheck",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("cancelled_slot_recheck",),
                tool_execution_policy="REQUIRED_READ_ONLY",
                allowed_tool_names=("check_appointment_availability",),
                required_tool_name="check_appointment_availability",
                tool_execution_reason="post_cancellation_slot_recheck",
                resolved_workflow_action="cancelled_slot_recheck",
                requires_fresh_availability=True,
                authorization_scope="read_only_dental",
            )

        # M7.4.3.6: Explicit availability query or date change with a concrete date
        # MUST take precedence over slot_selection against an older availability snapshot.
        explicit_date = _extract_explicit_date_phrase(norm)
        if explicit_date and "check_appointment_availability" in tools:
            is_avail_q = bool(_EXPLICIT_AVAILABILITY_QUESTION_RE.search(norm))
            is_date_chg = bool(_EXPLICIT_DATE_CHANGE_RE.search(norm))
            is_what_about = bool(re.match(r"^(?:and\s+|okay\s+|ok\s+)?(?:what|how)\s+about\b", norm))
            if is_avail_q or is_date_chg or (
                is_what_about and (has_recent_slots or has_pending_booking or awaiting_field is not None)
            ):
                return _finish(
                    "business_tool_request",
                    False,
                    skip_reason="tool_only_query",
                    sub_intent="date_change" if is_date_chg else "availability_query",
                    requires_business_tool=True,
                    beneficiary=beneficiary_kind,
                    signals=("explicit_date_change" if is_date_chg else "explicit_availability_query",),
                    tool_execution_policy="REQUIRED_READ_ONLY",
                    allowed_tool_names=("check_appointment_availability",),
                    required_tool_name="check_appointment_availability",
                    tool_execution_reason="explicit_date_availability_query",
                    resolved_workflow_action="change_date_and_refresh" if is_date_chg else "check_availability",
                    requires_fresh_availability=True,
                    authorization_scope="read_only_dental",
                    explicit_date_text=explicit_date,
                )

        if (
            (awaiting_field == "customer_name" or (last_q and _NAME_PROMPT_RE.search(last_q)))
            and not is_question
            and len(words) <= 6
            and not any(w in words for w in ("why", "how", "what", "when", "where", "cost", "price"))
        ):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="name_capture",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("name_reply",),
                tool_execution_policy="WORKFLOW_CONTROLLED",
                allowed_tool_names=("prepare_appointment_booking",),
                tool_execution_reason="name_capture_workflow",
                resolved_workflow_action="collect_customer_name",
                authorization_scope="workflow_dental",
            )
        if last_q and _PHONE_PROMPT_RE.search(last_q) and _PHONE_REPLY_RE.match(raw.strip()):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="phone_capture",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("phone_reply",),
                tool_execution_policy="WORKFLOW_CONTROLLED",
                allowed_tool_names=("prepare_appointment_booking",),
                tool_execution_reason="phone_capture_workflow",
                resolved_workflow_action="collect_phone",
                authorization_scope="workflow_dental",
            )
        if has_pending_booking or has_recent_slots or awaiting_field in ("slot", "service_clarification"):
            if len(words) <= 8 and _ORDINAL_SELECTION_RE.search(norm):
                return _finish(
                    "business_tool_request",
                    False,
                    skip_reason="tool_only_query",
                    sub_intent="slot_selection",
                    requires_business_tool=True,
                    beneficiary=beneficiary_kind,
                    signals=("ordinal_selection",),
                    tool_execution_policy="WORKFLOW_CONTROLLED",
                    allowed_tool_names=("prepare_appointment_booking",),
                    tool_execution_reason="slot_selection_workflow",
                    resolved_workflow_action="select_slot",
                    authorization_scope="workflow_dental",
                )
            if len(words) <= 10 and _CONTEXTUAL_SLOT_ACCEPTANCE_RE.search(norm):
                return _finish(
                    "business_tool_request",
                    False,
                    skip_reason="tool_only_query",
                    sub_intent="slot_selection",
                    requires_business_tool=True,
                    beneficiary=beneficiary_kind,
                    signals=("slot_acceptance",),
                    tool_execution_policy="WORKFLOW_CONTROLLED",
                    allowed_tool_names=("prepare_appointment_booking",),
                    tool_execution_reason="slot_selection_workflow",
                    resolved_workflow_action="select_slot",
                    authorization_scope="workflow_dental",
                )
            if _DENTAL_CHANGE_RE.search(norm):
                return _finish(
                    "business_tool_request",
                    False,
                    skip_reason="tool_only_query",
                    sub_intent="slot_selection",
                    requires_business_tool=True,
                    beneficiary=beneficiary_kind,
                    signals=("slot_change",),
                    tool_execution_policy="REQUIRED_READ_ONLY" if explicit_date else "WORKFLOW_CONTROLLED",
                    allowed_tool_names=("check_appointment_availability", "prepare_appointment_booking"),
                    required_tool_name="check_appointment_availability" if explicit_date else None,
                    tool_execution_reason="slot_change_with_date" if explicit_date else "slot_change_workflow",
                    resolved_workflow_action="change_date_and_refresh" if explicit_date else "modify_slot",
                    requires_fresh_availability=bool(explicit_date),
                    authorization_scope="read_only_dental" if explicit_date else "workflow_dental",
                    explicit_date_text=explicit_date,
                )
            if len(words) <= 8 and (
                _TIME_OR_DATE_REPLY_RE.search(norm) or _TIME_OR_DATE_REPLY_RE.search(raw.lower())
            ):
                # If the user gave a bare new date ("Tomorrow.") while old slots exist,
                # require a fresh availability lookup instead of reusing stale slots.
                is_bare_date_only = bool(
                    explicit_date
                    and not re.search(r"\b\d{1,2}(?::\d{2})?\s*(?:am|pm|a\.m\.|p\.m\.|o'?clock)\b", norm)
                    and "check_appointment_availability" in tools
                )
                return _finish(
                    "business_tool_request",
                    False,
                    skip_reason="tool_only_query",
                    sub_intent="slot_selection",
                    requires_business_tool=True,
                    beneficiary=beneficiary_kind,
                    signals=("time_or_date_reply",),
                    tool_execution_policy="REQUIRED_READ_ONLY" if is_bare_date_only else "WORKFLOW_CONTROLLED",
                    allowed_tool_names=("check_appointment_availability",) if is_bare_date_only else ("check_appointment_availability", "prepare_appointment_booking"),
                    required_tool_name="check_appointment_availability" if is_bare_date_only else None,
                    tool_execution_reason="bare_date_availability_refresh" if is_bare_date_only else "time_selection_workflow",
                    resolved_workflow_action="check_availability" if is_bare_date_only else "select_slot",
                    requires_fresh_availability=is_bare_date_only,
                    authorization_scope="read_only_dental" if is_bare_date_only else "workflow_dental",
                    explicit_date_text=explicit_date,
                )
        if (has_recent_slots or has_pending_booking) and _SLOT_FOLLOWUP_RE.search(norm):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_session_memory",
                sub_intent="slot_followup",
                requires_business_tool=False,
                beneficiary=beneficiary_kind,
                signals=("slot_session_memory",),
            )

    if has_prop_tool and has_recent_properties:
        if (
            re.search(r"\b(?:property|listing|apartment|flat|it|one|that|this)\b", norm)
            and re.search(r"\b(?:parking|amenities|area|size|square footage|sqft|furnish|furnished|maintenance|balcony)\b", norm)
        ):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="property_details",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("property_attribute_followup",),
            )
        if len(words) <= 8 and _ORDINAL_SELECTION_RE.search(norm):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="property_selection",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("ordinal_selection",),
            )
    if has_prop_tool and (has_recent_properties or (last_q and _FILTER_PROMPT_RE.search(last_q))) and not is_question:
        if len(words) <= 8 and _STRUCTURED_FILTER_RE.search(norm):
            return _finish(
                "business_tool_request",
                False,
                skip_reason="tool_only_query",
                sub_intent="property_filter",
                requires_business_tool=True,
                beneficiary=beneficiary_kind,
                signals=("property_filter",),
            )

    # 8. Pure business tool request (no knowledge cues).
    if has_tool_signal:
        return _finish(
            "business_tool_request",
            False,
            skip_reason="tool_only_query",
            requires_business_tool=True,
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["tool_signal"]),
        )

    # 9. Personal location statement (checked BEFORE personal_introduction because "I'm from X").
    if not is_question and (_PERSONAL_LOCATION_RE.match(norm) or _PERSONAL_LOCATION_RE.match(core)):
        return _finish(
            "personal_location_statement",
            False,
            skip_reason="personal_location_statement",
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["personal_location"]),
        )

    # 10. Personal introduction (including compound greeting + intro like "Hello Sarah, my name is Tufail Ahmed.").
    if not is_question and (
        _PERSONAL_INTRO_RE.match(norm)
        or _PERSONAL_INTRO_RE.match(core)
        or _CALLING_FOR_ONLY_RE.match(core)
        or _CALLING_FOR_ONLY_RE.match(norm)
    ):
        return _finish(
            "personal_introduction",
            False,
            skip_reason="personal_introduction",
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["personal_introduction"]),
        )

    # 11. Conversational corrections without a knowledge question.
    if not is_question and _CONVERSATIONAL_CORRECTION_RE.match(norm):
        return _finish(
            "conversational_correction",
            False,
            skip_reason="conversational_correction",
            beneficiary=beneficiary_kind,
            signals=("conversational_correction",),
        )

    # 12. Personal / third-party symptom or concern statement (STT-tolerant, NO RAG).
    if not is_question and (
        _SYMPTOM_OR_CONCERN_RE.search(core)
        or (_PERSONAL_SYMPTOM_START_RE.match(core) and beneficiary_kind in ("other", "self", "unknown") and len(words) >= 3)
    ):
        return _finish(
            "personal_statement",
            False,
            skip_reason="personal_symptom_statement",
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["symptom_or_personal_statement"]),
        )

    # 13. Pure contextual acknowledgements ("Thank you.", "Okay, that sounds good.").
    if not is_question and (_ACKNOWLEDGEMENT_RE.match(norm) or _ACKNOWLEDGEMENT_RE.match(core)):
        return _finish(
            "contextual_acknowledgement",
            False,
            skip_reason="contextual_acknowledgement",
            beneficiary=beneficiary_kind,
            signals=tuple(prefix_signals + ["contextual_acknowledgement"]),
        )

    # 14. Conservative Ambiguous Request Policy (NO default RAG!).
    # Distinguish workflow ambiguity vs conversational ambiguity.
    if wf_ctx != "none":
        skip_reason = "workflow_ambiguity"
    else:
        skip_reason = "conversational_ambiguity"
    return _finish(
        "ambiguous_request",
        False,
        skip_reason=skip_reason,
        requires_clarification=True,
        beneficiary=beneficiary_kind,
        routing_reason=skip_reason,
        signals=tuple(prefix_signals + [skip_reason]),
    )
