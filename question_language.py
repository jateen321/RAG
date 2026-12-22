"""Decide the answer language from the question, before the model is called.

The model used to decide this itself, with Hindi passages in front of it, and
answered about one English question in ten in Hindi (FINDINGS §90). Deciding in
code keeps the passages out of the decision and costs no API call.

Small grammar words decide, not nouns: "What is Bhagya?" is English and "Bhagya
kya hai?" is Hinglish, although both are about the same Hindi word.
"""

from __future__ import annotations

import re

ENGLISH, HINDI, HINGLISH = "english", "hindi", "hinglish"

_ENGLISH_WORDS = frozenset("""
a an the is are was were be been am do does did has have had can could should would
will shall may might must what which who whom whose when where why how whether
of in on at by for from with without about into between against during after before
and or but if than that this these those there their his her its it he she they you
your my i we our not no any all some many much more most other
explain describe define tell give list compare summarize summarise show say write
translate mean means meaning according
""".split())

# Spelled the same in both languages: "is video ka summary do" is Hindi इस and दो.
# They only count as English when the question has no Hinglish word at all.
_SHARED_WORDS = frozenset("is do the to so me par".split())

_ENGLISH_QUESTION_WORDS = frozenset(
    "what which who whom whose when where why how".split()
)

# Words that are more often English ("main", "me", "hum", "jab") are left out.
# So is "karna": it is also Karna of the Mahabharata.
_HINGLISH_WORDS = frozenset("""
kya kyu kyun kyon kyo kaise kaisa kaisi kaun kon kaunsa kaunsi kaunse konsa konsi konse
kab kahan kaha kahaan kis kisne kisko kise kiska kiske kiski kitna kitne kitni
hai hain hota hoti hote hua hui tha thi thay ka ki ke ko se mein ne nahi nahin
aur bhi yeh ye woh voh iska iske iski isme ismein uska uske uski usme inka inke unka unke
unki lekin kyunki agar phir batao bataiye bataye bataen bataya samjhao samjhaiye samjhaye
karo kare karen karne karta karti karte kiya kiye karke liye wala wale wali
chahiye sakta sakte sakti raha rahe rahi gaya gayi gaye diya diye gya baare matlab mujhe
mera meri apna apne apni kehte kahte kaha likha milta milti mila mile
""".split())

_HINDI_WORDS = frozenset("""
क्या क्यों कैसे कैसा कैसी कौन कब कहाँ कहां किस किसने किसको किसे किसका किसके किसकी कितना कितने
कितनी है हैं था थी थे हो होता होती होते हुआ हुई हुए का की के को से में ने पर नहीं और भी यह ये वह वे
इस उस जो बताओ बताइए बताएं करो करें करना करने करता करते किया लिए चाहिए गया गई गए
""".split())

_QUOTED = re.compile(r'"[^"]*"|“[^”]*”|‘[^’]*’|(?<!\w)\'[^\']*\'(?!\w)')
_LATIN = re.compile(r"[a-z]+")
_DEVANAGARI = re.compile(r"[\u0900-\u0963]+")


def detect_language(text: str) -> str | None:
    """Return the language of a question, or None when nothing in it decides.

    Quoted words are ignored: they are what is asked about, not how it is asked.
    A bare name such as "Bhagya" gives None.
    """
    plain = _QUOTED.sub(" ", text.casefold())
    if not (_LATIN.search(plain) or _DEVANAGARI.search(plain)):
        plain = text.casefold()  # The whole question was in quotes.
    latin, devanagari = _LATIN.findall(plain), _DEVANAGARI.findall(plain)
    english = sum(word in _ENGLISH_WORDS for word in latin)
    if devanagari:
        # "त्रिपौरुषी छाया means what?" has Devanagari nouns in an English question.
        hindi = sum(word in _HINDI_WORDS for word in devanagari)
        return ENGLISH if english > hindi else HINDI
    hinglish = sum(word in _HINGLISH_WORDS for word in latin)
    if hinglish:
        only_english = sum(word in _ENGLISH_WORDS - _SHARED_WORDS for word in latin)
        if hinglish == only_english:
            # "What is ki?" asks in English; "dharma ka meaning" does not.
            return ENGLISH if latin[0] in _ENGLISH_QUESTION_WORDS else HINGLISH
        return HINGLISH if hinglish > only_english else ENGLISH
    return ENGLISH if english else None


# ── "Answer in Hindi": a request beats the language the question is written in ──
# Asking the model to make this exception did not work: the language line won and
# 4 of 4 such requests were ignored (FINDINGS §91).
_LANGUAGE_NAME = (
    r"(roman hindi|hinglish|hindi|devanagari|english|sanskrit|marathi|gujarati|bengali|"
    r"punjabi|urdu|tamil|telugu|kannada|malayalam|odia)"
)
_ASK = r"(?:answer|reply|respond|explain|describe|summari[sz]e|translate|tell|write|say|give|continue)"
_REQUESTS = tuple(re.compile(pattern) for pattern in (
    # "Answer in Hindi", "tell me in Hinglish which ...", "explain it in English"
    rf"(?:^|[.?!,;:]\s*|\b(?:and|please|you)\s+){_ASK}"
    rf"(?:\s+(?:me|it|this|that|them|again|back))*\s+(?:in|into|to)\s+{_LANGUAGE_NAME}\b",
    # "Explain your previous answer in Hindi." The name must end the sentence, so
    # "Explain the metaphors in Hindi poetry" is not a request.
    rf"(?:^|[.?!,;:]\s*|\b(?:and|please|you)\s+){_ASK}\b[^.?!]*\s(?:in|into|to)\s+"
    rf"{_LANGUAGE_NAME}(?:\s+(?:please|only|language))*\s*(?:[.?!,;]|$)",
    # "..., in Hindi please" and a bare "in Hindi"
    rf"(?:^|[.?!,;:])\s*in\s+{_LANGUAGE_NAME}(?:\s+(?:please|only))*\s*(?:[.?!]|$)",
    # "Hindi mein batao", "English me answer do"
    rf"\b{_LANGUAGE_NAME}\s+(?:mein|main|mei|me)\s+(?:hi\s+)?(?:answer|jawab|jawaab|uttar|"
    r"bata\w*|samjha\w*|likh\w*|bol\w*|suna\w*|explain|translate|do|dijiye|karo)\b",
    # "हिंदी में बताओ"
    r"(हिंदी|हिन्दी|देवनागरी|अंग्रेज\u093c?ी|अंग्रे\u095bी|इंग्लिश|हिंग्लिश)\s+में\s+(?:ही\s+)?"
    r"(?:जवाब|उत्तर|बता|समझा|लिख|बोल|सुना|अनुवाद|दो|दीजिए|दें)",
))
_REQUEST_NAMES = {
    "roman hindi": HINGLISH, "हिंग्लिश": HINGLISH, "devanagari": HINDI, "देवनागरी": HINDI,
    "हिंदी": HINDI, "हिन्दी": HINDI,
}


def requested_language(text: str) -> str | None:
    """Return the language the question asks to be answered in, if it names one."""
    plain = _QUOTED.sub(" ", text.casefold())
    for pattern in _REQUESTS:
        if match := pattern.search(plain):
            name = match.group(1)
            if name.startswith(("अंग्रे", "इंग्लिश")):
                return ENGLISH
            return _REQUEST_NAMES.get(name, name)
    return None


_INSTRUCTIONS = {
    ENGLISH: "English. Translate what you use from Hindi or Sanskrit passages.",
    HINDI: "Hindi, in Devanagari script (हिन्दी). Translate what you use from English passages.",
    HINGLISH: (
        "Hinglish: conversational Hindi typed in Roman (Latin) letters, as in "
        "'yeh kaise hota hai', keeping common English words in English. Do not use "
        "Devanagari and do not write plain English sentences. Put anything you quote "
        "from a passage into Roman letters too."
    ),
    None: "the language and script of the question.",
}


_MISSING_INFORMATION = {
    ENGLISH: "The indexed sources do not contain enough information to answer this question.",
    HINDI: "उपलब्ध स्रोतों में इस प्रश्न का उत्तर देने के लिए पर्याप्त जानकारी नहीं है।",
    HINGLISH: "Available sources mein is sawal ka jawab dene ke liye kaafi jankari nahi hai.",
}


def missing_information_message(question: str) -> str:
    """Say that the sources do not answer the question, in its answer language."""
    language = requested_language(question) or detect_language(question)
    return _MISSING_INFORMATION.get(language, _MISSING_INFORMATION[ENGLISH])


def answer_language_instruction(question: str) -> str:
    """Tell the model which language to answer in."""
    language = requested_language(question) or detect_language(question)
    # A requested language without its own instruction, such as Marathi, is named.
    instruction = _INSTRUCTIONS.get(language) or f"{str(language).title()}."
    return (
        f"ANSWER LANGUAGE: {instruction} "
        "Use it for the whole answer, also when saying that information is missing."
    )
