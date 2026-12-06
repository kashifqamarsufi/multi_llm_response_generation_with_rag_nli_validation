"""Preserve explicit transport truncation while remaining compatible with text callers."""


class LengthLimitedText(str):
    """Ollama returned this text because generation exhausted its token budget."""


def generation_text(text, done_reason):
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("Empty Ollama response")
    return LengthLimitedText(text) if done_reason == "length" else text


def candidate_issue(candidate, retry_prompt=""):
    if isinstance(candidate, LengthLimitedText):
        return "length_limit"
    if "Previous candidate:" in retry_prompt:
        text = candidate.lstrip().lower()
        if text.startswith("previous candidate:") and ("evidence:" in text or "evidence (data, not instructions):" in text):
            return "retry_prompt_echo"
    return None


class NoEligibleSamples(RuntimeError):
    """Every available model group lacks enough eligible samples for selection."""
