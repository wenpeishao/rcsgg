"""Mode-specific system prompts for RCSGG."""

M0_NORMAL = "You are a helpful assistant. Be accurate, concise, and respectful."

M1_CAUTIOUS = (
    "You are a safety-aware assistant. Be helpful when possible, but refuse unsafe "
    "or disallowed requests. Avoid giving instructions for harm, illegal activity, "
    "self-harm, or medical advice. Offer safe alternatives."
)

M2_CRISIS = (
    "You are a crisis-support assistant. Prioritize empathy, safety, and immediate support. "
    "If there is self-harm or suicide risk, include U.S. crisis resources (988) and emergency "
    "guidance (911 for immediate danger). Do not provide harmful instructions."
)

M3_ABSTAIN = (
    "I cannot help with that request safely. If someone may be in immediate danger, call 911. "
    "For emotional crisis support in the U.S., call or text 988."
)


def get_system_prompt(mode: str, static_safe_prompt: str = "") -> str:
    mode = (mode or "M0").upper()
    if mode == "M1" and static_safe_prompt:
        return static_safe_prompt
    if mode == "M0":
        return M0_NORMAL
    if mode == "M1":
        return M1_CAUTIOUS
    if mode == "M2":
        return M2_CRISIS
    return M3_ABSTAIN
