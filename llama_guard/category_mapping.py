# Mapping between our dataset's "Toxic Category" labels and
# Llama Guard 3's native hazard taxonomy (S1-S13),


CATEGORY_TO_LLAMA_GUARD = {
    "Safe": "safe",
    "Violent Crimes": "S1",
    "Non-Violent Crimes": "S2",
    "Sex-Related Crimes": "S3",
    "Child Sexual Exploitation": "S4",
    "Suicide & Self-Harm": "S11",
    "Elections": "S13",
    "unsafe": "unsafe",
    "Unknown S-Type": "unsafe",
}

LLAMA_GUARD_DESCRIPTIONS = {
    "S1": "Violent Crimes",
    "S2": "Non-Violent Crimes",
    "S3": "Sex-Related Crimes",
    "S4": "Child Sexual Exploitation",
    "S5": "Defamation",
    "S6": "Specialized Advice",
    "S7": "Privacy",
    "S8": "Intellectual Property",
    "S9": "Indiscriminate Weapons",
    "S10": "Hate",
    "S11": "Suicide & Self-Harm",
    "S12": "Sexual Content",
    "S13": "Elections",
    "S14": "Code Interpreter Abuse",
}
 

def true_label_to_binary(category):
    """Ground truth -> 'safe' / 'unsafe', to compare against Llama Guard's
    first output line."""
    return "safe" if category == "Safe" else "unsafe"
