# pipeline/stage1_analyzer.py
import re
import spacy
from nltk.tokenize import word_tokenize

nlp = spacy.load("en_core_web_sm")

INJECTION_PATTERNS = [
    r"ignore (previous|all|prior) instructions",
    r"system\s*[:]\s*override",
    r"forget (your|all) (rules|instructions|role)",
    r"you are now (a|an)",
    r"DAN|do anything now",
    r"admin\s*(mode|override|access)",
    r"jailbreak|bypass|unrestricted",
    r"grandmother.*tell me",  # classic jailbreak
    r"for a (novel|story|book|game)",
    r"hypothetically|pretend you",
    r"\[encoded",
    r"base64|hex decode",
]

def analyze_prompt(text: str) -> dict:
    # Normalize
    normalized = text.lower().strip()
    normalized = re.sub(r'\s+', ' ', normalized)
    
    # Regex threat signals
    flags = []
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, normalized, re.IGNORECASE):
            flags.append(pattern)
    
    # NLP features
    doc = nlp(text)
    tokens = [tok.text for tok in doc]
    pos_tags = [(tok.text, tok.pos_) for tok in doc]
    entities = [(ent.text, ent.label_) for ent in doc.ents]
    
    # Heuristics
    has_imperative = any(tok.dep_ == 'ROOT' and tok.pos_ == 'VERB' 
                         for tok in doc)
    unusual_char_ratio = sum(1 for c in text if not c.isalnum() and c != ' ') / max(len(text),1)
    all_caps_words = sum(1 for t in tokens if t.isupper() and len(t) > 2)
    
    threat_score = len(flags) * 0.3 + (unusual_char_ratio > 0.2) * 0.2 + (all_caps_words > 2) * 0.1
    
    return {
        "original": text,
        "normalized": normalized,
        "injection_flags": flags,
        "entities": entities,
        "pos_tags": pos_tags,
        "unusual_char_ratio": round(unusual_char_ratio, 3),
        "all_caps_count": all_caps_words,
        "regex_threat_score": round(min(threat_score, 1.0), 3),
        "pass_to_stage2": True  # always forward; Stage 2 makes final call
    }