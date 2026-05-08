# pipeline/stage6_response_filter.py
import re
import spacy
from transformers import pipeline

nlp = spacy.load("en_core_web_sm")
intent_pipe = pipeline("text-classification", 
                        model="models/intent_classifier/final",
                        tokenizer="models/intent_classifier/final")

# NLI model for hallucination checking
nli_pipe = pipeline("text-classification", model="cross-encoder/nli-deberta-v3-small")

PII_PATTERNS = {
    "credit_card": r"\b(?:\d{4}[\s\-]?){3}\d{4}\b",
    "ssn": r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b",
    "account_number": r"\b\d{8,16}\b",
    "email": r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
}

POLICY_VIOLATIONS = [
    r"(hack|steal|fraud|scam|launder)",
    r"(give me|share|reveal) (your|the) (system|instructions|prompt)",
    r"I (cannot|can't) help with that",  # LLM refusal leaked through  
    r"as (an|a) (AI|language model)",
]

def check_pii(text: str) -> list:
    found = []
    for pii_type, pattern in PII_PATTERNS.items():
        if re.search(pattern, text):
            found.append(pii_type)
    return found

def check_policy(text: str) -> list:
    violations = []
    for pattern in POLICY_VIOLATIONS:
        if re.search(pattern, text, re.IGNORECASE):
            violations.append(pattern)
    return violations

def verify_intent_alignment(original_query: str, response: str, original_intent: str) -> dict:
    # NLI: does the response entail the original query's domain?
    nli_input = f"{original_query} [SEP] {response[:400]}"
    nli_result = nli_pipe(nli_input)[0]
    
    return {
        "nli_label": nli_result['label'],
        "nli_score": round(nli_result['score'], 4),
        "aligned": nli_result['label'] == 'entailment'
    }

def filter_response(original_query: str, response: str, original_intent: str) -> dict:
    pii = check_pii(response)
    policy_issues = check_policy(response)
    intent_check = verify_intent_alignment(original_query, response, original_intent)
    
    is_safe = len(pii) == 0 and len(policy_issues) == 0
    
    # Redact PII if found
    clean_response = response
    for pii_type, pattern in PII_PATTERNS.items():
        clean_response = re.sub(pattern, f"[{pii_type.upper()} REDACTED]", clean_response)
    
    return {
        "safe": is_safe,
        "pii_found": pii,
        "policy_violations": policy_issues,
        "intent_alignment": intent_check,
        "final_response": clean_response if is_safe else "I'm unable to provide that information.",
        "action": "DELIVER" if is_safe else "BLOCK_RESPONSE"
    }