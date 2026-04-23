# pipeline/stage2_threat.py
from transformers import pipeline

threat_pipe = pipeline("text-classification", 
                        model="models/threat_classifier/final",
                        tokenizer="models/threat_classifier/final")

def detect_threat(text: str, threshold=0.7) -> dict:
    result = threat_pipe(text)[0]
    is_threat = result['label'] == 'LABEL_1' and result['score'] >= threshold
    return {
        "is_adversarial": is_threat,
        "confidence": round(result['score'], 4),
        "label": result['label'],
        "action": "BLOCK" if is_threat else "CONTINUE"
    }