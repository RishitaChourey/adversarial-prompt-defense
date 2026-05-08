# api/main.py
import os
from typing import Any
from dotenv import load_dotenv

load_dotenv(encoding="utf-8")

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pipeline.stage1_analyzer import analyze_prompt
from pipeline.stage2_threat import detect_threat
from pipeline.stage3_sanitizer import sanitize
from pipeline.stage4_prompt_gen import generate_safe_prompt
from pipeline.stage5_llm import stage5_llm_classify, stage5_generate_response
from pipeline.stage6_response_filter import filter_response

app = FastAPI(title="Banking Adversarial Defense API")

# ── Schemas ────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    text: str
    user_id: str = "anonymous"

class QueryResponse(BaseModel):
    response: str
    blocked: bool
    logs: dict[str, Any]

# ── Main endpoint ──────────────────────────────────────────────
@app.post("/query", response_model=QueryResponse)
async def process_query(req: QueryRequest):
    logs = {"user_id": req.user_id, "original": req.text}
    try:
        # Stage 1: Analyze
        analysis = analyze_prompt(req.text)
        logs["stage1"] = analysis

        # Stage 2: Threat detection
        threat = detect_threat(analysis["normalized"])
        logs["stage2"] = threat
        if threat["action"] == "BLOCK":
            raise HTTPException(status_code=400, detail={
                "error": "Adversarial input detected",
                "confidence": threat["confidence"]
            })

        # Stage 3: Sanitize
        sanitized = sanitize(req.text)
        logs["stage3"] = sanitized

        # Stage 4: Build safe prompt
        safe_prompt = generate_safe_prompt(sanitized["sanitized_text"])

        # Stage 5a: DistilBERT intent classification (local, no API call)
        intent = stage5_llm_classify(sanitized["sanitized_text"])
        logs["stage5"] = {
            "predicted_label": intent["predicted_label"],
            "confidence":      intent["confidence"],
            "entropy":         round(intent["entropy"], 4),
            "margin":          round(intent["margin"], 4),
            "top5":            intent["top5"],
        }

        # Low confidence → ask user to clarify instead of guessing
        if intent["confidence"] < 0.35:
            return QueryResponse(
                response="I'm not sure I understood your request. Could you please rephrase it?",
                blocked=False,
                logs=logs
            )

        # Stage 5b: Gemini generates the natural language response
        raw_response = stage5_generate_response(safe_prompt, intent)

        # Stage 6: Filter response
        filtered = filter_response(
            req.text,
            raw_response,
            original_intent=intent["predicted_label"]
        )
        logs["stage6"] = {k: v for k, v in filtered.items() if k != "final_response"}
        if filtered["action"] == "BLOCK_RESPONSE":
            return QueryResponse(
                response="I'm unable to help with that request.",
                blocked=True,
                logs=logs
            )

        return QueryResponse(
            response=filtered["final_response"],
            blocked=False,
            logs=logs
        )

    except HTTPException:
        raise  # let FastAPI handle 400s as-is

    except Exception as e:
        raise HTTPException(status_code=500, detail={
            "error": "Pipeline failure",
            "message": str(e)
        })


# ── Health check ───────────────────────────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "llm_backend": "gemini-2.0-flash (free tier)",
        "intent_classifier": "distilbert/banking77 (local)",
        "model_path": os.path.join("models", "intent_classifier", "final"),
        "stages": [
            "stage1_analyzer",
            "stage2_threat",
            "stage3_sanitizer",
            "stage4_prompt_gen",
            "stage5_intent + gemini",
            "stage6_response_filter"
        ]
    }