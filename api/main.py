# api/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pipeline.stage1_analyzer import analyze_prompt
from pipeline.stage2_threat import detect_threat
from pipeline.stage3_sanitizer import sanitize
from pipeline.stage4_prompt_gen import generate_safe_prompt
from pipeline.stage6_response_filter import filter_response
import openai  # or anthropic

app = FastAPI(title="Banking Adversarial Defense API")

class QueryRequest(BaseModel):
    text: str
    user_id: str = "anonymous"

@app.post("/query")
async def process_query(req: QueryRequest):
    logs = {"user_id": req.user_id, "original": req.text}
    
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
    
    # Stage 5: LLM call
    llm_response = openai.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": safe_prompt["system"]},
            {"role": "user", "content": safe_prompt["user"]}
        ],
        max_tokens=safe_prompt["max_tokens"],
        temperature=safe_prompt["temperature"]
    )
    raw_response = llm_response.choices[0].message.content
    
    # Stage 6: Filter response
    filtered = filter_response(req.text, raw_response, original_intent="unknown")
    logs["stage6"] = {k: v for k, v in filtered.items() if k != 'final_response'}
    
    if filtered["action"] == "BLOCK_RESPONSE":
        return {"response": "I'm unable to help with that request.", "blocked": True, "logs": logs}
    
    return {"response": filtered["final_response"], "blocked": False, "logs": logs}