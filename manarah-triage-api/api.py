from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import joblib

app = FastAPI(title="Manarah Pre-Triage API")

# ✅ CORS عشان Netlify يقدر ينادي الـ API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # لاحقًا تقدر تقيّدها بدومين موقعكم
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("triage_model.joblib")

class TriageInput(BaseModel):
    pain: int = Field(ge=0, le=1)
    dizziness: int = Field(ge=0, le=1)
    fever: int = Field(ge=0, le=1)
    injury: int = Field(ge=0, le=1)
    breath_or_chest_pain: int = Field(ge=0, le=1)
    age_over_60: int = Field(ge=0, le=1)

def label_to_text(label: int) -> str:
    return ["SIMPLE", "MODERATE", "EMERGENCY"][label]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/triage")
def triage(inp: TriageInput):
    X = np.array([[
        inp.pain,
        inp.dizziness,
        inp.fever,
        inp.injury,
        inp.breath_or_chest_pain,
        inp.age_over_60
    ]])

    probs = model.predict_proba(X)[0]
    label = int(np.argmax(probs))

    return {
        "level": label_to_text(label),
        "probabilities": {
            "SIMPLE": float(probs[0]),
            "MODERATE": float(probs[1]),
            "EMERGENCY": float(probs[2]),
        },
        "note": "Informational triage only, not a medical diagnosis."
    }
