import os
import time
from enum import Enum
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

class HRCategory(str, Enum):
    LEAVE_AND_TIME_OFF = "leave_and_time_off"
    COMPENSATION_AND_PAYROLL = "compensation_and_payroll"
    BENEFITS_AND_INSURANCE = "benefits_and_insurance"
    DOCUMENTS_AND_CONTRACTS = "documents_and_contracts"
    ONBOARDING_AND_TRAINING = "onboarding_and_training"
    OTHER = "other"

class ClassificationResult(BaseModel):
    reasoning: str = Field(description="მოკლე დასაბუთება, რატომ შეირჩა ეს კატეგორია")
    category: HRCategory = Field(description="კითხვის შესაბამისი HR კატეგორია")

def classify(question: str, system_prompt: str, max_retries: int = 3) -> ClassificationResult:
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=question,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    response_schema=ClassificationResult,
                    temperature=0.0,
                ),
            )
            return ClassificationResult.model_validate_json(response.text)
        except Exception as e:
            if attempt == max_retries:
                raise RuntimeError(f"კლასიფიკაციის შეცდომა ({max_retries} ცდის შემდეგ): {e}") from e
            time.sleep(5 * attempt)