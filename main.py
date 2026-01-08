from fastapi import FastAPI, UploadFile, File, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import pytesseract
import cv2
import shutil
import os
import re
from openai import OpenAI
import base64
from typing import TypedDict, Optional
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
client=OpenAI(api_key=OPENAI_API_KEY)

# =====================================================
# CONFIG
# =====================================================
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# If needed
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

app = FastAPI(title="General Lab Report OCR → AI Format")
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
class AppState(TypedDict):
    file_path: str
    filename: str
    modality: Optional[str] 
    result: Optional[dict]
# =====================================================
# IMAGE PREPROCESSING
# =====================================================
def preprocess_image(path):
    img = cv2.imread(path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh
# =====================================================
# OCR
# =====================================================
def ocr(image):
    return pytesseract.image_to_string(image, config="--oem 3 --psm 6")

# =====================================================
# TEXT CLEANING & NORMALIZATION
# =====================================================
def clean_text(text):
    text = re.sub(r"[^\x00-\x7F]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def normalize_text(text):
    return text.lower()

# =====================================================
# GENERIC ENTITY EXTRACTION
# =====================================================
def extract_tests(text):
    """
    Extracts ANY test name + numeric value + unit
    Example:
    Hemoglobin 13.5 g/dL
    Glucose : 110 mg/dL
    """
    pattern = r"([a-zA-Z\s]+?)\s*[:\-]?\s*(\d+(\.\d+)?)\s*([a-zA-Z/%]+)?"
    matches = re.findall(pattern, text)

    tests = []
    for m in matches:
        test_name = m[0].strip()
        value = float(m[1])
        unit = m[3] if m[3] else None

        if len(test_name) > 2:
            tests.append({
                "name": test_name,
                "value": value,
                "unit": unit
            })
    return tests



def extract_patient_info(text):
    info = {}
    if "male" in text:
        info["gender"] = "Male"
    elif "female" in text:
        info["gender"] = "Female"

    age_match = re.search(r"age\s*[:\-]?\s*(\d+)", text)
    if age_match:
        info["age"] = int(age_match.group(1))

    return info

# =====================================================
# AI-READY DOCUMENT BUILDER
# =====================================================
def build_ai_document(raw, normalized):
    return {
        "document_type": "lab_report",
        "language": "en",
        "entities": {
            "patient_info": extract_patient_info(normalized),
            "tests": extract_tests(normalized),
            "billing": {},
            "metadata": {}
        },
        "raw_text": raw,
        "normalized_text": normalized
    }

# =====================================================
# PIPELINE
# =====================================================
def process_image(path):
    img = preprocess_image(path)
    raw = ocr(img)
    cleaned = clean_text(raw)
    normalized = normalize_text(cleaned)
    return build_ai_document(cleaned, normalized)

def is_medical_image(filename: str) -> bool:
    name = filename.lower()
    ext = name.split(".")[-1]

    if ext not in ["png", "jpg", "jpeg", "webp"]:
        return False

    keywords = [
        "xray", "x-ray", "ultrasound", "usg",
        "mri", "ct", "scan", "sonography"
    ]

    return any(k in name for k in keywords)

VISION_SYSTEM_PROMPT = """
You are a medical imaging assistant.

Rules:
- You provide EDUCATIONAL and DESCRIPTIVE information only.
- You are NOT a doctor.
- Do NOT give diagnosis, treatment, or medical advice.
- Describe only what is visually observable.
- Use cautious language: "may", "appears", "can be associated with".
- If the image quality is poor or unclear, say so explicitly.

Always include this disclaimer:
"This interpretation is for educational purposes only and should not be used for medical decisions. Please consult a qualified healthcare professional."

"""
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
def analyze_medical_image(image_path: str):
    with open(image_path, "rb") as f:
        image_bytes = f.read()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")

    response = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": VISION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Analyze this medical image."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{image_base64}"
                        }
                    }
                ]
            }
        ],
        temperature=0
    )

    return response.choices[0].message.content
def route_image(state: AppState) -> str:
    ext = state["filename"].lower().split(".")[-1]

    if ext not in ["png", "jpg", "jpeg", "webp"]:
        return "ocr"

    # Try OCR first for documents
    try:
        img = preprocess_image(state["file_path"])
        text = ocr(img)

        if len(text.strip()) > 50:
            return "ocr"
    except:
        pass

    # Otherwise assume medical imaging
    return "vision"
def summarize_lab_report(ocr_text: str):
    prompt = f"""
You are a medical lab report summarization assistant.

Rules:
- Provide EDUCATIONAL summary only
- Do NOT diagnose or prescribe
- Explain results in simple language
- Highlight only abnormal or borderline values
- Give an overall impression

Lab Report Text:
{ocr_text}

Now give:
1. Overall summary
2. Any abnormal or borderline findings
3. General educational explanation
"""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You summarize lab reports for education only."},
            {"role": "user", "content": prompt}
        ],
        temperature=0
    )

    return response.choices[0].message.content

def ocr_node(state: AppState) -> AppState:
    path = state["file_path"]

    # 1. OCR
    img = preprocess_image(path)
    raw_text = ocr(img)
    cleaned = clean_text(raw_text)

    # 2. AI SUMMARY
    summary = summarize_lab_report(cleaned)

    # 3. Vision-like response
    state["result"] = {
        "type": "lab_report",
        "analysis": summary
    }

    return state
def vision_node(state: AppState) -> AppState:
    analysis = analyze_medical_image(state["file_path"])

    state["result"] = {
        "type": "medical_image_analysis",
        "analysis": analysis
    }
    return state
graph = StateGraph(AppState)

graph.add_node("ocr", ocr_node)
graph.add_node("vision", vision_node)

graph.add_conditional_edges(
    START,
    route_image,
    {
        "ocr": "ocr",
        "vision": "vision"
    }
)

graph.add_edge("ocr", END)
graph.add_edge("vision", END)

app_graph = graph.compile()

# =====================================================
# API
# ==================================
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    path = os.path.join(UPLOAD_DIR, file.filename)

    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    state = {
        "file_path": path,
        "filename": file.filename,
        "result": None
    }

    final_state = app_graph.invoke(state)

    return final_state["result"]

@app.get("/")
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})