# main.py
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from schemas import SummarizeRequest, QARequest
from model_utils import compare_summarizers, compare_qa_models
from explainer import get_lime_explanation, get_shap_explanation, get_sentence_attribution

app = FastAPI(title="XAI Educational App")

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/api/summarize")
async def summarize(req: SummarizeRequest):
    comparison = compare_summarizers(req.text)
    lime_exp = get_lime_explanation(req.text)
    shap_exp = get_shap_explanation(req.text)
    sentence_attr = get_sentence_attribution(req.text)
    return {
        "comparison": comparison,          # both models + winner + reason
        "summary": comparison["model_1"]["summary"],  # winner's summary shown by default
        "lime": lime_exp,
        "shap": shap_exp,
        "sentence_attribution": sentence_attr,
    }


@app.post("/api/qa")
async def qa(req: QARequest):
    comparison = compare_qa_models(req.question, req.context)
    lime_exp = get_lime_explanation(req.context)
    shap_exp = get_shap_explanation(req.context)
    sentence_attr = get_sentence_attribution(req.context)
    return {
        "comparison": comparison,          # both models + winner + reason
        "answer": comparison["model_1"]["answer"],
        "confidence": comparison["model_1"]["confidence"],
        "lime": lime_exp,
        "shap": shap_exp,
        "sentence_attribution": sentence_attr,
    }


@app.get("/health")
async def health():
    return {"status": "ok"}