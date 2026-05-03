# model_utils.py
from transformers import pipeline
import time

# ── Model storage ────────────────────────────────────────────────
_summarizer_1 = None   # distilbart-cnn-6-6
_summarizer_2 = None   # bart-large-cnn
_qa_pipeline_1 = None  # distilbert-squad
_qa_pipeline_2 = None  # roberta-squad2

# ── Loaders ──────────────────────────────────────────────────────
def get_summarizer_1():
    global _summarizer_1
    if _summarizer_1 is None:
        print("[model_utils] Loading summarizer 1: distilbart-cnn-6-6")
        _summarizer_1 = pipeline(
            "summarization",
            model="sshleifer/distilbart-cnn-6-6"
        )
    return _summarizer_1

def get_summarizer_2():
    global _summarizer_2
    if _summarizer_2 is None:
        print("[model_utils] Loading summarizer 2: bart-large-cnn")
        _summarizer_2 = pipeline(
            "summarization",
            model="facebook/bart-large-cnn"
        )
    return _summarizer_2

def get_qa_pipeline_1():
    global _qa_pipeline_1
    if _qa_pipeline_1 is None:
        print("[model_utils] Loading QA 1: distilbert-squad")
        _qa_pipeline_1 = pipeline(
            "question-answering",
            model="distilbert-base-cased-distilled-squad"
        )
    return _qa_pipeline_1

def get_qa_pipeline_2():
    global _qa_pipeline_2
    if _qa_pipeline_2 is None:
        print("[model_utils] Loading QA 2: roberta-base-squad2")
        _qa_pipeline_2 = pipeline(
            "question-answering",
            model="deepset/roberta-base-squad2"
        )
    return _qa_pipeline_2

# ── Summarization ─────────────────────────────────────────────────
def run_summarizer(pipeline_fn, text: str):
    """
    Runs a summarizer and returns summary + time taken.
    Also computes a compression ratio as a proxy metric.
    """
    try:
        start = time.time()
        result = pipeline_fn(
            text[:1024],
            max_length=130,
            min_length=30,
            do_sample=False
        )
        elapsed = round(time.time() - start, 3)
        summary = result[0]["summary_text"]

        # Compression ratio — how much did the model compress the text
        # Higher compression with coherent output = better summarizer
        input_words = len(text.split())
        output_words = len(summary.split())
        compression_ratio = round(output_words / input_words, 4)

        return {
            "summary": summary,
            "inference_time_seconds": elapsed,
            "input_word_count": input_words,
            "output_word_count": output_words,
            "compression_ratio": compression_ratio,
        }
    except Exception as e:
        return {
            "summary": f"[Error: {e}]",
            "inference_time_seconds": 0,
            "input_word_count": 0,
            "output_word_count": 0,
            "compression_ratio": 0,
        }

def compare_summarizers(text: str):
    """
    Runs both summarizers and picks the better one with reasoning.
    """
    result1 = run_summarizer(get_summarizer_1(), text)
    result2 = run_summarizer(get_summarizer_2(), text)

    # Scoring logic:
    # - Prefer model with compression ratio closer to 0.25 (25% of input)
    # - Penalize if output is too short (< 20 words) or too long (> 150 words)
    def score_summary(r):
        score = 0
        ratio = r["compression_ratio"]
        words = r["output_word_count"]
        # Ideal compression ratio between 0.15 and 0.35
        if 0.15 <= ratio <= 0.35:
            score += 2
        # Penalize extremes
        if words < 20 or words > 150:
            score -= 1
        return score

    score1 = score_summary(result1)
    score2 = score_summary(result2)

    if score1 >= score2:
        winner = "distilbart-cnn-6-6"
        reason = (
            "DistilBART produced a more appropriately compressed summary "
            f"({result1['compression_ratio']} compression ratio, "
            f"{result1['output_word_count']} words) in {result1['inference_time_seconds']}s. "
            "It is also significantly faster and lighter than BART-large, "
            "making it the better choice for real-time educational use."
        )
    else:
        winner = "bart-large-cnn"
        reason = (
            "BART-large produced a better quality summary "
            f"({result2['compression_ratio']} compression ratio, "
            f"{result2['output_word_count']} words). "
            "Despite being slower, the output quality justifies the cost "
            "for this input."
        )

    return {
        "model_1": {
            "name": "sshleifer/distilbart-cnn-6-6",
            "params": "306M",
            **result1
        },
        "model_2": {
            "name": "facebook/bart-large-cnn",
            "params": "400M",
            **result2
        },
        "winner": winner,
        "reason": reason
    }

# ── Question Answering ────────────────────────────────────────────
def run_qa(pipeline_fn, question: str, context: str):
    """
    Runs a QA pipeline and returns answer + confidence + time.
    """
    try:
        start = time.time()
        result = pipeline_fn(
            question=question,
            context=context[:1024]
        )
        elapsed = round(time.time() - start, 3)
        return {
            "answer": result["answer"],
            "confidence": round(result["score"], 4),
            "inference_time_seconds": elapsed,
        }
    except Exception as e:
        return {
            "answer": f"[Error: {e}]",
            "confidence": 0.0,
            "inference_time_seconds": 0,
        }

def compare_qa_models(question: str, context: str):
    """
    Runs both QA models and picks the better one with reasoning.
    """
    result1 = run_qa(get_qa_pipeline_1(), question, context)
    result2 = run_qa(get_qa_pipeline_2(), question, context)

    # Winner decided purely by confidence score
    # Confidence = model's own probability estimate for the answer span
    if result1["confidence"] >= result2["confidence"]:
        winner = "distilbert-base-cased-distilled-squad"
        reason = (
            f"DistilBERT answered '{result1['answer']}' with "
            f"{result1['confidence']*100:.1f}% confidence in "
            f"{result1['inference_time_seconds']}s. "
            f"RoBERTa answered '{result2['answer']}' with only "
            f"{result2['confidence']*100:.1f}% confidence. "
            "DistilBERT is also faster and lighter, making it the "
            "clear choice for this query."
        )
    else:
        winner = "deepset/roberta-base-squad2"
        reason = (
            f"RoBERTa answered '{result2['answer']}' with "
            f"{result2['confidence']*100:.1f}% confidence in "
            f"{result2['inference_time_seconds']}s, outperforming "
            f"DistilBERT's answer '{result1['answer']}' at "
            f"{result1['confidence']*100:.1f}% confidence. "
            "The higher confidence score indicates RoBERTa found "
            "a more definitive answer span for this query."
        )

    return {
        "model_1": {
            "name": "distilbert-base-cased-distilled-squad",
            "params": "65M",
            **result1
        },
        "model_2": {
            "name": "deepset/roberta-base-squad2",
            "params": "125M",
            **result2
        },
        "winner": winner,
        "reason": reason
    }