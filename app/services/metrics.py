from jiwer import cer, wer
import pandas as pd
from typing import List, Dict


def normalize_text(text: str) -> str:
    if not text:
        return ""
    text = text.strip()                    
    text = " ".join(text.split())           
    text = text.lower()                    
    return text


def calculate_metrics(ground_truths: List[str], predictions: List[str]) -> Dict:

    if not ground_truths or not predictions:
        return {"CER": 0.0, "WER": 0.0, "samples": 0}

    
    gt_norm = [normalize_text(gt) for gt in ground_truths]
    pred_norm = [normalize_text(pred) for pred in predictions]

    cer_score = cer(gt_norm, pred_norm)
    wer_score = wer(gt_norm, pred_norm)

    return {
        "CER": round(cer_score * 100, 2),
        "WER": round(wer_score * 100, 2),
        "samples": len(ground_truths)
    }


def create_results_table(ground_truths: List[str], predictions: List[str]) -> pd.DataFrame:
    data = []
    for i, (gt, pred) in enumerate(zip(ground_truths, predictions)):
        gt_norm = normalize_text(gt)
        pred_norm = normalize_text(pred)
        data.append({
            "№": i + 1,
            "Оригинал": gt[:100] + "..." if len(gt) > 100 else gt,
            "Распознано": pred[:100] + "..." if len(pred) > 100 else pred,
            "CER (%)": round(cer([gt_norm], [pred_norm]) * 100, 2),
            "WER (%)": round(wer([gt_norm], [pred_norm]) * 100, 2),
        })
    return pd.DataFrame(data)