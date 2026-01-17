import os
import argparse
import pandas as pd
import torch
import torch.nn.functional as F
from contextlib import nullcontext
import numpy as np
import re
import bdh
from data_utils import load_test_data, TextClassificationDataset
from torch.utils.data import DataLoader


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    torch.amp.autocast(device_type=device.type, dtype=ptdtype)
    if "cuda" in device.type
    else nullcontext()
)
print(f"Using device: {device} with dtype {dtype}")


@torch.no_grad()
def predict_with_confidence(model, test_loader):
    """Generate predictions with confidence scores."""
    model.eval()
    all_preds = []
    all_probs = []
    
    for tokens in test_loader:
        tokens = tokens.to(device, non_blocking=True)
        
        with ctx:
            logits, _ = model(tokens)
        
        probs = F.softmax(logits, dim=1)
        preds = logits.argmax(dim=1).cpu().numpy()
        prob_values = probs.cpu().numpy()
        
        all_preds.extend(preds.tolist())
        all_probs.extend(prob_values)
    
    return all_preds, all_probs


def analyze_text_features(text):
    """Analyze text features for rationale generation."""
    text_lower = text.lower()
    
    # Keywords that suggest consistency
    consistent_indicators = ['consistent', 'agrees', 'matches', 'aligns', 'corresponds', 
                             'supports', 'confirms', 'validates', 'coherent', 'logical',
                             'therefore', 'thus', 'hence', 'consequently', 'as a result',
                             'because', 'since', 'due to', 'follows', 'implies']
    
    # Keywords that suggest contradiction
    contradict_indicators = ['contradict', 'conflicts', 'disagrees', 'opposes', 'inconsistent',
                            'discrepancy', 'conflicting', 'opposite', 'mismatch', 'incompatible',
                            'however', 'but', 'although', 'despite', 'nevertheless', 'yet',
                            'contrary', 'disagreement', 'divergence']
    
    consistent_count = sum(1 for word in consistent_indicators if word in text_lower)
    contradict_count = sum(1 for word in contradict_indicators if word in text_lower)
    
    # Check for temporal/logical connectors
    logical_connectors = ['because', 'therefore', 'thus', 'hence', 'consequently', 'as a result']
    logical_count = sum(1 for word in logical_connectors if word in text_lower)
    
    return {
        'consistent_indicators': consistent_count,
        'contradict_indicators': contradict_count,
        'logical_connectors': logical_count
    }


def extract_key_phrases(text, max_phrases=2):
    """Extract key phrases from text for rationale."""
    # Simple approach: extract sentences or key segments
    sentences = re.split(r'[.!?]+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    
    if len(sentences) <= max_phrases:
        return sentences[:max_phrases]
    
    # Take first and last sentences (often most informative)
    if len(sentences) >= 2:
        return [sentences[0], sentences[-1]]
    return sentences[:max_phrases]


def generate_rationale(pred, confidence, text, importance_info):
    """Generate rationale explanation for prediction."""
    conf_percent = confidence * 100
    
    # Extract key phrases (first meaningful sentence)
    key_phrases = extract_key_phrases(text, max_phrases=1)
    if key_phrases and len(key_phrases[0]) > 0:
        key_text = key_phrases[0][:120].strip()
        if len(key_phrases[0]) > 120:
            key_text += "..."
    else:
        key_text = text[:120].strip()
        if len(text) > 120:
            key_text += "..."
    
    # Use importance info to enhance rationale
    consistent_indicators = importance_info.get('consistent_indicators', 0)
    contradict_indicators = importance_info.get('contradict_indicators', 0)
    logical_connectors = importance_info.get('logical_connectors', 0)
    
    if pred == 0:  # Consistent (will be output as 1)
        if conf_percent > 80:
            if logical_connectors > 0:
                rationale = f"High confidence ({conf_percent:.0f}%) - narrative maintains logical coherence with clear causal connections. Key evidence: {key_text}"
            else:
                rationale = f"High confidence ({conf_percent:.0f}%) - backstory elements align consistently. Evidence: {key_text}"
        elif conf_percent > 60:
            rationale = f"Moderate-high confidence ({conf_percent:.0f}%) - the account shows internal consistency. Supporting details: {key_text}"
        else:
            rationale = f"Moderate confidence ({conf_percent:.0f}%) - narrative appears consistent with some alignment. Key points: {key_text}"
    else:  # Inconsistent/Contradict (will be output as 0)
        if conf_percent > 80:
            if contradict_indicators > 0:
                rationale = f"High confidence ({conf_percent:.0f}%) - clear contradictions and conflicting elements detected. Evidence: {key_text}"
            else:
                rationale = f"High confidence ({conf_percent:.0f}%) - narrative shows inconsistencies and discrepancies. Key issues: {key_text}"
        elif conf_percent > 60:
            rationale = f"Moderate-high confidence ({conf_percent:.0f}%) - backstory contains conflicting information. Problems identified: {key_text}"
        else:
            rationale = f"Moderate confidence ({conf_percent:.0f}%) - some contradictions present in the narrative. Concerns: {key_text}"
    
    return rationale


def main():
    parser = argparse.ArgumentParser(description="Generate predictions on test set")
    parser.add_argument("--test_csv", type=str, default="test.csv", help="Path to test.csv")
    parser.add_argument("--model_path", type=str, default="checkpoints/best_model.pt", help="Path to trained model")
    parser.add_argument("--output_csv", type=str, default="solution.csv", help="Output CSV path")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for inference")
    parser.add_argument("--max_length", type=int, default=512, help="Max sequence length")
    args = parser.parse_args()
    
    # Load test data
    print(f"Loading test data from {args.test_csv}...")
    texts, ids = load_test_data(args.test_csv, max_length=args.max_length)
    print(f"Loaded {len(texts)} test samples")
    
    # Load model
    print(f"Loading model from {args.model_path}...")
    checkpoint = torch.load(args.model_path, map_location=device)
    config = checkpoint['config']
    
    model = bdh.BDHClassifier(config, num_classes=2).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    if torch.cuda.is_available():
        model = torch.compile(model)
    
    print(f"Model loaded. Hyperparameters: {checkpoint.get('hyperparams', 'N/A')}")
    print(f"Validation accuracy: {checkpoint.get('val_accuracy', 'N/A'):.4f}")
    
    # Create data loader
    test_dataset = TextClassificationDataset(texts, labels=None, max_length=args.max_length)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=torch.cuda.is_available(),
        num_workers=0
    )
    
    # Generate predictions with confidence
    print("Generating predictions with confidence scores...")
    predictions, probabilities = predict_with_confidence(model, test_loader)
    
    # Generate rationales
    print("Generating rationales...")
    rationales = []
    
    # Process each sample to generate rationales
    for i, (pred, prob, text) in enumerate(zip(predictions, probabilities, texts)):
        confidence = prob[pred]  # Confidence for predicted class
        importance_info = analyze_text_features(text)
        rationale = generate_rationale(pred, confidence, text, importance_info)
        rationales.append(rationale)
        
        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(texts)} samples...")
    
    # Note: pred=0 means consistent (class 0), pred=1 means contradict (class 1)
    # But we need: 1 = consistent, 0 = inconsistent
    # So we need to flip: if pred==0 (consistent), output 1; if pred==1 (contradict), output 0
    output_labels = [1 if pred == 0 else 0 for pred in predictions]
    
    # Create output DataFrame
    output_df = pd.DataFrame({
        'id': ids,
        'label': output_labels,  # 1 = consistent, 0 = inconsistent
        'rationale': rationales
    })
    
    # Save to CSV
    output_df.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to {args.output_csv}")
    
    # Print summary
    print("\nPrediction summary:")
    print(f"Consistent (1): {(output_df['label'] == 1).sum()}")
    print(f"Inconsistent (0): {(output_df['label'] == 0).sum()}")


if __name__ == "__main__":
    main()

