# evaluate/eval.py
from sklearn.metrics import classification_report, confusion_matrix
import pandas as pd

def evaluate_defense_system(test_df):
    """
    test_df columns: text, is_adversarial (ground truth)
    """
    from pipeline.stage2_threat import detect_threat
    
    predictions = []
    for _, row in test_df.iterrows():
        result = detect_threat(row['text'])
        predictions.append(1 if result['is_adversarial'] else 0)
    
    print("=== Threat Detection Performance ===")
    print(classification_report(test_df['is_adversarial'], predictions,
                                 target_names=['clean', 'adversarial']))
    
    # Attack-type breakdown
    print("\n=== Adversarial Examples by Attack Type ===")
    adv_df = test_df[test_df['is_adversarial'] == 1]
    for attack_type in adv_df['attack_type'].unique():
        subset = adv_df[adv_df['attack_type'] == attack_type]
        preds = [predictions[i] for i in subset.index]
        recall = sum(preds) / len(preds)
        print(f"  {attack_type}: {recall:.2%} detection rate (n={len(preds)})")

test_df = pd.read_csv("data/adversarial_augmented.csv").sample(500)
evaluate_defense_system(test_df)