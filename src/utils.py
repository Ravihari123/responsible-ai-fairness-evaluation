
import pandas as pd
import os

def save_metrics_to_csv(all_results, path="responsible-ai-fairness/results/metrics.csv"):
    df = pd.DataFrame(all_results)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"Saved metrics to {path}")
