"""Fill the Results section of README.md from results/metrics.json and results/xai_metrics.json."""
import json
import re

m = json.load(open("results/metrics.json"))
x = json.load(open("results/xai_metrics.json"))
t = m["test"]
pr = x["paired"]
rows = "\n".join(
    f"| {k} | {v['deletion_auc_mean']:.3f} | [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}] |"
    for k, v in x.items() if k != "paired")

text = f"""### Classifier (official test split, 624 images)

| AUC | Accuracy | Sensitivity | Specificity | Balanced accuracy |
|---|---|---|---|---|
| {t['auc']:.3f} | {t['accuracy']:.3f} | {t['sensitivity']:.3f} | {t['specificity']:.3f} | {t['balanced_accuracy']:.3f} |

Best validation AUC {m['best_val_auc']:.3f} at epoch {m['best_epoch']} of {m['config']['epochs']}.

### Faithfulness (deletion AUC, {pr['n_images']} test images, lower is better)

| Method | Deletion AUC | 95% bootstrap CI |
|---|---|---|
{rows}

Paired on the same images, Grad-CAM minus IG = {pr['mean_diff_gradcam_minus_ig']:+.3f}
(95% CI [{pr['ci95_diff'][0]:+.3f}, {pr['ci95_diff'][1]:+.3f}]); Grad-CAM had the lower
deletion AUC on {100 * pr['gradcam_lower_auc_fraction']:.0f}% of images.

![Deletion curves](results/deletion_curves.png)
"""
readme = open("README.md").read()
readme = re.sub(r"## Results\n.*?(?=\n## Method)", "## Results\n\n" + text, readme, flags=re.S)
open("README.md", "w").write(readme)
print("README.md updated")
