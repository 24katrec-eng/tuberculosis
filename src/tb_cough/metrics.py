from pathlib import Path
import json
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             ConfusionMatrixDisplay, RocCurveDisplay)


def save_metrics(y_true, y_pred, probabilities, label_names, out_dir: str | Path, prefix="evaluation", positive_label=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(label_names))))
    report = classification_report(y_true, y_pred, labels=list(range(len(label_names))),
                                   target_names=label_names, zero_division=0, output_dict=True)
    result = {"accuracy": accuracy_score(y_true, y_pred), "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
              "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
              "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0), "classification_report": report}
    if len(label_names) == 2 and positive_label is not None:
        if positive_label not in label_names: raise ValueError(f"positive_label must be one of {label_names}")
        pos = label_names.index(positive_label); neg = 1 - pos
        result["positive_label"] = positive_label
        result["sensitivity"] = float(cm[pos, pos] / max(cm[pos].sum(), 1))
        result["specificity"] = float(cm[neg, neg] / max(cm[neg].sum(), 1))
        if len(set(y_true)) == 2: result["roc_auc"] = float(roc_auc_score(np.asarray(y_true) == pos, probabilities[:, pos]))
    (out / f"{prefix}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    disp = ConfusionMatrixDisplay(cm, display_labels=label_names); disp.plot(cmap="Blues", values_format="d")
    plt.tight_layout(); plt.savefig(out / f"{prefix}_confusion_matrix.png", dpi=160); plt.close()
    if len(label_names) == 2 and positive_label is not None and len(set(y_true)) == 2:
        pos = label_names.index(positive_label)
        RocCurveDisplay.from_predictions(np.asarray(y_true) == pos, probabilities[:, pos]); plt.tight_layout()
        plt.savefig(out / f"{prefix}_roc.png", dpi=160); plt.close()
    return result
