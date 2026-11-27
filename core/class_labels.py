
# Binary classification label mapping

CLASS_LABELS = {
    0: "Benign / Non-disease-causing",
    1: "Pathogenic / Disease-causing"
}

def get_class_label(prediction):
    prediction = int(prediction)

    if prediction not in CLASS_LABELS:
        raise ValueError(f"Unknown prediction class: {prediction}")

    return CLASS_LABELS[prediction]
