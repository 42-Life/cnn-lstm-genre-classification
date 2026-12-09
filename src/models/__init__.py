"""Model factory: build_model("cnn" | "lstm" | "crnn")."""
from src.models.cnn import CNN
from src.models.crnn import CRNN
from src.models.lstm import BiLSTM

# Used assistive AI to generate code for the model registry and build_model factory; verified it is what we wanted before applying.
MODELS = {"cnn": CNN, "lstm": BiLSTM, "crnn": CRNN}


def build_model(name, n_classes=8, **kwargs):
    if name not in MODELS:
        raise ValueError(f"Unknown model {name!r}; choose from {list(MODELS)}")
    return MODELS[name](n_classes=n_classes, **kwargs)
