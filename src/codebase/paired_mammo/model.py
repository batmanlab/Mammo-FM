"""A standard image backbone with one linear head per classification task."""

import torch
from torch import nn
from torch.nn import functional as F

from .data import tensor


def load_fine_tuned(path, endpoints, device):
    """Load one released encoder and all its task heads together."""
    from mammofm._model import _image_encoder, _strict_load

    encoder = _image_encoder()
    model = ImageClassifier(encoder, encoder.out_dim, endpoints)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    _strict_load(model, checkpoint["model"])
    return model.to(device).eval()


class ImageClassifier(nn.Module):
    def __init__(self, encoder, feature_dim, endpoints, fine_tune=False):
        super().__init__()
        self.encoder = encoder
        self.feature_dim = feature_dim
        self.fine_tune = fine_tune
        self.heads = nn.ModuleDict({
            name: nn.Linear(feature_dim, classes)
            for name, classes in endpoints.items()
        })
        self.encoder.requires_grad_(fine_tune)
        self.train(fine_tune)

    def train(self, mode=True):
        super().train(mode)
        if not self.fine_tune:
            # Keep normalization buffers and dropout fixed during linear probing.
            self.encoder.eval()
        return self

    def pair_features(self, pair, manifest, image_config):
        device = next(self.parameters()).device
        images = torch.cat([
            tensor(pair[view], manifest, image_config) for view in ("cc", "mlo")
        ]).to(device)
        # [2, 3, H, W] -> [2, D] -> [D]: average the two genuine views.
        features = self.encoder(images)
        if features.shape != (2, self.feature_dim):
            raise ValueError("The encoder must return one feature vector per image")
        if not torch.isfinite(features).all():
            raise ValueError("Nonfinite image features")
        return features.mean(dim=0)

    def patient_features(self, indexed_rows, manifest, image_config):
        cache, features = {}, {}
        for index, row in indexed_rows:
            breasts = []
            for pair in row["pairs"]:
                key = (pair["cc"], pair["mlo"])
                if key not in cache:
                    cache[key] = self.pair_features(pair, manifest, image_config)
                breasts.append(cache[key])
            # BreastMammo: one breast. DenseMammo density: average both breasts.
            # DenseMammo findings: only the breast explicitly annotated for them.
            features[index] = torch.stack(breasts).mean(dim=0)
        return features

    def forward_patient(self, indexed_rows, manifest, image_config):
        features = self.patient_features(indexed_rows, manifest, image_config)
        return {
            index: {name: head(vector) for name, head in self.heads.items()}
            for index, vector in features.items()
        }


def masked_patient_loss(outputs, indexed_rows):
    """Average over observed labels within a patient; unknowns contribute nothing."""
    losses = []
    for index, row in indexed_rows:
        for name, label in row["labels"].items():
            if label is None:
                continue
            logits = outputs[index][name]
            target = torch.tensor([int(label)], device=logits.device)
            losses.append(F.cross_entropy(logits[None], target))
    if not losses:
        raise ValueError("Patient has no observed labels for the selected tasks")
    return torch.stack(losses).mean()
