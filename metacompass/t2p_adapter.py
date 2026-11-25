"""Use pinned author modules with an explicitly different CPTAC split and missingness loss."""
import importlib.util
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data_pipeline.download import file_digest
from metacompass.protein import seed_everything
from metacompass.structured_training import optimize
from models.proteomic_transfer import masked_huber


T2P_REVISION = "f56595d44fc0b9b8534bb050d4d187c9547a97e6"


def load_author(path):
    head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if head != T2P_REVISION:
        raise ValueError("T2Pdecoder source must use the reviewed commit")
    file = Path(path) / "src/model.py"
    spec = importlib.util.spec_from_file_location("official_t2p_model", file)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def clean(x):
    return torch.nan_to_num(x, nan=0.)


def embedding_loss(a, b):
    similarity = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T
    off = ~torch.eye(len(a), dtype=torch.bool, device=a.device)
    # Author CosineEmbeddingLoss, including all off-diagonal negatives.
    return (1 - similarity.diag()).mean() + (similarity.relu() * off).sum() / off.sum().clamp_min(1)


def normalize_latents(z):
    return (z - z.mean(-1, keepdim=True)) / z.std(-1, unbiased=False, keepdim=True).clamp_min(1e-6)


def train_t2p(data, author, cfg, out, device):
    mod = load_author(author)
    seed_everything(cfg["seed"], cfg["threads"])
    width = next(iter(data["train"].values()))["x"].shape[1]
    net = nn.ModuleDict({k: mod.EmbeddingModel(width, [951, 184, 162], 12) for k in ("rna", "protein")}).to(device)

    def pretrain(study, ix, d, rng, training):
        x, y = (clean(d[k][ix].to(device)) for k in ("x","protein"))
        loss = embedding_loss(net["rna"](x), net["protein"](y))
        return loss, {}

    seed = cfg["seed"]
    latent = optimize(f"official_t2p_align_{seed}", net, data, pretrain, cfg, device, out)
    net.eval().requires_grad_(False)
    vae = mod.VAE(input_size=width, hidden_size=12, node_num=[470,462,244], p_drop=.1).to(device)
    for part in ("train", "validation"):
        for row in data[part].values():
            with torch.no_grad():
                row["t2p_protein_z"] = normalize_latents(net["protein"](clean(row["protein"].to(device)))).cpu()

    def decoder(study, ix, d, rng, training):
        y = d["protein"][ix].to(device)
        z = d["t2p_protein_z"][ix].to(device)
        prediction, mu, logvar, _, mean = vae(clean(y))
        loss = masked_huber(prediction, y)
        kl = -.5 * (1 + logvar - mu.square() - logvar.exp()).mean()
        align = F.mse_loss(mean, z)
        return loss + .01 * kl + align, {"reconstruction": loss, "kl": kl, "protein_latent": align}

    result = optimize(f"official_t2p_decoder_{seed}", vae, data, decoder, cfg, device, out)
    dev_alignment = []
    vae.eval()
    outputs = {}
    with torch.no_grad():
        for data_val in data["validation"].values():
            x = clean(data_val["x"].to(device))
            y = clean(data_val["protein"].to(device))
            a, b = F.normalize(net["rna"](x), dim=1), F.normalize(net["protein"](y), dim=1)
            sim = a @ b.T
            dev_alignment.append((float(sim.diag().mean()), float((sim.argmax(1) == torch.arange(len(sim), device=device)).float().mean()), 1/len(sim)))
        for n, d in data["test"].items():
            outputs[n] = vae.decode(normalize_latents(net["rna"](clean(d["x"].to(device))))).cpu()
    return outputs, {"align": latent, "decoder": result, "author_revision": T2P_REVISION,
                     "author_model_sha256": file_digest(Path(author) / "src/model.py"),
                     **dict(zip(("paired_cosine","top1_retrieval","random_top1"), np.mean(dev_alignment,axis=0), strict=True))}
