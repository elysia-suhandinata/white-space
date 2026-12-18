"""Contrastive loss for source-target article pairs."""

import torch
import torch.nn.functional as F


def contrastive_loss(source_emb, target_emb, temperature=0.05):
    """Reward each source for being closer to its own target than to the
    other targets in the batch.

    source_emb, target_emb: tensors of shape (batch_size, embedding_size).
    Row i of each belongs to the same clicked pair.
    """
    # Unit length, so a dot product equals cosine similarity.
    source_emb = F.normalize(source_emb, dim=1)
    target_emb = F.normalize(target_emb, dim=1)

    # Every source against every target: a (batch x batch) matrix.
    similarities = source_emb @ target_emb.T / temperature

    # For row i the correct answer is column i.
    labels = torch.arange(source_emb.shape[0], device=source_emb.device)

    return F.cross_entropy(similarities, labels)