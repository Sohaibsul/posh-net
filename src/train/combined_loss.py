"""
Combined Loss: CE + Dice + Focal-Tversky (Stage B - Attention U-Net variant)

Matches the loss design described in the Kaggle notebook's metadata:
"Reduced CE + stronger Dice + Focal-Tversky weighting" - genuinely
different from UnifiedFocalLoss (used in the RETFound-Green pipeline),
tested here to isolate whether the loss function itself (not just the
architecture swap) contributes to the observed performance gap.

Focal Tversky Loss (Abraham & Khan, 2019) generalizes Dice/Tversky loss
with a focusing parameter gamma that up-weights hard, poorly-segmented
examples - particularly relevant for tiny, hard-to-segment lesions like
MA, matching the notebook's stated "MA focus" design intent.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_dice_loss(probs, targets, eps=1e-6):
    """(1 - Dice) per class, averaged over classes and batch."""
    dims = (0, 2, 3)
    intersection = (probs * targets).sum(dims)
    union = probs.sum(dims) + targets.sum(dims)
    dice = (2 * intersection + eps) / (union + eps)
    return 1 - dice.mean()


def focal_tversky_loss(probs, targets, alpha=0.7, beta=0.3, gamma=0.75, eps=1e-6):
    """
    Args:
        alpha: weight on false positives
        beta: weight on false negatives (beta > alpha biases the loss
            toward recall - catching small lesions like MA matters more
            here than a few extra false positives)
        gamma: focusing parameter - gamma < 1 up-weights harder
            (lower-Tversky-index) classes more strongly
    """
    dims = (0, 2, 3)
    tp = (probs * targets).sum(dims)
    fp = (probs * (1 - targets)).sum(dims)
    fn = ((1 - probs) * targets).sum(dims)

    tversky_index = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    focal_tversky = (1 - tversky_index) ** gamma
    return focal_tversky.mean()


class CombinedCEDiceFocalTverskyLoss(nn.Module):
    """
    Args:
        class_weights: (num_classes,) per-class weights for the CE term
        ce_weight, dice_weight, ft_weight: relative weighting of the
            three loss terms - "reduced CE, stronger Dice, Focal-Tversky"
            per the notebook's design note, so CE gets the smallest share.
    """

    def __init__(self, class_weights=None, ce_weight=0.3, dice_weight=0.4,
                 ft_weight=0.3, ft_alpha=0.7, ft_beta=0.3, ft_gamma=0.75):
        super().__init__()
        self.class_weights = class_weights
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.ft_weight = ft_weight
        self.ft_alpha = ft_alpha
        self.ft_beta = ft_beta
        self.ft_gamma = ft_gamma

    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)

        if self.class_weights is not None:
            weights = self.class_weights.to(logits.device).view(1, -1, 1, 1)
            ce = F.binary_cross_entropy_with_logits(logits, targets, weight=weights)
        else:
            ce = F.binary_cross_entropy_with_logits(logits, targets)

        dice = soft_dice_loss(probs, targets)
        ft = focal_tversky_loss(probs, targets, alpha=self.ft_alpha,
                                 beta=self.ft_beta, gamma=self.ft_gamma)

        return self.ce_weight * ce + self.dice_weight * dice + self.ft_weight * ft


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    class_weights = torch.tensor([2.0, 1.5, 1.0, 1.0])
    loss_fn = CombinedCEDiceFocalTverskyLoss(class_weights=class_weights).to(device)

    logits = torch.randn(2, 4, 64, 64, requires_grad=True).to(device)
    targets = (torch.rand(2, 4, 64, 64) > 0.9).float().to(device)

    loss = loss_fn(logits, targets)
    print(f"Combined loss value: {loss.item():.4f}")
    loss.backward()
    print(f"Gradient computed successfully: {logits.grad is not None}")
