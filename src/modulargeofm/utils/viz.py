import matplotlib.pyplot as plt

def create_validation_figure(images, gts, preds, probs=None):
    row = len(images)
    col = 4 if probs is not None else 3
    fig, axes = plt.subplots(row, col, figsize=(15, 5*row))

    # Image
    for i in range(row):
        axes[i, 0].imshow(images[i, :, :,:].cpu().numpy())
        axes[i, 0].set_title("Input Image")
        axes[i, 0].axis("off")

    # Ground Truth
    for i in range(row):
        axes[i, 1].imshow(gts[i, :, :].squeeze().cpu().numpy(), cmap="gray")
        axes[i, 1].set_title("Ground Truth")
        axes[i, 1].axis("off")

    # Prediction
    for i in range(row):
        axes[i, 2].imshow(preds[i, :, :].squeeze().cpu().numpy(), cmap="gray")
        axes[i, 2].set_title("Prediction")
        axes[i, 2].axis("off")
    
    # Probabilities (if available)
    if probs is not None:
        for i in range(row):
            axes[i, 3].imshow(probs[i, :, :].squeeze().cpu().numpy(), cmap="viridis", alpha=0.5)
            axes[i, 3].set_title("Probabilities/confidence")
            axes[i, 3].axis("off")

    plt.tight_layout()
    return fig