import matplotlib.pyplot as plt
import numpy as np 
import matplotlib.cm as cm
from matplotlib.patches import Patch
from matplotlib.colors import ListedColormap

def get_cmap(num_classes):
    if num_classes <= 10:
        base = cm.get_cmap('tab10')
    elif num_classes <= 20:
        base = cm.get_cmap('tab20')
    else:
        # fallback: continuous → discretized
        base = cm.get_cmap('hsv')

    colors = base(np.linspace(0, 1, num_classes))
    return ListedColormap(colors), colors

def create_validation_figure(images, gts, preds, num_classes, probs=None, names=[]):
    row = len(images)
    # print('row:', row)
    col = 4 if probs is not None else 3
    fig, axes = plt.subplots(row, col, figsize=(15, 5*row), squeeze=False)
    cmap, colors = get_cmap(num_classes)
    legend_elements = [Patch(facecolor=colors[i], edgecolor='k', label=f'Class {i}') for i in range(num_classes)]
    fig.legend(handles=legend_elements, loc='upper center', ncol=num_classes)

    # Image
    for i in range(row):
        # print('i', i)
        axes[i, 0].imshow(images[i, :, :,:].cpu().numpy())
        axes[i, 0].set_title(f"Input Image {names[i]}  ")
        axes[i, 0].axis("off")

    # Ground Truth
    for i in range(row):
        axes[i, 1].imshow(gts[i, :, :].squeeze().cpu().numpy(), cmap=cmap, vmin=0, vmax=num_classes-1)
        axes[i, 1].set_title(f"Ground Truth {names[i]}")
        axes[i, 1].axis("off")

    # Prediction
    for i in range(row):
        axes[i, 2].imshow(preds[i, :, :].squeeze().cpu().numpy(), cmap=cmap, vmin=0, vmax=num_classes-1)
        axes[i, 2].set_title(f"Prediction {names[i]}")
        axes[i, 2].axis("off")
    
    # Probabilities (if available)
    if probs is not None:
        for i in range(row):
            axes[i, 3].imshow(probs[i, :, :].squeeze().cpu().numpy(), cmap="viridis", alpha=0.5)
            axes[i, 3].set_title(f"Probabilities/confidence {names[i]}")
            axes[i, 3].axis("off")

    plt.tight_layout()
    return fig