"""
Generate system architecture diagram for the report.
Saves to results/system_architecture.png

Run: python generate_architecture_diagram.py
"""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import os

fig, ax = plt.subplots(1, 1, figsize=(16, 9))
ax.set_xlim(0, 16)
ax.set_ylim(0, 9)
ax.axis('off')
fig.patch.set_facecolor('white')

# Colors
TEAL = '#028090'
SEAFOAM = '#00A896'
BLUE = '#3B82F6'
PURPLE = '#8B5CF6'
ORANGE = '#F59E0B'
GREEN = '#10B981'
RED = '#EF4444'
DARK = '#1E293B'

def draw_box(ax, x, y, w, h, color, text, fontsize=9, text_color='white', alpha=0.9):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.1",
                          facecolor=color, edgecolor='none', alpha=alpha)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color=text_color,
            linespacing=1.4)

def draw_arrow(ax, x1, y1, x2, y2, color=DARK):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))

# Title
ax.text(8, 8.5, 'Gait Guardian \u2014 System Architecture', ha='center', va='center',
        fontsize=18, fontweight='bold', color=DARK, fontfamily='serif')

# Row 1: Input Pipeline
draw_box(ax, 0.5, 6.5, 2.0, 1.2, TEAL, 'Video Input\n(TUG Test)')
draw_arrow(ax, 2.5, 7.1, 3.2, 7.1)

draw_box(ax, 3.2, 6.5, 2.3, 1.2, SEAFOAM, 'MediaPipe\nBlazePose\n33 landmarks')
draw_arrow(ax, 5.5, 7.1, 6.2, 7.1)

draw_box(ax, 6.2, 6.5, 2.3, 1.2, BLUE, 'Keypoint\nMapping\n33 \u2192 17 COCO')
draw_arrow(ax, 8.5, 7.1, 9.2, 7.1)

draw_box(ax, 9.2, 6.5, 2.5, 1.2, PURPLE, 'Normalise &\nResample\n\u2192 130 frames')
draw_arrow(ax, 11.7, 7.1, 12.4, 7.1)

draw_box(ax, 12.4, 6.5, 2.5, 1.2, ORANGE, 'Feature\nExtraction\n34-dim/frame')

# Row 2: Two pathways split
draw_arrow(ax, 13.65, 6.5, 5.0, 5.3, color='#6366F1')
draw_arrow(ax, 13.65, 6.5, 11.5, 5.3, color='#EC4899')

# Sequential pathway
draw_box(ax, 1.0, 4.0, 3.0, 1.2, '#6366F1',
         'Sequential\n(130, 34) + (11,)\nTemporal keypoints', fontsize=9)

draw_box(ax, 4.5, 4.0, 2.0, 1.2, '#7C3AED',
         'Tabular\n11 clinical\nparameters', fontsize=9)

# Statistical pathway
draw_box(ax, 9.5, 4.0, 3.0, 1.2, '#EC4899',
         'Statistical\n340 + 11 = 351-dim\n10 stats \u00d7 34 channels', fontsize=9)

draw_box(ax, 13.0, 4.0, 2.0, 1.2, '#7C3AED',
         'Tabular\n11 clinical\nparameters', fontsize=9)

# Row 3: Models
models_dl = [('BiLSTM', TEAL, 1.0), ('1D-CNN', BLUE, 3.5)]
for name, color, x in models_dl:
    draw_box(ax, x, 2.2, 2.0, 1.2, color, name, fontsize=11)
    draw_arrow(ax, x + 1.0, 4.0, x + 1.0, 3.4)

models_ml = [('MLP', PURPLE, 7.0), ('Random\nForest', GREEN, 9.0),
             ('XGBoost', ORANGE, 11.0), ('SVM', RED, 13.0)]
for name, color, x in models_ml:
    draw_box(ax, x, 2.2, 1.7, 1.2, color, name, fontsize=10)
    draw_arrow(ax, x + 0.85, 4.0, x + 0.85, 3.4)

# Row 4: Post-processing
for x in [2.0, 4.5, 7.85, 9.85, 11.85, 13.85]:
    draw_arrow(ax, x, 2.2, 7.5, 1.3, color='#94A3B8')

draw_box(ax, 5.5, 0.3, 4.0, 1.0, '#0F172A',
         'Confidence Calibration\nTemp Scaling (DL) | Isotonic Reg (ML)', fontsize=9)

draw_arrow(ax, 9.5, 0.8, 10.2, 0.8)

draw_box(ax, 10.2, 0.3, 2.5, 1.0, '#0F172A',
         'Phase Segmentation\n5 TUG Phases', fontsize=9)

draw_arrow(ax, 12.7, 0.8, 13.4, 0.8)

draw_box(ax, 13.4, 0.3, 2.0, 1.0, TEAL,
         'Web App\nDesktop App', fontsize=10)

# Labels
ax.text(3.0, 5.5, 'Sequential Pathway', ha='center', fontsize=10,
        fontweight='bold', color='#6366F1', fontstyle='italic')
ax.text(11.5, 5.5, 'Statistical Pathway', ha='center', fontsize=10,
        fontweight='bold', color='#EC4899', fontstyle='italic')

ax.text(0.5, 0.1, 'DL = Deep Learning  |  ML = Machine Learning  |  Temp = Temperature  |  IR = Isotonic Regression',
        fontsize=8, color='#64748B')

plt.tight_layout()
output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "system_architecture.png")
plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
print(f"System architecture diagram saved to: {output_path}")
plt.close()
