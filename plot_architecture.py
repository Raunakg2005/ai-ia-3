import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_box(ax, x, y, width, height, text, facecolor='#e6f2ff'):
    # Draw rectangle
    rect = patches.Rectangle((x, y), width, height, linewidth=1.5, edgecolor='black', facecolor=facecolor, zorder=2)
    ax.add_patch(rect)
    # Add text
    ax.text(x + width/2, y + height/2, text, ha='center', va='center', fontsize=9, fontweight='bold', wrap=True, zorder=3)
    return x + width/2, y, y + height

def draw_arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(facecolor='#333333', edgecolor='#333333', arrowstyle='-|>', lw=2), zorder=1)

def generate_architecture_diagram():
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.axis('off')
    ax.set_xlim(0, 10)
    ax.set_ylim(-1, 10.5)

    # 1. Data Collection
    cx1, bottom1, top1 = draw_box(ax, 3.0, 9.0, 4.0, 1.2, "Raw UCI Datasets\n(5 Regional Amalgamations)", facecolor='#d9ead3')
    
    # 2. Preprocessing
    cx2, bottom2, top2 = draw_box(ax, 3.0, 7.0, 4.0, 1.2, "Data Preprocessing\n(Missing Values handled,\nTarget Binarization)", facecolor='#fff2cc')
    
    # 3. Model Training
    cx3, bottom3, top3 = draw_box(ax, 0.5, 4.5, 4.0, 1.2, "Random Forest Classifier\n(n_estimators=200,\nclass_weight='balanced')", facecolor='#fce5cd')
    
    # 3.b Calibration
    cx3b, bottom3b, top3b = draw_box(ax, 5.5, 4.5, 4.0, 1.2, "Sigmoid Calibration\n(Platt Scaling via\nCalibratedClassifierCV)", facecolor='#fce5cd')
    
    # 4. Evaluation
    cx4, bottom4, top4 = draw_box(ax, 3.0, 2.0, 4.0, 1.2, "Threshold Tuning (30%)\n& 5-Fold Cross Validation", facecolor='#f4cccc')
    
    # 5. Output
    cx5, bottom5, top5 = draw_box(ax, 1.0, -0.5, 8.0, 1.2, "Outcome:\nContinuous risk scores mapped to patients\npredicting disease progression.", facecolor='#d9d2e9')

    # Straight arrows down
    draw_arrow(ax, cx1, bottom1, cx2, top2)
    
    # Preprocessing to RF
    draw_arrow(ax, cx2 - 1.0, bottom2, cx3, top3)
    
    # RF to Calibration
    draw_arrow(ax, cx3 + 2.0, 5.1, cx3b - 2.0, 5.1)
    
    # RF to Evaluation
    draw_arrow(ax, cx3, bottom3, cx4 - 1.0, top4)
    
    # Calibration to Evaluation
    draw_arrow(ax, cx3b, bottom3b, cx4 + 1.0, top4)
    
    # Evaluation to Output
    draw_arrow(ax, cx4, bottom4, cx5, top5)

    plt.title("Architectural Pipeline: Predictive Risk Scoring Model", fontsize=15, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig('submission/architectural_diagram.png', dpi=300, bbox_inches='tight')
    plt.savefig('architectural_diagram.png', dpi=300, bbox_inches='tight')
    print("Architectural diagram successfully generated as 'submission/architectural_diagram.png'")

if __name__ == "__main__":
    generate_architecture_diagram()
