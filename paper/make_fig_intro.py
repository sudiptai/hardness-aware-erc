"""Fig. 1 (introduction): the same model, the same 8-turn window, two messages that need very different amounts of context.
Illustrative dialogues (not corpus material); probabilities are illustrative."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import os, textwrap

OUT = os.path.join(os.path.dirname(__file__), 'figures'); os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
INK, GREY, BLUE, RED, GREEN = '#1a1a1a', '#6b6b6b', '#1f77b4', '#c0392b', '#2e7d32'
LEFT_BUBBLE, RIGHT_BUBBLE, SCREEN = '#efefef', '#d6e9fb', '#fafafa'

fig = plt.figure(figsize=(7.1, 4.6)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis('off')

def phone(x0, title, turns, target_idx, kstar, verdict_lines, note):
    W, H, y0 = 30, 43, 16
    ax.add_patch(FancyBboxPatch((x0, y0), W, H, boxstyle='round,pad=0.4,rounding_size=2.2', fc='#111111', ec='#111111'))
    ax.add_patch(FancyBboxPatch((x0 + 0.9, y0 + 0.9), W - 1.8, H - 1.8, boxstyle='round,pad=0.2,rounding_size=1.6', fc=SCREEN, ec='none'))
    ax.add_patch(Rectangle((x0 + 0.9, y0 + H - 5.3), W - 1.8, 4.4, fc='#e6e6e6', ec='none'))
    ax.text(x0 + W / 2, y0 + H - 3.1, title, ha='center', va='center', fontsize=7, color=INK, fontweight='bold')
    y = y0 + H - 7.2
    for i, (side, who, text) in enumerate(turns):
        lines = textwrap.wrap(text, 34 if side == 'L' else 32)
        bh = 2.0 * len(lines) + 1.3; bw = min(W - 5, max(len(l) for l in lines) * 0.82 + 2.2)
        bx = x0 + 2.2 if side == 'L' else x0 + W - 2.2 - bw
        fc = LEFT_BUBBLE if side == 'L' else RIGHT_BUBBLE
        is_t = i == target_idx
        ax.add_patch(FancyBboxPatch((bx, y - bh), bw, bh, boxstyle='round,pad=0.25,rounding_size=0.9', fc=fc, ec=RED if is_t else 'none', lw=1.3 if is_t else 0, ls='--' if is_t else '-'))
        for j, l in enumerate(lines):
            ax.text(bx + 0.9, y - 1.3 - 2.0 * j, l, ha='left', va='center', fontsize=5.9, color=INK)
        ax.text(bx + (0 if side == 'L' else bw), y + 0.35, who, ha='left' if side == 'L' else 'right', va='bottom', fontsize=4.8, color=GREY)
        if is_t:
            ax.annotate('target\nutterance', xy=(bx + bw, y - bh / 2), xytext=(x0 + W + 1.2, y - bh / 2), fontsize=5.8, color=RED, va='center', arrowprops=dict(arrowstyle='-', color=RED, lw=0.8))
        y -= bh + 2.2
    # verdict box below the phone
    vb_h = 2.6 * len(verdict_lines) + 1.2; vy = y0 - 1.6 - vb_h
    ax.add_patch(FancyBboxPatch((x0 + 1.0, vy), W - 2.0, vb_h, boxstyle='round,pad=0.2,rounding_size=0.8', fc='white', ec='#bbbbbb', lw=0.7))
    for j, (txt, col) in enumerate(verdict_lines):
        ax.text(x0 + 2.0, vy + vb_h - 1.5 - 2.6 * j, txt, ha='left', va='center', fontsize=6.0, color=col, family='DejaVu Sans Mono')
    ax.text(x0 + W / 2, vy - 2.4, kstar, ha='center', va='center', fontsize=7.2, color=INK, fontweight='bold')
    ax.text(x0 + W / 2, vy - 4.7, note, ha='center', va='center', fontsize=6.0, color=GREY)

turns_a = [('L', 'Riya', 'The client just moved the deadline to Friday.'),
           ('L', 'Riya', 'And they want the whole demo rebuilt.'),
           ('R', 'Arjun', 'I cancelled my leave for this project.'),
           ('L', 'Riya', 'I know. Can you stay late again tonight?'),
           ('R', 'Arjun', 'Okay.')]
phone(6, 'Project team', turns_a, 4, 'needs context: k* = 4',
      [('k = 0  ->  neutral     (p = 0.71)', GREY), ('k = 8  ->  frustrated (p = 0.64)', GREEN)],
      'wrong alone, right with the previous turns')

turns_b = [('L', 'Riya', 'Sorry, the report went out without your name on it.'),
           ('R', 'Arjun', 'You promised me this would not happen again!'),
           ]
phone(50, 'Riya', turns_b, 1, 'needs no context: k* = 0',
      [('k = 0  ->  angry  (p = 0.88)', GREEN), ('k = 8  ->  angry  (p = 0.86)', GREEN)],
      'right alone; eight turns of history change nothing')

# centre arrow / question
ax.text(50, 63.6, 'Every ERC system reads the same fixed window (here 8 turns) for both messages.', ha='center', va='center', fontsize=7.6, color=INK, fontweight='bold')
ax.text(50, 61.0, 'This paper asks: can a label-free hardness score tell, before classifying, which message needs the window and how long it should be?', ha='center', va='center', fontsize=6.4, color=GREY)
ax.text(50, 1.2, 'Illustrative dialogues and probabilities (not corpus material). k = number of preceding utterances read; k* = smallest k at which the classifier is confidently right.', ha='center', va='center', fontsize=5.4, color=GREY)
fig.savefig(f'{OUT}/fig0_chat_example.pdf', bbox_inches='tight'); fig.savefig(f'{OUT}/fig0_chat_example.png', dpi=160, bbox_inches='tight'); plt.close(fig)
print('ok')
