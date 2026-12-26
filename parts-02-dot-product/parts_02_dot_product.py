# 部品2: 内積とコサイン類似度
# PyTorch 部品復習シリーズ / ROCm 環境で実行する
#
# この部品の使いどころ:
#   「似ている度合い」を数字にしたい場面すべて。
#   内積は「どれだけ同じ向きか」を測る「相性メーター」。
#   同じ向きならプラス、直角なら 0、逆向きならマイナス。
#
# このスクリプトでやること:
#   場面0: 内積そのもの（角度を変えると内積がどう変わるか）
#   場面1: 好みと商品の「相性」を比べる（おすすめ表示の入口）
#   場面2: 単語同士の「関係の強さ」を比べる（Attention の入口）
#
# 入力は全部、手で検算できる数字だけ。
# 実行: python parts_02_dot_product.py
# 出力: コンソールに数字、parts_02_dot_product.png / parts_02_dot_product_usage.png
# ※ROCm 実機では未検証（作成環境に GPU なし）。torch の通常 API のみ使用。


# --- print の出力を .log ファイルにも残す仕掛け ---
# 実行したときのコンソール表示を、カレントディレクトリに
# <このファイル名>.log として同じ内容で書き出す。
# print 文そのものは書き換えなくてよい（出口で二股に分ける）。
import sys
from pathlib import Path

_log_path = Path.cwd() / (Path(__file__).stem + ".log")
_log_file = open(_log_path, "w", encoding="utf-8")


class _Tee:
    """書かれた文字を、画面とログファイルの両方へ送る分岐器。"""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, text):
        for stream in self._streams:
            stream.write(text)

    def flush(self):
        for stream in self._streams:
            stream.flush()


sys.stdout = _Tee(sys.stdout, _log_file)

import matplotlib

matplotlib.use("Agg")  # ヘッドレス前提: 画面に出さず PNG に保存
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

# 日本語フォントがあれば使う（猫・犬などの文字が欠けて警告が出るのを防ぐ）
from matplotlib import font_manager

_available_fonts = {f.name for f in font_manager.fontManager.ttflist}
for _candidate in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "TakaoGothic"):
    if _candidate in _available_fonts:
        plt.rcParams["font.family"] = _candidate
        break

# --- 環境確認（第0回と同じ形式） ---
print("PyTorch:", torch.__version__)
print("ROCm (HIP):", torch.version.hip)
print("CUDA/ROCm available:", torch.cuda.is_available())
device = "cuda" if torch.cuda.is_available() else "cpu"
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")
print("Using device:", device)
print()
print("部品2: 内積とコサイン類似度")
print("内積を使うと、2つのベクトルの「似ている度合い（類似度）」を数字で確認できる。")
print("同じ向きなら大きく、直角なら0、逆向きならマイナスになる。")
print("ただし、内積が類似度として働くかどうかは、元のベクトルの作り方次第。")
print("似たもの同士が同じ向きになるよう、ベクトルを設定するロジックが別途必要になる。")
print("この部品では、その設定が済んだベクトルを使って、内積とコサイン類似度の測り方だけを見る。")
print("コサイン類似度は、内積を2つのベクトルの長さ（部品1のL2ノルム）で割ったもの。")
print("内積だけだと長さの分まで混ざるので、ノルムで割って向きの近さだけを取り出す。")
print("「コサイン」という名前は、2つのベクトルの間の角度のコサイン（cos）そのものだから。")
print("長さ1同士では内積＝cos(角度)になり、場面0でそのまま確かめる。")
print()
print("※.この部品の解説とコード整備は、Meta社のMuse（まるちゃん）がアドバイザーとして手伝っている。")
print()


def dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """内積 a・b を数字で返す"""
    return torch.dot(a, b).item()


def show(x: torch.Tensor) -> str:
    """テンソルを値だけの文字列にする（device='cuda:0' 等を出さない）。

    .tolist() で普通のリストに直すと device の情報が消える。
    小数点以下3桁にそろえて読みやすくする。
    例: tensor([1., 0.], device='cuda:0') -> [1.000, 0.000]
    """
    return "[" + ", ".join(f"{i:.3f}" for i in x.tolist()) + "]"


# ============================================================
# 場面0: 内積そのもの
# 基準ベクトル (1, 0) と、角度θだけ回した長さ1のベクトル。
#   θ=0°   -> 内積 1    （同じ向き = 最大の相性）
#   θ=45°  -> 内積 0.71 （少しずれた向き）
#   θ=90°  -> 内積 0    （直角 = 無関係）
#   θ=180° -> 内積 -1   （逆向き = 真逆）
# 検算: 長さ1同士の内積は cosθ そのもの。cos0°=1、cos90°=0、cos180°=-1。
# ============================================================
print("=== 場面0: 角度と内積 ===")
print("base = 基準ベクトル（真横を向いた、長さ1の矢印）")
print("v    = base を角度の分だけ回したベクトル（こちらも長さ1の矢印）")
print("数字は [x成分, y成分]。内積は「向きの近さ」で、1=同じ向き、0=直角、-1=真逆")
print("関係はこう:")
print("  ラジアン = 角度の言い換え（180°=3.142、90°=1.571、45°=0.785、0°=0）")
print("  v = [cos(ラジアン), sin(ラジアン)]。回した矢印の先の座標そのもの")
print("  内積 = base・v = 1×vのx成分 + 0×vのy成分 = vのx成分だけが残る")
print("  つまり角度が開くほど v のx成分が減り、内積も 1 → 0.71 → 0 → -1 と減っていく")
print("変数と下のログの言葉の対応:")
print("    deg  = 角度（0、45、90、180）")
print("    t    = ラジアン（角度の言い換え）")
print("    base = base（基準・真横）")
print("    v    = v（deg°回した向き）")
print("    d    = 内積（向きの近さ）")
print("関連するimportとコードはこうなっている:")
print("    import numpy as np")
print("    import torch")
print("    t = np.deg2rad(deg)")
print("    v = torch.tensor([np.cos(t), np.sin(t)], dtype=torch.float32, device=device)")
print("    d = dot(base, v)")
base = torch.tensor([1.0, 0.0], device=device)
angles = [0, 45, 90, 180]
dots = []
for deg in angles:
    t = np.deg2rad(deg)
    v = torch.tensor([np.cos(t), np.sin(t)], dtype=torch.float32, device=device)
    d = dot(base, v)
    print(30*'-')
    print(f'|角度  =  {deg}°\n|ラジアン  =  {t:.3f}\n|base（基準・真横）  =  {show(base)}\n|v（{deg}°回した向き）  =  {show(v)}\n|内積（向きの近さ）  =  1×{v[0]:.3f} + 0×{v[1]:.3f} = {d:.2f}')
    dots.append(d)
    #print(f"|角度 {deg:>3}°: 内積 = {d:.2f}")
print("図の説明（parts_02_dot_product.png）")
print("左は base（真横の黒い矢印）と角度を変えた4本の矢印、")
print("右は角度と内積の折れ線で、赤い点（0°・45°・90°・180°）がcos のカーブの上に乗っている。内積が cos(角度) そのものなのが図でも分かる")
print()

# ============================================================
# 場面1: 好みと商品の「相性」を比べる
# 2つの軸は [甘さ, 辛さ]。好みは (2, 1) = 甘い寄り。
#   商品A (2, 1): 内積 5、コサイン類似度 1.00（好みとまったく同じ向き）
#   商品B (0, 2): 内積 2、コサイン類似度 0.45（辛い寄りで、向きが少し違う）
#   商品C (-2, 1): 内積 -3、コサイン類似度 -0.60（甘さが真逆）
# コサイン類似度 = 内積を長さで割ったもの。長さの影響を消して
# 「向きの近さだけ」を比べられるので、おすすめ表示ではこちらがよく使われる。
# ============================================================
print("=== 場面1: 好みとの相性（おすすめ表示の入口） ===")
print("数字は [甘さ, 辛さ]。好み (2, 1) は甘い寄り")
print("内積には「向きの近さ」と「長さの大きさ」が混ざっている")
print("コサイン類似度 = 内積 ÷ (好みの長さ × 商品の長さ) で、長さの分を消して向きだけ比べる")
print("変数と下のログの言葉の対応:")
print("    taste = 好み")
print("    v     = 商品")
print("    d     = 内積")
print("    c     = コサイン類似度")
print("関連するimportとコードはこうなっている:")
print("    import torch.nn.functional as F")
print("    d = dot(taste, v)")
print("    c = F.cosine_similarity(taste, v, dim=0).item()")
taste = torch.tensor([2.0, 1.0], device=device)
items = {
    "商品A (2,1)": torch.tensor([2.0, 1.0], device=device),
    "商品B (0,2)": torch.tensor([0.0, 2.0], device=device),
    "商品C (-2,1)": torch.tensor([-2.0, 1.0], device=device),
}
cos_sims = {}
for name, v in items.items():
    d = dot(taste, v)
    c = F.cosine_similarity(taste, v, dim=0).item()
    cos_sims[name] = c
    lt = torch.linalg.norm(taste).item()  # 部品1のノルム = 長さ
    lv = torch.linalg.norm(v).item()
    print(30 * '-')
    print(f"|{name}\n|内積 = {taste[0]:.0f}×{v[0]:.0f} + {taste[1]:.0f}×{v[1]:.0f} = {d:.1f}")
    print(f"|長さ（L2ノルム）: 好み {lt:.3f}、商品 {lv:.3f}")
    print(f"|コサイン類似度 = {d:.1f} ÷ ({lt:.3f} × {lv:.3f}) = {d:.1f} ÷ {lt * lv:.3f} = {c:.2f}")
print("-> コサイン類似度が 1 に近い A が一番おすすめ。C は真逆なのでマイナス")
print("図の説明（parts_02_dot_product_usage.png 左）")
print("好みとのコサイン類似度の棒グラフで、A=1.00、B=0.45、C=-0.60。Aの棒が一番高く、Cは下向き（マイナス）になっている。似ている商品ほど棒が高いのが図でも分かる")
print()

# ============================================================
# 場面2: 単語同士の「関係の強さ」を比べる
# 4単語を2次元のベクトルで表して、コサイン類似度を全部比べる。
#   猫と犬は 0.99（ほぼ同じ向き = 仲間）、猫と車は 0.29（あまり関係ない）、
#   猫と魚は 0.85、車と魚は -0.26（向きが少し逆）。
# Attention はこの表を「どの単語がどの単語を見るか」の重みに使う。
# ============================================================
print("=== 場面2: 単語同士の関係（Attention の入口） ===")
print("4単語を2次元のベクトルで表して、コサイン類似度を全部比べる")
print("先にL2ノルムで割って長さを1にそろえると、内積がそのままコサイン類似度になる")
print("表同士を掛け算すると、全組み合わせの内積が一度に出る")
print("変数と下のログの言葉の対応:")
print("    words = 単語ベクトル（手作りの数字）")
print("    names = 単語の名前（猫・犬・車・魚）")
print("    emb   = 単語ベクトルの表")
print("    emb_n = 長さ1にそろえた表")
print("    sim   = コサイン類似度の表（行と列の単語の相性）")
print("関連するimportとコードはこうなっている:")
print("    import torch")
print("    import torch.nn.functional as F")
print("    emb = torch.tensor([words[k] for k in names], dtype=torch.float32, device=device)")
print("    emb_n = F.normalize(emb, dim=1)")
print("    sim = (emb_n @ emb_n.T).cpu().numpy()")
words = {
    "猫": [1.0, 0.2],
    "犬": [0.9, 0.3],
    "車": [0.1, 1.0],
    "魚": [0.8, -0.3],
}
names = list(words)
print("単語ベクトルの中身（手作りの数字）:")
for k in names:
    print(f"    {k} = {words[k]}")
emb = torch.tensor([words[k] for k in names], dtype=torch.float32, device=device)
emb_n = F.normalize(emb, dim=1)  # 長さを1にそろえる -> 内積がそのままコサイン類似度
sim = (emb_n @ emb_n.T).cpu().numpy()
print("コサイン類似度（行と列の単語の相性）:")
header = "      " + "  ".join(f"{n:>4}" for n in names)
print(header)
for i, n in enumerate(names):
    print(f"{n:>4}  " + "  ".join(f"{sim[i, j]:5.2f}" for j in range(len(names))))
print("-> 猫と犬 0.99 が一番近く、車と魚 -0.26 が一番遠い")
print("図の説明（parts_02_dot_product_usage.png 右）")
print("単語同士のコサイン類似度のヒートマップで、猫と犬の所が一番緑に近く、車と魚の所が赤寄りになっている。似ている組み合わせほど数字が1に近いのが図でも分かる")
print()

# ============================================================
# チャート1: 角度と内積（場面0）
# 左: 基準ベクトルと角度を変えた4本の矢印
# 右: 角度と内積の折れ線（cos のカーブそのもの）
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

ax = axes[0]
ax.annotate("", xy=(1, 0), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="black", lw=2))
ax.text(1.05, 0.1, "base (1,0)", fontsize=10)
colors = ["tab:blue", "tab:green", "tab:orange", "tab:red"]
for deg, c in zip(angles, colors):
    t = np.deg2rad(deg)
    ax.annotate("", xy=(np.cos(t), np.sin(t)), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=c, lw=1.5))
    ax.text(np.cos(t) * 1.15, np.sin(t) * 1.15 + 0.08, f"{deg}°", color=c, fontsize=10)
ax.set_xlim(-1.4, 1.4)
ax.set_ylim(-1.2, 1.4)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.set_title("場面0: Same direction = big dot product")

ax = axes[1]
xs = np.linspace(0, 180, 100)
ax.plot(xs, np.cos(np.deg2rad(xs)), color="tab:blue")
ax.plot(angles, dots, "o", color="tab:red")
for deg, d in zip(angles, dots):
    ax.text(deg + 4, d + 0.06, f"{deg}°: {d:.2f}", fontsize=9)
ax.axhline(0, color="gray", lw=0.8)
ax.set_xlabel("angle (degrees)")
ax.set_ylabel("dot product")
ax.set_title("場面0: Dot product = cos(angle)")
ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig("parts_02_dot_product.png", dpi=120)
print("Saved: parts_02_dot_product.png")

# ============================================================
# チャート2: 使いどころ（場面1と場面2）
# 左: 好みとのコサイン類似度の棒グラフ（A=1.00、B=0.45、C=-0.60）
# 右: 単語同士の類似度のヒートマップ
# ============================================================
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

ax = axes[0]
labels = ["A", "B", "C"]
vals = [cos_sims[k] for k in items]
bar_colors = ["tab:blue" if v > 0 else "tab:red" for v in vals]
ax.bar(labels, vals, color=bar_colors)
ax.axhline(0, color="gray", lw=0.8)
ax.set_ylim(-1.1, 1.1)
ax.set_ylabel("cosine similarity to taste")
ax.set_title("場面1: Which item matches the taste?")
for i, v in enumerate(vals):
    ax.text(i, v + 0.08 if v >= 0 else v - 0.15, f"{v:.2f}", ha="center", fontsize=10)
ax.grid(True, axis="y", alpha=0.3)

ax = axes[1]
im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdYlGn")
ax.set_xticks(range(len(names)))
ax.set_yticks(range(len(names)))
ax.set_xticklabels(names)
ax.set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(names)):
        ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=10)
ax.set_title("場面2: Word similarity (Attention's raw material)")
fig.colorbar(im, ax=ax, shrink=0.8)

fig.tight_layout()
fig.savefig("parts_02_dot_product_usage.png", dpi=120)
print("Saved: parts_02_dot_product_usage.png")
