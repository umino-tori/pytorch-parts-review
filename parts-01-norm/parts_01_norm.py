# 部品1: ノルム（長さの物差し）
# PyTorch 部品復習シリーズ / ROCm 環境で実行する
# 2026-12-06 ROCm 実機（RX 9060 XT）で実行確認済み。
#
# ============================================================
# このスクリプトのテーマ: 「ノルム = 大きさを1つの数字で表す物差し」
# ============================================================
# ノルム（norm）は、ベクトルの「長さ」や「大きさ」を測る方法です。
# 日常の距離のように、ズレや量がどれくらい大きいかを1つの数にまとめられます。
#
# なぜ機械学習で大事？
#   - 予測と正解のズレ（誤差）がたくさんあるとき、全体でどれくらい外しているかを
#     1つの数字にまとめたい。
#   - その数字（損失）を小さくするようにモデルを学習する。
#   つまり「ノルムで測れる」ことが、学習の出発点になる。
#
# この部品の使いどころ:
#   「あとどれくらいズレているか」を1つの数字で言いたい場面すべて。
#   ノルムは「物差し」。長さを測れないと「近い／遠い」が言えない。
#   実際の機械学習では、ズレは1個ではなくデータの個数ぶん（10個、100個…）ある。
#   その「たくさんのズレ」を1つの数字にまとめるのがノルムの仕事。
#
# このスクリプトでやること:
#   場面0: ノルムそのもの（物差しの種類で「長さ1」の形が変わる）
#   場面1: 10個のデータに対する予測のズレを、ノルムで1つの数字にまとめる
#   場面2: 10個の成分を持つベクトルのノルム（L1／L2／L∞ の意味を棒で見る）
#
# 実行: python parts_01_norm.py
# 出力: コンソールに数字、parts_01_norm.png / parts_01_norm_usage.png

import matplotlib

# GUIのない環境（サーバー/SSHなど）でも画像を保存できるようにする設定。
# "Agg" は画面表示ではなく、PNGなどのファイル出力用バックエンド。
matplotlib.use("Agg")  # ヘッドレス前提: 画面に出さず PNG に保存
import matplotlib.pyplot as plt  # グラフ描画用
import numpy as np  # 数値計算・配列操作用（sqrtなど）
import torch  # テンソル計算とノルム計算に使う

# --- 環境確認（第0回と同じ形式） ---
# 実行環境の情報を表示して、どのPyTorch/ROCm/GPUで動いているか確認する。
print("PyTorch:", torch.__version__)
print("ROCm (HIP):", torch.version.hip)
print("CUDA/ROCm available:", torch.cuda.is_available())

# GPU（ROCmでは torch.cuda API で扱える）が使えるなら "cuda"、なければ "cpu" を使う。
device = "cuda" if torch.cuda.is_available() else "cpu"

# 利用可能なGPUがあれば、GPU名を一覧表示する。
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")

print("Using device:", device)
print()


def l2(vec: torch.Tensor) -> float:
    """L2ノルム（ユークリッド距離）を計算して Python の float で返す補助関数。

    L2ノルムは「各成分を2乗して足し、平方根を取る」長さ。
    例: (3, 4) -> sqrt(3^2 + 4^2) = 5
    """
    # ord=2 は L2ノルムを意味する。
    # .item() でテンソル(1個の数)を普通のPythonの数値に変換する。
    return torch.linalg.vector_norm(vec, ord=2).item()


# ============================================================
# 場面0: ノルムそのもの
# ============================================================
# ベクトル (3, 4) の長さは、物差し（ノルムの種類）で答えが変わる。
#   L2 = sqrt(3^2 + 4^2) = 5  … 普通の直線距離（斜めの距離）
#   L1 = |3| + |4| = 7        … 縦横に進んだ距離（マンハッタン距離）
#   L∞ = max(|3|, |4|) = 4    … 一番大きい成分だけを見る
print("=== parts_01_norm.png/左: 物差しの種類で「長さ」が変わる ===")

# 2次元ベクトル v = (3, 4) を作る。
# device=device により、CPU/GPUのどちらで計算するかを環境に合わせる。
v = torch.tensor([3.0, 4.0], device=device)

# 同じベクトルでも、ノルムの種類(ord)を変えると「長さ」の定義が変わる。
print(
    f"v=(3,4): chart/L2={l2(v):.1f} "
    f"L1={torch.linalg.vector_norm(v, ord=1).item():.1f}  "
    f"L∞={torch.linalg.vector_norm(v, ord=float('inf')).item():.1f}"
)
print()

# ============================================================
# 場面1: 10個のデータに対する「ズレの合計点」
# ============================================================
# 正解は y = 2x + 1（x = 0..9 の10個）。
# 予測Aは「そこそこ当たるモデル」、予測Bは「よく外すモデル」。
#
# 各データ点で「予測 - 正解」を計算すると、ズレが10個できる。
# その10個をベクトルとしてまとめ、ノルムを取ると
# 「A のズレは ○○、B のズレは ○○」と1つの数字で比べられる。
#
# NN（ニューラルネット）の学習は、この「ズレの大きさ」を小さくしていく作業。
#
# ついでに:
#   ノルム^2 / 個数 = MSE（平均二乗誤差）
#   その平方根      = RMSE（1個あたりの平均的なズレの感覚）
print("=== parts_01_norm_usage.png/左と中央: 10個のズレを1つの数字にまとめる ===")

# 乱数を固定すると、毎回同じノイズが生成されて結果を再現しやすい。
torch.manual_seed(42)  # 乱数を固定（毎回同じ結果にするため）

# x = [0, 1, ..., 9] の10個の入力データを作る。
x = torch.arange(10, dtype=torch.float32, device=device)

# 正解の関係は y = 2x + 1。
y_true = 2 * x + 1

# 予測A: 正解に小さいノイズを足した「まあまあ良い予測」
pred_a = y_true + 0.5 * torch.randn(10, device=device)  # 小さいノイズ
# 予測B: 正解に大きいノイズを足した「外れやすい予測」
pred_b = y_true + 2.0 * torch.randn(10, device=device)  # 大きいノイズ

# 誤差ベクトル（予測 - 正解）を作る。要素が10個 = データ点ごとのズレ。
err_a = pred_a - y_true  # ズレが10個入ったベクトル
err_b = pred_b - y_true

# 10個のズレを L2ノルムで1つの数字にまとめる。
# 値が大きいほど「全体としてよく外している」。
norm_a, norm_b = l2(err_a), l2(err_b)

# 各データ点の正解・予測・ズレを表形式で表示する。
print("   x   正解   予測A   予測B |  ズレA   ズレB")
for i in range(10):
    print(
        f"{x[i].item():4.0f} {y_true[i].item():6.1f} {pred_a[i].item():7.2f} "
        f"{pred_b[i].item():7.2f} | {err_a[i].item():6.2f} {err_b[i].item():6.2f}"
    )

# ノルム（全体のズレの大きさ）を比較する。
print(f"-> ズレ10個をまとめたノルム: A = {norm_a:.2f}, B = {norm_b:.2f}")

# RMSE = sqrt(mean((pred-true)^2)) = L2ノルム / sqrt(個数)
# 「1個あたり平均どれくらい外れたか」の感覚を出せる。
print(
    f"-> 1個あたりの平均的なズレ ノルム/sqrt(10)  RMSE: A = {norm_a / np.sqrt(10):.2f}, "
    f"B = {norm_b / np.sqrt(10):.2f}"
)
print("-> B の方がノルムが大きい = よく外すモデル、と数字で言える")
print()

# ============================================================
# 場面2: 10個の成分を持つベクトルのノルム
# ============================================================
# 成分が10個あっても、ノルムは「全体の大きさ」を1つの数字にする。
#   L1 = 成分の絶対値を全部足す        = 16.0
#   L2 = 二乗して足して平方根          = sqrt(40) = 6.32
#   L∞ = 一番大きい成分（絶対値）だけ  = 4.0
#
# この10個が「モデルの重み」だと考えると、
# ノルムは「重み全体がどれくらい大きいか」の要約になる。
# （重みが大きくなりすぎるのを抑える発想は、後の正則化につながる）
print("=== parts_01_norm_usage.png/右: 成分10個のベクトル ===")

# 10個の成分を持つベクトル（例: 10個の重みのイメージ）。
v10 = torch.tensor(
    [3.0, -1.0, 4.0, 0.5, -2.0, 1.0, 0.0, 2.5, -0.5, 1.5],
    device=device,
)

# L1ノルム: |3| + |-1| + ... のように絶対値を全部足す。
l1_10 = torch.linalg.vector_norm(v10, ord=1).item()
# L2ノルム: 2乗して足して平方根（直線距離の一般化）。
l2_10 = l2(v10)
# L∞ノルム: 絶対値が最大の成分（この例では 4.0）。
linf_10 = torch.linalg.vector_norm(v10, ord=float("inf")).item()

# CPUに戻してPythonのリストとして表示（見やすくするため）。
print(f"成分: {v10.cpu().tolist()}")
print(
    f"L1={l1_10:.1f} (絶対値の合計)  "
    f"L2={l2_10:.2f} (sqrt(40))  "
    f"L∞={linf_10:.1f} (最大の成分)"
)
print()

# ============================================================
# チャート1: 物差しの違い（場面0）
# ============================================================
# 左: ベクトル (3,4) を矢印で描き、L2長さが5になることを視覚化。
# 右: 「長さ=1」とみなされる点の集まり（単位球）がノルムごとに違う形になることを表示。
fig, axes = plt.subplots(1, 2, figsize=(11, 5))

# --- 左図: 2次元ベクトル (3,4) ---
ax = axes[0]
vx, vy = v.cpu().tolist()  # テンソルをPythonの数値にして描画に使う

# 原点(0,0)から(vx,vy)への矢印を描く。
ax.annotate(
    "",
    xy=(vx, vy),
    xytext=(0, 0),
    arrowprops=dict(arrowstyle="->", color="tab:blue", lw=2),
)
ax.text(vx + 0.15, vy + 0.15, "v=(3,4)", color="tab:blue", fontsize=11)

# 3-4-5 の直角三角形が見えるように補助線を引く。
ax.plot([0, 3, 3], [0, 0, 4], "--", color="gray", alpha=0.6)

# 表示範囲・見た目の設定。
ax.set_xlim(-0.5, 5.5)
ax.set_ylim(-0.5, 5.5)
ax.set_aspect("equal")  # xとyの縮尺を同じにして、歪みのない形で見る
ax.grid(True, alpha=0.3)
ax.set_title("Vector v=(3,4): L2 length = 5 (3-4-5 triangle)")

# --- 右図: L1/L2/L∞ の「単位球」（長さ1の境界線） ---
ax = axes[1]

# L2 = 1 は円になる（原点から距離1の点の集合）。
theta = np.linspace(0, 2 * np.pi, 200)
ax.plot(np.cos(theta), np.sin(theta), label="L2 = 1 (circle)")

# L1 = 1 はひし形（ダイヤ）になる。
# |x| + |y| = 1 を満たす点をつないでいる。
t = np.linspace(0, 1, 50)
ax.plot(
    np.concatenate([t, 1 - t, -t, t - 1]),
    np.concatenate([1 - t, -t, t - 1, t]),
    label="L1 = 1 (diamond)",
)

# L∞ = 1 は正方形になる。
# max(|x|, |y|) = 1 を満たす境界が四角形。
ax.plot([1, 1, -1, -1, 1], [1, -1, -1, 1, 1], label="Linf = 1 (square)")

ax.set_xlim(-1.3, 1.3)
ax.set_ylim(-1.3, 1.3)
ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.legend(fontsize=9)
ax.set_title("Unit balls: same 'length 1', different shapes")

# レイアウトを整えて画像保存。
fig.tight_layout()
fig.savefig("parts_01_norm.png", dpi=120)
print("Saved: parts_01_norm.png")

# ============================================================
# チャート2: 使いどころ（場面1・場面2）
# ============================================================
# 左: 10個のデータに対する正解と予測A／B（点の集まりで見る）
# 中: データごとのズレ10個（棒）と、それをまとめたノルム
# 右: 成分10個の棒グラフ。L∞は一番高い棒、L1は全部の合計
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

# 描画用にテンソルをNumPy配列へ変換（matplotlibはNumPy配列を扱いやすい）。
xs = x.cpu().numpy()
yt = y_true.cpu().numpy()
pa, pb = pred_a.cpu().numpy(), pred_b.cpu().numpy()
ea, eb = err_a.cpu().numpy(), err_b.cpu().numpy()

# --- 左図: 正解と予測の比較 ---
ax = axes[0]
ax.plot(xs, yt, "o-", color="tab:green", label="true y=2x+1")
ax.plot(xs, pa, "s--", color="tab:blue", label="pred A (small noise)")
ax.plot(xs, pb, "^--", color="tab:red", label="pred B (large noise)")
ax.legend(fontsize=8)
ax.grid(True, alpha=0.3)
ax.set_title("10 data points: true vs predictions")

# --- 中図: 各データ点の誤差（10本の棒） ---
# 棒1本 = 1データ点のズレ。棒が大きいほどその点で外れている。
# ノルムはこの10本のズレ全体を1つのスコアにまとめたもの。
ax = axes[1]
width = 0.4
ax.bar(xs - width / 2, ea, width, color="tab:blue", label=f"A errors (norm={norm_a:.2f})")
ax.bar(xs + width / 2, eb, width, color="tab:red", label=f"B errors (norm={norm_b:.2f})")
ax.axhline(0, color="black", lw=0.8)  # ゼロ線（ズレなしの基準）
ax.legend(fontsize=8)
ax.grid(True, axis="y", alpha=0.3)
ax.set_title("Each bar = one error; norm = total score")

# --- 右図: 10成分ベクトルの各成分の大きさ ---
# L1は絶対値の合計、L∞は最大成分（オレンジで強調）に対応する。
ax = axes[2]
vals = v10.cpu().numpy()
# 絶対値が L∞ と同じ成分をオレンジにして「最大成分」を見やすくする。
colors = ["tab:orange" if abs(val) == linf_10 else "tab:gray" for val in vals]
ax.bar(range(10), vals, color=colors)
ax.axhline(0, color="black", lw=0.8)
ax.grid(True, axis="y", alpha=0.3)
ax.set_title(
    f"10 components: L1={l1_10:.0f}, L2={l2_10:.2f}, Linf={linf_10:.0f} (orange)"
)

# レイアウトを整えて画像保存。
fig.tight_layout()
fig.savefig("parts_01_norm_usage.png", dpi=120)
print("Saved: parts_01_norm_usage.png")
