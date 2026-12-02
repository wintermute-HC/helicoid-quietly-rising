# 螺旋体　静かに立ち上がる / Helicoid, Quietly Rising

*English edition: https://github.com/wintermute-HC/helicoid-quietly-rising_en*

一行の言葉から、Claude が 5 段の石の「回転の並び」を構成し、模倣学習で育てた方策がロボットアームを動かして、円環の外から石を運び、円環の中に静かに積み上げる作品です。

1. **言葉** — 例:「静かに立ち上がる螺旋」
2. **構成** — Claude が各段の回転角を提案し、完成予想図を描いて自分で見て、修正を重ねて 5 段の構成を確定する
3. **組み上げ** — 学習した方策(生徒)が、シミュレーション上のロボット(Panda)で円環の外の石を一つずつ掴み、円環を越えて運び、構成どおりに積む
4. **映像** — 構成の過程と組み上げを撮影し、字幕・音楽と合わせて一本の映像にする

## 映像 / Film

- **Helicoid, Quietly Rising (2026)** — https://www.youtube.com/watch?v=MnFYD8VXgho (英語版 / English version, 3:14)

作者 / Author: Hiroshi Chitose (Sculptor and Landscape Architect), Interscale Inc.

## 構成

```
.
├── sim/        環境・知覚・制御
│   ├── tower_env.py      円環と台座のある積み石環境(robosuite / MuJoCo)
│   ├── ring_env.py       円環を越える運搬の環境
│   ├── twist_env.py      回転つき積み石の基本環境と幾何ユーティリティ
│   ├── geo.py            幾何計算
│   ├── perception.py     上方カメラ画像からの石・円環の検出
│   ├── expert.py         ピック&プレースのスクリプト制御(基礎)
│   ├── ring_expert.py    円環を越える運搬高さを持つスクリプト制御
│   ├── seeing_expert.py  知覚を使って石を探し積む制御(先生)
│   ├── tower_expert.py   塔の組み上げ制御と出来の判定
│   └── verify.py         構成案の高速検査(倒れにくさ・物理での自立確認)
├── learning/   模倣学習(行動クローン + DAgger)
│   ├── markov_teacher.py  状態だけから行動を決める先生
│   ├── learn_common.py    特徴量・小型方策(NumPy 推論)など共通部品
│   ├── test_markov.py     先生/生徒を切り替えて塔を組む実行器
│   ├── mk_worker.py       教材集め・評価を並列で回すワーカー
│   ├── train_bc.py        行動クローンの学習(PyTorch)
│   ├── dagger.py          DAgger の 1 ラウンド
│   ├── pipeline3.py       DAgger の教材集め(r0〜r5)と、方策 pol_r0〜pol_r4 の学習
│   ├── eval_r4.py         pol_r4 の評価
│   ├── r5.py              最終方策 pol_r5 の学習と評価
│   └── diag_1004.py       失敗場面の診断
├── compose/    構成AI
│   ├── composer.py   言葉 → Claude による構成と自己修正のループ
│   ├── perform.py    構成から撮影までの一括実行
│   ├── preview.py    完成予想図の描画
│   └── run02/        映像に使った構成記録(run02.json と各回の予想図 iter01〜05.png)
├── film/       撮影と映像
│   ├── film2.py             組み上げの撮影(先生/生徒を切替)
│   ├── build_seisho.py      字幕・構成記録・撮影素材から映像を組む
│   ├── build_v9.py          映像組み立て(10/5版、約3分47秒)
│   ├── build_v11.py         映像組み立て(10/9版、178.2秒。各稿1文・2〜4個目の石を2倍速)
│   ├── build_v12.py         最終版の映像組み立て(10/10版、175.2秒。build_v11 にコンセプト画面・第一〜第四稿の2×2を追加、周回を短縮)
│   ├── patch_v13.py         v13(10/11): v12 の周回場面の字幕だけを差し替える(長さ・音楽は v12 のまま)
│   ├── patch_v14.py         v14(10/19): 結びの著作権画面の文字を「All rights reserved.」に差し替える(他は v13 のまま)
│   ├── assemble_v15.py      v15(10/20、提出版): 講座配布のオープニング・エンドタイトル(各約3秒、同梱しない)を前後に付け、3分以内に収める
│   ├── helix_concept_video.py  映像用の「循環としての塔」の図(報告書の図4を表示寸法に合わせて描き直したもの)
│   ├── marks1009.py         2倍速区間(石の切り替わりの時点)を再シミュレーションで求める
│   ├── opening_type.py      冒頭の文字の打ち出し
│   ├── screens.json         字幕の文章
│   ├── bgm_synth_1005c.py   音楽の合成(10/5版)
│   ├── bgm_synth_1009.py    音楽の合成(10/9版、178.2秒の区間)
│   └── bgm_synth_1010.py    音楽の合成(最終版、175.2秒の区間に合わせたもの)
├── policy/pol_r5.npz   最終方策(生徒)
└── archive/    試作・旧版(参考として残しているもの。セットアップ用の setup_env.sh もここ)
```

各フォルダのスクリプトは、冒頭で `sim/ learning/ compose/ film/ archive/` を import パスに加えます(動作確認は構文チェックのみ)。

## 結果

- 最終方策 `policy/pol_r5.npz` は、先生の助けなし(生徒単独)で、学習に使っていない **未知の 44 場面のうち 43 場面で 5 段の塔を組み上げました**(`learning/r5.py` による評価)。


## 評価場面のseed一覧 / Evaluation seeds

最終方策 `pol_r5` の評価に使った44場面です（seed 70000〜71003）。どの場面も学習には使っていません。学習データのseedは 0〜51001 と 60000〜61003 で、重なりはありません。半数の場面は乱れありで、先生（制御器）は介入しません。結果は 43/44（乱れなし 21/22・乱れあり 22/22）でした。
The 44 scenes (seeds 70000–71003) used to evaluate the final policy `pol_r5`. None was used in training (training seeds: 0–51001 and 60000–61003). Half of the scenes are perturbed, and the teacher never intervenes. Result: 43/44 (clean 21/22, perturbed 22/22).

- 一つ前の方策 pol_r4 は、別の44場面（seed 60000〜61003）で 38/44 でした。その評価で集めた添削を学習に加えたものが pol_r5 です。
  The previous policy pol_r4 scored 38/44 on a separate set (seeds 60000–61003); its corrections were added to train pol_r5.
- いずれも同じ環境・課題での評価です（石5個、円環1基、同じカメラと物理条件）。
  All scenes share the same environment and task (5 stones, 1 ring, same camera and physics).

○ 成功 / success　× 失敗 / failure（1個目を掴む段階で停止 / stalled at the first grasp）　🎬 映像に使用 / used in the film

| | | | |
|---|---|---|---|
| 70000 ○ | 70001 ○ | 70002 × | 70003 ○ |
| 70100 ○ | 70101 ○ | 70102 ○ | 70103 ○ |
| 70200 ○ | 70201 ○ | 70202 ○ | 70203 ○ |
| 70300 ○ 🎬 | 70301 ○ | 70302 ○ | 70303 ○ |
| 70400 ○ | 70401 ○ | 70402 ○ | 70403 ○ |
| 70500 ○ | 70501 ○ | 70502 ○ | 70503 ○ |
| 70600 ○ | 70601 ○ | 70602 ○ | 70603 ○ |
| 70700 ○ | 70701 ○ | 70702 ○ | 70703 ○ |
| 70800 ○ | 70801 ○ | 70802 ○ | 70803 ○ |
| 70900 ○ | 70901 ○ | 70902 ○ | 70903 ○ |
| 71000 ○ | 71001 ○ | 71002 ○ | 71003 ○ |


## 再現手順

動作確認環境: **Google Colab(GPU: L4)**、**Python 3.10**、`mujoco==2.3.7`、`robosuite==1.4.1`、`numpy<2`。

```bash
# 1. 取得
git clone <this repository> /content/helicoid && cd /content/helicoid

# 2. Python 3.10 の仮想環境(/content/ev310)を作り、依存を入れる
#    (中身: numpy<2, mujoco==2.3.7, robosuite==1.4.1, pillow, scipy)
bash archive/setup_env.sh && tail -n 2 /content/setup_env.log

# 3. 成果の保存先(任意)。Google Drive に残す場合はマウントしたフォルダを指定
export HELICOID_DRIVE=/content/drive/MyDrive/<任意のフォルダ>   # 既定: ./drive_out
export MUJOCO_GL=egl

# 4. 模倣学習(作業領域は /content/mk7。train_bc.py は torch の入った python3 で実行される)
python3 learning/pipeline3.py      # DAgger の教材集め(r0〜r5)と、方策 pol_r0〜pol_r4 の学習
python3 learning/eval_r4.py        # pol_r4 の評価(この結果も r5 の教材になる。保存先は /content/mk7/eval_r4)
R5_CHECK_ONLY=1 python3 learning/r5.py   # 教材の確認だけ(学習しない)。2026-11-12 作成、下記「再現手順の修正」参照
python3 learning/r5.py             # 最終方策 pol_r5 の学習と未知場面での評価(eval_r4 を dagger_eval4 として読む)

# 5. 生徒単独での撮影(学習を省く場合は同梱の policy/pol_r5.npz を使う)
#    例の REL・SEED は映像に使った試行
#    構成記録の最終案(run02.json)は Claude が出力した整数の並び 0,22,23,22,23(累積90°)。
#    映像の撮影では、同じ累積90°を 22.5° ずつ等分して実行した
ACTOR=student POL=policy/pol_r5.npz REL=0,22.5,22.5,22.5,22.5 SEED=70300 OUT=out/film \
  /content/ev310/bin/python film/film2.py

# 6. 構成(Claude API を使う。ANTHROPIC_API_KEY を環境変数で与え、anthropic を pip で入れる)
/content/ev310/bin/python compose/perform.py --words "静かに立ち上がる螺旋" --out out/perf
#    注: perform.py の通し実行は旧版の撮影(archive/film.py、先生の制御)を使う。生徒による撮影は手順5

# 7. 映像の組み立て(ffmpeg、Noto Serif CJK・Lora・M PLUS 1 Code・JetBrains Mono の各書体が必要)
#    構成記録フォルダには、映像に使った構成記録 compose/run02 を使う
/content/ev310/bin/python film/marks1009.py    # 2倍速にする区間を求める(marks1009.json、歩数1,897の一致を確認)
mkdir -p figs
python3 film/helix_concept_video.py figs/helix_cycle_concept_video.png    # 映像用の塔の図
#    figs/ には河本英夫『現代思想』1993年9月号 p.46 の原図の写真 kawamoto1993_p46_fig_crop.png も置く(著作物のため同梱しない)
MARKS=marks1009.json HELICOID_FIG=figs /content/ev310/bin/python film/build_v12.py <撮影素材フォルダ> compose/run02 out/helicoid.mp4
python3 film/bgm_synth_1010.py    # 音楽(full.wav)の合成
#    screens.json は v13 の字幕に更新済みなので、build_v12.py で組み立てると v13 と同じ字幕になる。
#    公開した v13 は、v12 の映像に patch_v13.py で字幕を差し替えて作った:
#    python3 film/patch_v13.py <v12_noaudio.mp4> <撮影素材フォルダ>/orbit.mp4 <出力mp4>
#    提出した v14 は、v13 の結びの著作権画面の文字だけを patch_v14.py で差し替え、2560×1440 に拡大したもの:
#    python3 film/patch_v14.py <v13.mp4> <差し替えフレームの出力フォルダ> "<v13の著作権表示の文字列>"(出力されたフレームを開始番号から v13 に差し替える)
#    提出した v15 は、v14 の前後に講座配布の OP・ED を付けたもの(本編末尾の無地1.5秒を外し、各0.5秒のクロスフェードでつなぐ。全長178.65秒):
#    python3 film/assemble_v15.py <OP.mp4> <v14.mp4> <ED.mp4> <出力mp4>
```

注意:
- API キーなどの秘密情報はリポジトリに含めていません。Claude API を使う場合は `ANTHROPIC_API_KEY` を各自の環境変数で設定してください。
- 書体のパス(`/usr/share/fonts/...`、`/content/fonts_mono`)は Colab での配置を前提にしています。

### 再現手順の修正(修正の作成 2026-11-12、GitHub への反映 2026-12-02)

公開時(2026-10-05)に、実験時の処理が1つ抜けていたため補いました。提出期限後の修正のため、講座の最終課題の評価が終わったあと(2026-12-02)に反映しました。学習済み方策(`policy/pol_r5.npz`)、過去の結果(43/44 など)、評価条件(seed、乱れ、場面数)は変更していません。

- **抜けていた処理**: 実験時(2026-10-04)は、`r5.py` を起動するセルで、`eval_r4.py` の評価の記録 `/content/mk7/eval_r4` に `dagger_eval4` という別名(シンボリックリンク)を付けてから学習しました。`train_bc.py` は、フォルダ名に「dagger」を含む教材だけ失敗回も使うため、この別名が必要です。公開した `r5.py` にはこの処理がなく、手順どおりに実行すると `dagger_eval4` が見つからず、追加教材なしで学習していました(`train_bc.py` は無いフォルダを知らせずに飛ばします)。
- **今回の修正**(`learning/r5.py`、`learning/train_bc.py`)
  - `r5.py` が学習の前に `dagger_eval4 → eval_r4` の別名を作ります。既に別名がある場合は、正しい保存先を指しているかを確かめます。実体のフォルダがある場合は、`eval_r4` と中身が同じかを確かめます。
  - 教材が欠けていれば、何が無く、どのスクリプトで作るかを表示して、学習の前に停止します。
  - `R5_CHECK_ONLY=1` を付けると、教材の確認だけを行い、学習はしません。`train_bc.py` には、読み込みだけを確かめる `CHECK_ONLY=1` を加えました(通常の学習の動作は変わりません)。
- **教材の本数について**: 本数は並列数 NW(= CPU数 − 1)で決まり、r0 が 4×NW、r1〜r5 が各 2×NW、評価が 4×NW、計 18×NW 本です。実験時は NW = 11 で、**計 198 本**(r0 44、r1〜r5 各22、dagger_eval4 44)でした。198 本は、この当時の構成(評価 44 場面)に対応する値です。CPU数が異なる環境では本数も変わり、`r5.py` はその環境の構成で揃っているかを確かめます。
- **照合値**: 実験時の学習記録(`train_r5.log`)は `episodes 198 / used(ok) 198`、学習に回ったサンプル 294,153 件です。これは当時の保存データに対する照合値です。教材を作り直した場合に同じ値になるかは確認していません。


## 権利表示

- **コード(`*.py`・`*.sh` ほか)と学習済みの方策(`policy/`)**: Copyright (c) 2026 Hiroshi Chitose + Interscale Inc. 非営利の学術研究・教育に限り、大学・研究機関などに所属する学術関係者に、利用・複製・改変・配布を認めます(`LICENSE` を参照)。商用利用、その他の利用には書面による許諾が必要です。
- **映像・画像・字幕の文章(`film/screens.json` ほか)・音楽・構成記録(`compose/run02/`)**: © 2026 Hiroshi Chitose + Interscale Inc. All rights reserved. 複製・配布を認めません。
- 映像に引用・掲出したルーマンの言葉(英訳 J. Bednarz, Jr.)と河本英夫の図の権利は、各権利者にあります。
- 2026年12月2日より前に取得されたこのリポジトリの写しは、MIT License のままです。

---

## Summary (English)

*Helicoid, Quietly Rising* turns a single line of words into a sculpture. Claude composes the rotations of a five-stone tower, checking its own rendered previews and revising them; a policy trained by imitation learning (behavior cloning + DAgger) then drives a simulated Panda arm to carry each stone from outside a ring and stack it inside. Acting alone, the final student policy (`policy/pol_r5.npz`) completed the tower in 43 of 44 unseen scenes. Developed and run on Google Colab (L4) with Python 3.10, mujoco 2.3.7, robosuite 1.4.1 and numpy<2. Film: https://www.youtube.com/watch?v=MnFYD8VXgho. The code and trained policies are licensed only to academic users for non-commercial research and teaching (see `LICENSE`); the film, images, subtitle text, music and composition record (compose/run02/) are © 2026 Hiroshi Chitose + Interscale Inc. All rights reserved.
