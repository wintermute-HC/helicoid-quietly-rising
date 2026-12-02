import os, subprocess, glob, json, shutil, datetime, numpy as np
from zoneinfo import ZoneInfo
W, M, PY = os.path.dirname(os.path.abspath(__file__)), "/content/mk7", "/content/ev310/bin/python"; DRV = os.path.join(os.environ.get("HELICOID_DRIVE", "drive_out"), "bc_v7")  # W=このフォルダ(learning/), DRV=成果の保存先(環境変数 HELICOID_DRIVE)
NW = max(1, (os.cpu_count() or 2) - 1); ts = lambda: datetime.datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%H:%M:%S")
dirs = [f"{M}/dagger_r{i}" for i in range(6)] + [f"{M}/dagger_eval4"]

# ---- 2026-11-12 追加: 公開時に抜けていた処理の補完と、学習前の教材の確認 ----
# 実験時(2026-10-04)は、r5 の起動セルで eval_r4(pol_r4 の評価の記録)に dagger_eval4 という別名(シンボリックリンク)を付けてから学習した。
# train_bc.py は、フォルダ名に「dagger」を含む教材だけ失敗回も使うため、この別名が要る。公開時にこの1行が抜けていたので、ここで補う。
# また train_bc.py は、無いフォルダを黙って飛ばすため、教材が欠けていれば学習の前に止める。
def stop(msg):
    print(f"[{ts()}] 停止: {msg}", flush=True); print("R5_DONE", flush=True); raise SystemExit(1)
def ep_names(d): return sorted(os.path.basename(f) for f in glob.glob(f"{d}/ep*.npz"))
def prepare_eval_alias():
    src, dst = f"{M}/eval_r4", f"{M}/dagger_eval4"
    if os.path.islink(dst):
        if not os.path.exists(dst): stop(f"{dst} は別名ですが、指す先 {os.readlink(dst)} がありません。先に learning/eval_r4.py を実行してください。")
        if os.path.realpath(dst) != os.path.realpath(src):
            stop(f"{dst} は {os.readlink(dst)} を指しています。正しい保存先は {src} です。別名を消してから再実行してください。")
        print(f"[{ts()}] 確認: {dst} → {src}(既存の別名は正しい保存先を指しています)", flush=True)
    elif os.path.isdir(dst):                                     # 別名ではなく実体のフォルダ(保存データから復元した場合など)
        if os.path.isdir(src):
            a, b = ep_names(src), ep_names(dst)
            if a != b or any(open(f"{src}/{n}", "rb").read() != open(f"{dst}/{n}", "rb").read() for n in a):
                stop(f"{dst} の中身が {src} と一致しません。どちらが正しい評価の記録かを確かめてください。")
            print(f"[{ts()}] 確認: {dst} は実体のフォルダで、{src} と同じ中身です", flush=True)
        else: print(f"[{ts()}] 注意: {dst} は実体のフォルダです({src} が無いため照合はしていません)", flush=True)
    elif os.path.exists(dst): stop(f"{dst} がフォルダではありません。消してから再実行してください。")
    else:
        if not ep_names(src): stop(f"{src} に評価の記録(ep*.npz)がありません。先に learning/eval_r4.py を実行してください。")
        os.symlink(src, dst); print(f"[{ts()}] 別名を作成: {dst} → {src}(実験時と同じ処理)", flush=True)
def check_materials():
    cnt = {os.path.basename(d): len(ep_names(d)) for d in dirs}
    print(f"[{ts()}] 教材の本数: {cnt} 計 {sum(cnt.values())}", flush=True)
    miss = [k for k, v in cnt.items() if v == 0]
    if miss: stop(f"教材がありません: {miss}。dagger_r0〜r5 は learning/pipeline3.py、dagger_eval4(= eval_r4)は learning/eval_r4.py が作ります。")
    # 本数は並列数 NW(= CPU数 − 1)で決まる: r0 = 4×NW、r1〜r5 = 各 2×NW、評価 = 4×NW、計 18×NW。
    # 実験時(2026-10-04)は NW = 11 で、計 198 本。CPU数が違う環境では、この合計も変わる。
    n = cnt["dagger_r0"] // 4
    want = {"dagger_r0": 4*n, **{f"dagger_r{i}": 2*n for i in range(1, 6)}, "dagger_eval4": 4*n}
    bad = {k: (cnt[k], want[k]) for k in want if cnt[k] != want[k]}
    if cnt["dagger_r0"] % 4 or bad: stop(f"教材の本数が揃っていません(実数, 期待値): {bad or cnt}。途中で止まった回がある可能性があります。")
    print(f"[{ts()}] 教材の構成: 並列 {n} 相当、計 {18*n} 本" + ("(実験時と同じ構成)" if n == 11 else f"(実験時は並列 11 で 198 本。この環境とは本数が異なる)"), flush=True)
    t = subprocess.run(["python3", "train_bc.py", ",".join(dirs), "/dev/null", "40"], cwd=W, capture_output=True, text=True, env={**os.environ, "CHECK_ONLY": "1"})
    L = t.stdout.splitlines(); ep = next((l for l in L if l.startswith("episodes")), ""); ck = next((l for l in L if l.startswith("check")), "")
    if t.returncode or not ep or not ck: stop(f"教材の読み込みの確認に失敗しました: {(t.stderr or t.stdout)[-500:]}")
    total, used = map(int, ep.replace("episodes", "").replace("used(ok)", "").split("/"))
    fail_eval = sum(1 for f in glob.glob(f"{M}/dagger_eval4/ep*.npz") if not bool(np.load(f)["ok"]))
    print(f"[{ts()}] 読み込みの確認: {ep} / 学習に回るサンプル {ck.split()[2]} / うち失敗回 {ck.split()[4]}(評価の失敗回 {fail_eval} を含む)", flush=True)
    if total != sum(cnt.values()) or used != total: stop(f"読み込んだ本数が合いません(episodes {total}, used {used}, 教材 {sum(cnt.values())})。失敗回が除かれている可能性があります。")
prepare_eval_alias(); check_materials()
if os.environ.get("R5_CHECK_ONLY") == "1": print(f"[{ts()}] 確認のみで終了(学習はしていません)", flush=True); print("R5_DONE", flush=True); raise SystemExit(0)
# ---- ここまで ----
print(f"[{ts()}] 学習 pol_r5 開始", flush=True)
t = subprocess.run(["python3", "train_bc.py", ",".join(dirs), f"{M}/pol_r5.npz", "40"], cwd=W, capture_output=True, text=True)
open(f"{M}/train_r5.log", "w").write(t.stdout + t.stderr)
print(f"[{ts()}] 学習 pol_r5: {[l for l in t.stdout.splitlines() if l.startswith('{')][-1:]} rc={t.returncode}", flush=True)
if t.returncode: print(t.stderr[-800:], flush=True); print("R5_DONE", flush=True); raise SystemExit
shutil.copy(f"{M}/pol_r5.npz", DRV); shutil.copy(f"{M}/train_r5.log", DRV)
out = f"{M}/eval_r5"; print(f"[{ts()}] 評価開始 pol_r5 回数 {NW*4}", flush=True)
procs = [subprocess.Popen([PY, "-u", "mk_worker.py", f"{M}/pol_r5.npz", "0.0", "0.05", out,
         ",".join(str(70000 + 100*w + i) for i in range(4))], cwd=W, stdout=open(f"{M}/ev5_w{w}.log", "w"), stderr=subprocess.STDOUT) for w in range(NW)]
for p in procs: p.wait()
E = {int(f[-9:-4]): bool(np.load(f)["ok"]) for f in sorted(glob.glob(f"{out}/ep*.npz"))}
c = [v for s, v in E.items() if s % 2 == 0]; n = [v for s, v in E.items() if s % 2 == 1]
S = dict(policy="pol_r5", total=f"{sum(E.values())}/{len(E)}", clean=f"{sum(c)}/{len(c)}", noisy=f"{sum(n)}/{len(n)}")
json.dump(S, open(f"{M}/eval_r5_summary.json", "w"), ensure_ascii=False); shutil.copy(f"{M}/eval_r5_summary.json", DRV)
for f in glob.glob(f"{M}/ev5_w*.log"): shutil.copy(f, DRV)
print(f"[{ts()}] 評価完了 {S}", flush=True); print("R5_DONE", flush=True)
