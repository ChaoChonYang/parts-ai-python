"""AI 零件辨識員

用「AI 辨識員製作所」訓練好的 AI 來辨識照片。

  python parts_ai.py             開啟視窗
  python parts_ai.py 照片.jpg    直接在文字畫面看結果
"""
import base64
import io
import json
import os
import sys
import zipfile

import numpy as np
from PIL import Image, ImageOps

PARTS = {
    "resistor": "電阻", "diode": "二極體", "led": "LED",
    "capacitor": "電解電容", "transistor": "電晶體", "ic": "IC 晶片",
}
SIZE = 224          # AI 看到的照片大小
NOT_SURE = 0.6      # 最高百分比低於這個數字，就提醒「沒什麼把握」


class ProjectError(Exception):
    """專題檔有問題，訊息會直接給學生看。"""


def app_file(name):
    """打包成 exe 之後，檔案會解開在 sys._MEIPASS。"""
    return os.path.join(getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__))), name)


# ---------- 第一步：把照片變成 768 個特徵（MobileNet，和網頁版相同） ----------
class Features:
    def __init__(self, path):
        d = np.load(path)
        self.layers = []
        for i, (k, stride, depthwise) in enumerate(d["layers"]):
            w = d["w%d" % i].astype(np.float32) * d["s%d" % i]
            self.layers.append((w, d["b%d" % i], int(k), int(stride), bool(depthwise)))

    @staticmethod
    def _conv(x, w, b, k, stride, depthwise):
        if k == 1:
            y = x @ w[0, 0]
        else:
            h = x.shape[0]
            out = -(-h // stride)
            total = max((out - 1) * stride + k - h, 0)
            x = np.pad(x, ((total // 2, total - total // 2),) * 2 + ((0, 0),))
            y = 0
            for r in range(k):
                for c in range(k):
                    part = x[r:r + (out - 1) * stride + 1:stride, c:c + (out - 1) * stride + 1:stride]
                    y = y + (part * w[r, c, 0] if depthwise else part @ w[r, c])
        return np.clip(y + b, 0, 6)

    def __call__(self, image):
        x = np.asarray(image, np.float32) / 127.5 - 1
        pools = []
        for i, layer in enumerate(self.layers):
            x = self._conv(x, *layer)
            if i in (len(self.layers) - 5, len(self.layers) - 1):
                pools.append(np.concatenate([x.mean((0, 1)), x.max((0, 1))]))
        return np.concatenate([pools[1], pools[0]])


def prepare(image):
    """轉正、裁成正方形、縮成 224x224。"""
    image = ImageOps.exif_transpose(image).convert("RGB")
    side = min(image.size)
    left, top = (image.width - side) // 2, (image.height - side) // 2
    image = image.crop((left, top, left + side, top + side))
    if side > 320:
        image = image.resize((320, 320), Image.LANCZOS)
    return image.resize((SIZE, SIZE), Image.HAMMING)


# ---------- 第二步：用你們訓練的 AI 判斷是哪一種零件 ----------
def predict(model, feature):
    z = (feature - model["mu"]) / model["sd"]
    s = model["w"] @ z + model["b"]
    p = np.exp(s - s.max())
    return p / p.sum()


# ---------- 讀取 my_project.zip ----------
def _floats(text):
    return np.frombuffer(base64.b64decode(text), "<f4").copy()


def read_project(path, features):
    """讀出專題檔裡每一版 AI，用測試照片考一次，選分數最高的一版。"""
    try:
        with zipfile.ZipFile(path) as z:
            names = {n.replace("\\", "/"): n for n in z.namelist()}
            inner = next((n for n in names if n.split("/")[-1] == "project.json"), None)
            if inner is None:
                raise ProjectError("這個 zip 裡沒有 project.json。請用平台「儲存專題檔」下載的 my_project.zip。")
            root = inner[:-len("project.json")]
            data = json.loads(z.read(names[inner]).decode("utf-8"))
            if data.get("app") != "parts-ai":
                raise ProjectError("這不是「AI 辨識員製作所」的專題檔。")
            if not data.get("models"):
                raise ProjectError("專題檔裡還沒有訓練好的 AI。請先在平台按「開始訓練」，再按一次「儲存專題檔」。")
            tests = []
            for ph in data.get("photos", []):
                if ph.get("set") == "test" and root + ph["file"] in names:
                    image = Image.open(io.BytesIO(z.read(names[root + ph["file"]])))
                    tests.append((ph["part"], features(prepare(image))))
    except (zipfile.BadZipFile, UnicodeDecodeError, json.JSONDecodeError, KeyError, OSError) as e:
        raise ProjectError("my_project.zip 打不開，檔案可能壞了。請回平台重新按「儲存專題檔」。") from e

    best = None
    for i, m in enumerate(data["models"], 1):
        k = len(m["classes"])
        model = {"classes": list(m["classes"]), "mu": _floats(m["mu"]), "sd": _floats(m["sd"]),
                 "w": _floats(m["w"]).reshape(k, -1), "b": _floats(m["b"]), "version": i}
        known = [(p, f) for p, f in tests if p in model["classes"]]
        model["total"] = len(known)
        model["right"] = sum(model["classes"][int(np.argmax(predict(model, f)))] == p for p, f in known)
        score = model["right"] / model["total"] if known else 0
        if best is None or score >= best[0]:        # 同分時選比較新的一版
            best = (score, model)
    model = best[1]
    model["title"] = (data.get("text") or {}).get("title", "").strip()
    model["team"] = (data.get("text") or {}).get("team", "").strip()
    return model


def save_model(model, path):
    info = {k: model[k] for k in ("classes", "version", "total", "right", "title", "team")}
    np.savez(path, info=json.dumps(info), **{k: model[k] for k in ("mu", "sd", "w", "b")})


def load_model(features):
    """exe 裡面裝的是 my_model.npz；直接執行 .py 時讀旁邊的 my_project.zip。"""
    packed = app_file("my_model.npz")
    if getattr(sys, "frozen", False) and os.path.exists(packed):
        d = np.load(packed)
        return dict(json.loads(str(d["info"])), **{k: d[k] for k in ("mu", "sd", "w", "b")})
    project = app_file("my_project.zip")
    if not os.path.exists(project):
        raise ProjectError("找不到 my_project.zip。請把它放進 parts-ai-python 資料夾。")
    return read_project(project, features)


def open_photo(path):
    try:
        image = Image.open(path)
        image.load()
        return image
    except Exception as e:
        raise ProjectError("這張照片打不開。請選 JPG 或 PNG 檔。") from e


# ---------- 視窗 ----------
INK, MUTE, KEY, PAPER, LINE = "#20242b", "#5d636d", "#c2410c", "#f5f4ef", "#d9d7cf"


def run_window():
    import tkinter as tk
    from tkinter import filedialog, messagebox
    from PIL import ImageTk

    if sys.platform == "win32":     # 高解析度螢幕才不會模糊
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    root.withdraw()
    try:
        features = Features(app_file("mobilenet.npz"))
        model = load_model(features)
    except ProjectError as e:
        messagebox.showerror("AI 零件辨識員", str(e))
        return
    k = max(root.winfo_fpixels("1i") / 96, 1)
    px = lambda n: int(n * k)
    family = "Microsoft JhengHei UI" if sys.platform == "win32" else "Noto Sans CJK TC"
    font = lambda size, bold=False: (family, -px(size), "bold" if bold else "normal")

    root.title(model["title"] or "AI 零件辨識員")
    root.configure(bg=PAPER)
    root.resizable(False, False)
    head = tk.Frame(root, bg=INK)
    head.pack(fill="x")
    tk.Label(head, text=model["title"] or "AI 零件辨識員", font=font(26, True), fg="white", bg=INK).pack(
        anchor="w", padx=px(24), pady=(px(16), 0))
    sub = "認得：" + "、".join(PARTS.get(c, c) for c in model["classes"])
    if model["total"]:
        sub += "　　測試照片答對 %d / %d 張" % (model["right"], model["total"])
    if model["team"]:
        sub = model["team"] + "　　" + sub
    tk.Label(head, text=sub, font=font(15), fg="#d8dbe0", bg=INK).pack(anchor="w", padx=px(24), pady=(px(2), px(16)))

    body = tk.Frame(root, bg=PAPER)
    body.pack(padx=px(24), pady=px(20))
    side = px(360)
    photo = tk.Canvas(body, width=side, height=side, bg="white", highlightthickness=1, highlightbackground=LINE)
    photo.grid(row=0, column=0, rowspan=2)
    photo.create_text(side // 2, side // 2, text="按「選一張照片」開始", font=font(18), fill=MUTE)

    right = tk.Frame(body, bg=PAPER)
    right.grid(row=0, column=1, sticky="n", padx=(px(28), 0))
    answer = tk.Label(right, text="這是什麼零件？", font=font(34, True), fg=INK, bg=PAPER, anchor="w")
    answer.pack(anchor="w")
    hint = tk.Label(right, text=" ", font=font(16), fg=MUTE, bg=PAPER, anchor="w")
    hint.pack(anchor="w", pady=(px(2), px(12)))
    bar_w, bar_h = px(250), px(24)
    rows = []
    for c in model["classes"]:
        row = tk.Frame(right, bg=PAPER)
        row.pack(anchor="w", pady=px(5))
        tk.Label(row, text=PARTS.get(c, c), font=font(16, True), fg=INK, bg=PAPER, width=8, anchor="w").pack(side="left")
        cv = tk.Canvas(row, width=bar_w, height=bar_h, bg="#e8e6de", highlightthickness=0)
        cv.pack(side="left")
        num = tk.Label(row, text="", font=font(16, True), fg=INK, bg=PAPER, width=5, anchor="e")
        num.pack(side="left")
        rows.append((cv, num))

    def show(path):
        try:
            image = open_photo(path)
            small = prepare(image)
        except ProjectError as e:
            messagebox.showwarning("AI 零件辨識員", str(e))
            return
        p = predict(model, features(small))
        best = int(np.argmax(p))
        shown = ImageOps.fit(ImageOps.exif_transpose(image).convert("RGB"), (side, side))
        photo.image = ImageTk.PhotoImage(shown)
        photo.delete("all")
        photo.create_image(1, 1, image=photo.image, anchor="nw")
        answer.config(text=PARTS.get(model["classes"][best], model["classes"][best]), fg=KEY)
        hint.config(text="AI 沒什麼把握，換個角度再試一張" if p[best] < NOT_SURE else "AI 有 %.0f%% 的把握" % (p[best] * 100))
        for i, (cv, num) in enumerate(rows):
            cv.delete("all")
            cv.create_rectangle(0, 0, max(int(bar_w * p[i]), 2), bar_h, fill=KEY if i == best else "#a9adb5", width=0)
            num.config(text="%.0f%%" % (p[i] * 100))

    def choose():
        path = filedialog.askopenfilename(
            parent=root, title="選一張照片",
            filetypes=[("照片", "*.jpg *.jpeg *.png *.bmp *.webp"), ("所有檔案", "*.*")])
        if path:
            show(path)

    btn = tk.Button(body, text="選一張照片", command=choose, font=font(20, True), fg="white", bg=KEY,
                    activebackground="#9a3412", activeforeground="white", relief="flat", cursor="hand2",
                    padx=px(24), pady=px(8))
    btn.grid(row=1, column=1, sticky="sw", padx=(px(28), 0), pady=(px(16), 0))
    btn.focus_set()
    root.bind("<Return>", lambda e: choose())
    tk.Label(root, text="AI 只認得學過的零件，其他東西它也會硬猜一個。", font=font(14), fg=MUTE, bg=PAPER).pack(
        anchor="w", padx=px(24), pady=(0, px(14)))
    root.update_idletasks()
    root.geometry("+%d+%d" % ((root.winfo_screenwidth() - root.winfo_reqwidth()) // 2,
                              max((root.winfo_screenheight() - root.winfo_reqheight()) // 3, 0)))
    root.deiconify()
    root.show_photo = show          # 給自動測試用
    return root


def run_text(paths):
    features = Features(app_file("mobilenet.npz"))
    model = load_model(features)
    for path in paths:
        p = predict(model, features(prepare(open_photo(path))))
        order = np.argsort(-p)
        print(os.path.basename(path), "→", "　".join(
            "%s %.0f%%" % (PARTS.get(model["classes"][i], model["classes"][i]), p[i] * 100) for i in order))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            run_text(sys.argv[1:])
        except ProjectError as e:
            sys.exit(str(e))
    else:
        window = run_window()
        if window:
            window.mainloop()
