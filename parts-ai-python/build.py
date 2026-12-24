"""把 parts_ai.py 和你們訓練的 AI 包成 PartsAI.exe。請雙擊 build_exe.bat，不用直接執行這個檔案。"""
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(HERE, ".venv")
PROJECT = os.path.join(HERE, "my_project.zip")
WIN = sys.platform == "win32"
PY = os.path.join(VENV, "Scripts", "python.exe") if WIN else os.path.join(VENV, "bin", "python")
EXE = "PartsAI.exe" if WIN else "PartsAI"


for stream in (sys.stdout, sys.stderr):      # 英文版 Windows 印中文也不會中斷
    if stream and hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")


def stop(message):
    print("\n[沒有完成] " + message)
    sys.exit(1)


def run(args, message):
    if subprocess.run(args, cwd=HERE).returncode:
        stop(message)


def pack():
    """在 .venv 裡執行：把 my_project.zip 裡最好的一版 AI 存成 my_model.npz。"""
    import parts_ai
    try:
        model = parts_ai.read_project(PROJECT, parts_ai.Features(os.path.join(HERE, "mobilenet.npz")))
    except parts_ai.ProjectError as e:
        stop(str(e))
    os.makedirs(os.path.join(HERE, "build"), exist_ok=True)
    parts_ai.save_model(model, os.path.join(HERE, "build", "my_model.npz"))
    print("      認得：" + "、".join(parts_ai.PARTS.get(c, c) for c in model["classes"]))
    if model["total"]:
        print("      使用第 %d 版，測試照片答對 %d / %d 張" % (model["version"], model["right"], model["total"]))
    else:
        print("      使用第 %d 版（專題檔裡沒有測試照片）" % model["version"])


def main():
    print("=== 製作 PartsAI.exe ===\n")
    if sys.version_info < (3, 9):
        stop("Python 版本太舊，請安裝 3.9 以上的版本。")
    if not os.path.exists(PROJECT):
        others = [f for f in os.listdir(HERE) if f.lower().startswith("my_project") and f.lower().endswith(".zip")]
        if others:
            stop("找到的是「%s」，請把檔名改成 my_project.zip。" % others[0])
        if os.path.isdir(os.path.join(HERE, "my_project")):
            stop("請放 my_project.zip 原本的 zip 檔，不要放解壓縮後的資料夾。")
        stop("找不到 my_project.zip。請把它放進這個資料夾，再執行一次。")

    print("[1/4] 準備工具（第一次需要網路，約 1～3 分鐘）")
    if not os.path.exists(PY):
        run([sys.executable, "-m", "venv", VENV], "無法建立工作環境，請告訴老師。")
    run([PY, "-m", "pip", "install", "-q", "--disable-pip-version-check", "-r", "requirements.txt"],
        "工具下載失敗，請檢查網路，再執行一次。")

    print("[2/4] 讀取你們訓練的 AI")
    run([PY, os.path.join(HERE, "build.py"), "--pack"], "專題檔讀取失敗。")

    print("[3/4] 打包程式（約 1 分鐘）")
    add = lambda src: os.path.join(HERE, src) + os.pathsep + "."
    run([PY, "-m", "PyInstaller", "--noconfirm", "--clean", "--onefile", "--windowed", "--log-level", "ERROR",
         "--name", "PartsAI", "--specpath", "build", "--workpath", "build", "--distpath", os.path.join("build", "dist"),
         "--add-data", add("mobilenet.npz"), "--add-data", add(os.path.join("build", "my_model.npz")),
         "parts_ai.py"], "打包失敗。防毒軟體可能擋住了，請告訴老師。")

    print("[4/4] 放到這個資料夾")
    try:
        shutil.copyfile(os.path.join(HERE, "build", "dist", EXE), os.path.join(HERE, EXE))
    except OSError:
        stop("無法換掉舊的 %s。請先關掉正在執行的程式，再試一次。" % EXE)
    print("\n完成！雙擊 %s 就能使用。" % EXE)


if __name__ == "__main__":
    if "--pack" in sys.argv:
        pack()
    else:
        try:
            main()
        except KeyboardInterrupt:
            stop("已取消。")
