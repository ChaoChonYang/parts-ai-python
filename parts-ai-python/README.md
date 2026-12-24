# AI 零件辨識員（parts-ai-python）

把你們在「AI 辨識員製作所」訓練的 AI，做成一個 Windows 程式 **PartsAI.exe**。選一張照片，它就告訴你是哪一種電子零件。

不用寫程式，但電腦要先裝好 Python。

## 做法

1. 按這個網頁上方的綠色 **Code** 按鈕，選 **Download ZIP**。
2. 在下載的 zip 檔按右鍵，選「解壓縮全部」。
3. 把平台下載的 **my_project.zip** 放進資料夾，和 `build_exe.bat` 放在一起。**這個 zip 不要解壓縮。**
4. 雙擊 **build_exe.bat**。第一次需要網路，大約等 3～5 分鐘。
5. 看到「完成！」之後，資料夾裡會多一個 **PartsAI.exe**。雙擊它，按「選一張照片」。

PartsAI.exe 可以單獨複製到別台 Windows 電腦，那台電腦不用裝 Python。

想改進 AI？回平台補拍照片、再訓練、再按「儲存專題檔」，用新的 my_project.zip 換掉舊的，再雙擊一次 build_exe.bat。

## 遇到問題

| 看到什麼 | 怎麼做 |
|---|---|
| Python was not found | 到 [python.org](https://www.python.org/downloads/) 安裝 Python 3，安裝時勾選「Add python.exe to PATH」 |
| 找不到 my_project.zip | 檔名要剛好是 `my_project.zip`，不能是 `my_project (1).zip` |
| 還沒有訓練好的 AI | 先在平台按「開始訓練」，再按「儲存專題檔」 |
| 工具下載失敗 | 檢查網路，再雙擊一次 |
| Windows 已保護您的電腦 | 這是你們自己做的程式。按「其他資訊」，再按「仍要執行」 |
| 換不掉舊的 PartsAI.exe | 先關掉正在執行的 PartsAI，再做一次 |

## 給老師

- `sample/my_project.zip` 是範例專題檔（電阻、電解電容、IC 晶片）。想先試做，把它複製到 `build_exe.bat` 旁邊。
- 專題檔裡有好幾版 AI 時，會用測試照片重考一次，選答對率最高的一版放進程式。
- 不打包也能執行：`pip install -r requirements.txt`，再執行 `python parts_ai.py`。
- 需要 Python 3.9 以上。

| 檔案 | 內容 |
|---|---|
| `build_exe.bat` | 學生雙擊這個 |
| `build.py` | 準備工具、讀專題檔、打包 |
| `parts_ai.py` | 辨識程式和視窗 |
| `mobilenet.npz` | 把照片變成特徵的模型，和平台網頁用的相同 |

照片特徵使用 MobileNet v1（Google，Apache License 2.0）。
