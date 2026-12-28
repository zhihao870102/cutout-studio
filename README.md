# 去背工作台

點一下就去背，換底色、加陰影、疊圖層。圖片只在你的瀏覽器裡處理，不會上傳。

使用網址：https://zhihao870102.github.io/cutout-studio/

- 點一下或拉框選取主體、全圖自動去背、筆刷修邊
- 底色、外框、陰影、輸出尺寸、批次下載
- 圖層：把去背圖、背景照片和文字疊成一張
- 可在電腦、iPad、手機的瀏覽器使用；第一次會下載約 40～80 MB 的辨識模型

目前版本：v6（2026-12-28）

## 使用的開放原始碼

| 項目 | 授權 |
|---|---|
| ISNet general-use（DIS），已量化為 int8 | Apache-2.0 |
| MobileSAM，已量化為 int8 並多輸出候選遮罩 | Apache-2.0 |
| ONNX Runtime Web | MIT |
| JSZip | MIT |
| Lucide 圖示 | ISC |

授權全文在 `licenses/`。範例「咖啡」為 CC0 照片，「豆芽小鬼」為本專案自行繪製。
