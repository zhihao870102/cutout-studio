# 去背修圖

去背、圖片美化、人像美容，還能疊圖層。圖片只在你的瀏覽器裡處理，不會上傳。

使用網址：https://zhihao870102.github.io/cutout-studio/

- 去背：點一下或拉框選取主體、全圖自動去背、筆刷修邊、底色、外框、陰影
- 圖片美化：一鍵美化、調色與風格（含只打在主角身上的閃光）、裁切拉正、消除、馬賽克、塗鴉、背景虛化、暗角、邊框
- 人像美容：磨皮、美白（可選擇手也一起調）、黑眼圈、亮眼、大眼、瘦臉、彩妝、去瑕疵、手動推臉；合照漏掉的臉可以自己點出來
- 圖層：電腦固定在右下角，手機按下方的「圖層」；點哪一層就編輯哪一層，可顯示、隱藏、排序
- 可在電腦、iPad、手機的瀏覽器使用；第一次會下載約 40～80 MB 的辨識模型

更新日期：2026-12-29

## 使用的開放原始碼

| 項目 | 授權 |
|---|---|
| ISNet general-use（DIS），已量化為 int8 | Apache-2.0 |
| MobileSAM，已量化為 int8 並多輸出候選遮罩 | Apache-2.0 |
| MediaPipe Face Detection／Face Mesh、Palm Detection／Hand Landmark，已轉成 ONNX | Apache-2.0 |
| MI-GAN（Picsart AI Research），已壓縮權重 | MIT |
| YOLOX-Nano（Megvii） | Apache-2.0 |
| ONNX Runtime Web | MIT |
| JSZip | MIT |
| Lucide 圖示 | ISC |

授權全文在 `licenses/`。範例「豆芽小鬼」為本專案自行繪製。
