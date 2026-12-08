# Safehouse Colab Runtime (L4 / A100 3D Pipeline)

本存放區僅包含 **Safehouse** 專案所需之通用 Google Colab GPU 3D 管線腳本與中性基礎素體資產（不含任何 API Key、私密憑證或個人衣櫥資料）。

## 一鍵開啟 Google Colab（免手動上傳）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/chezcsie/safehouse-colab-runtime/blob/main/colab_pipeline/safehouse_colab_3d_pipeline.ipynb)

1. 點上方連結（或從 Android App「金鑰設定 → 開啟我的 Colab」）直接開啟 Notebook。
2. 點擊 Colab 上方 **「執行階段 → 全部執行（Ctrl+F9）」**。
3. **Cell 1** 會自動下載並同步所有 `colab_pipeline/` 腳本與 `blender_assets/` 素體至您的 Google Drive（`MyDrive/Safehouse_Colab/`、`MyDrive/Safehouse_Assets/`、`MyDrive/Safehouse_Queue/`），接著安裝 Headless Blender 4.5 與 Hunyuan3D-2mv / TRELLIS.2，並由 **Cell 4** 啟動 FastAPI ＋ `cloudflared` 安全通道。
4. 複製 **Cell 4** 印出的連線資訊區塊，回到 Android App 點 **「從剪貼簿一鍵解析填入」** 即可立即連線（Bearer Token 會自動保存在 `MyDrive/Safehouse_Colab/safehouse_token.txt`，重啟免重填）。

## 目錄結構

- `colab_pipeline/`：`safehouse_colab_3d_pipeline.ipynb`、`colab_server.py`、`batch_worker.py`、`generator_backends.py`、`idle_watchdog.py`、`requirements_colab.txt`
- `blender_assets/`：`avatar_base.blend`、`avatar_base.glb`、`auto_rig_garment.py`、`avatar_metrics.json`
