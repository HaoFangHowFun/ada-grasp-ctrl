# Palm187 — Five-Controller Benchmark Comparison

[Notion 報告](https://app.notion.com/p/44516bd81dea8109a56bfbe715f2ca69)
與本機 `output/five_benchmark_01/analysis/report.md` 為本輪結果。
在 palm187_benchmark 工作樹根目錄使用下列命令。僅限 MuJoCo。

## 資料來源

1. P 與 P2 採相鄰工作樹 palm187_fb63f81 內 palm187_position_speed 的 P100x3 與 P200x3。
2. C1 採 palm187_matched 的 CG19。C 把相同 CG19 實例套用既有 3× 時鐘，
   使用原握力斜坡及 44 步等待上限，保留 CG19 手臂與起抬流程。
   不沿用最低力搜尋的 0.6 內部摩擦或其手臂替換。C 與 C1 皆為 0.3。
3. A 使用 palm187_closing_speed 的 C，內部摩擦 0.6。
4. F 依 palm187_rotation_ablation 工作樹的 palm187_hold200_01/verified.json。
   未離桌的 15 組只有共同前段。trials.csv 的實體檔指紋會與 A 重複，請以 group、pair 作複合鍵。
5. 本機資料與專案 Python 環境依賴相鄰的 preflight_635096c 和 ada-grasp-ctrl。
   原始檔請見 trials.csv 和 cg1.csv 的 path、fp、initial、done 欄，分析腳本不寫入歷史工作樹。

## 執行與核對

- `bash script/palm187/benchmark/start.sh` 使用 tmux 工作階段 palm187_five。
  只跑尚未完成的 CG19x3，四筆 smoke 通過後自動續跑，已完成檔核對後略過。
  已全部完成時無須啟動。原始 runner 與啟動命令保存在 output/five_benchmark_01/source。
  交付版補上錯誤日誌所需的 json 匯入，續跑時核對原始版本、執行函式語法樹和固定試驗矩陣。
- `bash script/palm187/benchmark/run.sh check_resume` 只讀驗證完整工作清單及標記。
- `bash script/palm187/benchmark/verify.sh` 在獨立暫存資料夾從原始紀錄重建分析，
  比對所有 CSV、PNG 和報告文字。無模擬步進。輸出資料夾為首行印出的路徑。
- 一般分析用 `bash script/palm187/benchmark/run.sh 名稱`，順序為 extract、stats、extra、
  package、graphs、report。report.md.in 是報告範本，內文結論及樣本數對應本輪固定資料。
  Data.zip 含 16 份 CSV 及 12 份 SVG。PDF 與 300 dpi PNG 另存。

## 欄位

- summary 的 valid 按可觀測資料計算，common 固定為五組共同成功，shallow 再排除五組任一深穿透。
  cg_speed 是獨立兩組對照。paired_deltas 內各欄位皆為右減左，n 只計雙方都可觀測的配對。
- total 包含 Pregrasp，carry 為 Lift 與 Hold，end 代表最後最多 125 個物理幀。
  fn 和 ft 是各接觸法向和切向大小之和。峰值與時間 P95 先逐條計算。
- lift 或 air 接 L/H 代表各參考基準下的 Lift、Hold 末段。完整階段與 observed 中止窗分開。
  第一幀、確認時間、接觸等待與實際觀測秒數見 observed_windows.csv。
  pre 是起抬前最大擾動，pre_observed 包括無法起抬者到其終止為止。
  pre_digits 是起抬前受力手指數，gate_fingers 為 CG19 原生檢查時全指接觸旗標。
- solve_times 依每次非線性命令求解等權。summary 中 solve_ms 和 solve_p95 則先依各條軌跡彙整。
  drop、loss 和主終止原因分列，安全旗標可重疊。觸發頻率按各自基準後事件除以觀察時間。
