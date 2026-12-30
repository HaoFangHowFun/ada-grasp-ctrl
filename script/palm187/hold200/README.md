# Palm187 離桌後固定手指命令，200 組驗證

本輪只用 MuJoCo。worktree 為 palm187_rotation_ablation，基底 7c90aba。結果在
`output/palm187_hold200_01/analysis/report.md`，配對表為 pairs.csv。既有結果已完成，
一般檢閱無需啟動模擬。控制器、模型、A 及前輪 B 保持原樣。

## 執行與續跑

從 worktree 根目錄執行 `bash script/palm187/hold200/start.sh`。tmux 工作階段
hold200_01 使用檔案鎖與 8 個 worker。batch.py 核對原始指紋及雜湊，完成四筆 smoke
驗證後執行剩餘待算軌跡。有效完成檔會跳過。批次中斷時沿用同一命令即可。
執行清單固定，請勿修改已綁定的 batch.py 或原始試驗。程式不會推送結果。

- 原始 A 在相鄰 palm187_fb63f81 的 output/palm187_closing_speed。該實驗 C 是這裡的 A。
- 前輪 B 來自 output/rotation_ablation_01。使用上一輪的 Record 攔截方式。
  原始 A 未提供 switch.json，本輪直接對照歷史物理幀及控制決策。
- 167 條新 B 的原始檔在 cases。其餘由 verified.json 指向 18 條前輪 B 或 15 條前段失敗的 A。
  未切換只計入結果，沒有 B 切換後的物理資料。
- 查看 logs/run.log、verified.json、run_report.json 及 failures.jsonl。本次結尾回傳 1
  是因共同前段的 milk_carton_c0265_800 有求解器退化。以 200 筆驗證及報告為完成依據。
  failures.jsonl 記批次異常或退化。各種抓取失敗請查看 analysis/outcomes.csv。

## 重建分析

執行 `bash script/palm187/hold200/verify.sh` 可從已驗證的模擬檔在臨時目錄重建並逐檔比較
CSV 與 PNG。使用既有專案環境、相鄰工作樹及本機可信的 control.pkl.gz，不進行物理模擬。
相依檔包含 palm187_overgrip 的 output/palm187_liftoff_diagnosis_01/check.py 及其模型。
分析執行順序如下，每一項可透過 `bash script/decay.sh hold200/程式名` 單獨執行。

1. reduce200 重新核對完成檔，彙整時窗、事件、命令、接觸力與掌內運動。各案例 NPZ 的 t
   從 Lift 開始計時，first、k 是離桌首幀與確認幀索引。切換後的運動自 k+1 起算。
   滑移時間為接觸對上觸發到中止的估計，含連續八幀觸發窗，跨接觸取聯集。
2. offline 從每對 B 的 Lift、Hold 選一個符合穩定窗的決策。重建右手臂 Jacobian，
   保留原始矩陣排列、目標運算順序與限制，先核對原解，再逐項移除成本。
   用度量化 22 軸歐氏範數，列出向量差及範數差。這些步驟完全離線。
3. metrics 彙整成功率、握力、穩定性、接觸分配、觸發率、速度分解及命令。
   paired 是雙方共同成功，all 是當窗有效，fail 是本側失敗，other 是非共同成功。
   lift 和 hold 是完整階段。post 截至最後可觀測幀。缺失數值留空。
4. checks 產生敏感度及切換一秒後的比較。滿一秒的條件才有 first_second 紀錄。
5. plots 產生靜態圖檔。small_ 前綴是檢閱用縮圖。無預覽服務。

研究紀錄位於 [Notion 研究頁](https://app.notion.com/p/43116bd81dea81a8b338e4c998af1720)。
