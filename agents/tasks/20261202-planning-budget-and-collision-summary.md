# 2026-12-02：雙手搜尋、進度顯示與碰撞問題總結

本文件記錄本輪模擬工作的現況與交接，不是新的專案規範。搜尋修正已實作；Approach／Retreat 收緊目前只有方案，尚未修改碰撞門檻。沒有啟動硬體，也沒有停止使用者的 8089 程序。

## 1. 使用者需求與目前結論

- 原指令使用 simulation、hierarchical、arms auto、native_multimode、placement-aware、placement-execute。`arms auto` 不保證每次使用雙手，要看該計畫的 `active_arms`。
- 使用者接受增加總搜尋時間，希望 RRT 真正有時間搜尋，也不要反覆計算同一個失敗路徑。
- 使用者要求右側欄位顯示目前在找什麼，避免只有等待畫面。
- 後續觀察到小罐子執行突然停止，以及雙手 Approach 在預覽時拇指已碰到物體；這是不同問題。
- 使用者希望 Approach／Retreat 更嚴格，但不要因為過大的安全間隙讓所有候選無解。最新要求是先整理本文件，再 commit、push；不在本次順便實作新碰撞策略。

| 狀況 | 已確認原因／現況 | 處理狀態 |
| --- | --- | --- |
| 雙手搜尋連續找不到路徑 | Cartesian 和 RRT 共用期限，RRT 可能啟動時已逾時、零碰撞查詢；另有重複 place seed 重算相同來源路徑 | 已拆開預算、加入精確快取及重試去重 |
| 雙手後續路徑仍超時 | 部分連續 IK／連接段驗證超過原短預算 | 雙手 Cartesian 操作預算提高到 60 s |
| 看不出正在搜尋什麼 | 原 UI 缺少持續更新的規劃細節 | 已新增右側進度與落盤紀錄 |
| 小罐子突然停止 | 原始報告為 Settle 的 `live_collision`；獨立重播同時刻重現右 J4 與桌面碰撞 | 已診斷，未改門檻 |
| 雙手 Approach 預覽就碰物體 | 程式將 Approach 映射為 Pregrasp，主動手／物體允許穿透 10 mm | 已確認程式規則；尚未重建使用者所指的精確預覽幀 |
| Approach／Retreat 要更嚴格但保留可行解 | 需要分階段間隙與脫離接觸策略，不能單靠延長搜尋 | 已提出方案，未實作、未驗證成功率 |

## 2. 已完成的搜尋修正

### 預算

- Approach 的 Cartesian 嘗試與 RRT fallback 各有獨立的 3 s 預算，前者耗盡不再讓後者一開始就逾時。
- `simulation.cartesian_timeout_s: 60.0` 用於雙手後續連續 IK／connector 驗證；不是整次任務只有 60 s，也不代表所有 RRT 都改成 60 s。
- 書本診斷中，Lift／Transport／Place 規劃曾分別需要約 14／21／26 s，說明單純保留短期限仍不足。這是個別場景量測，不是固定效能保證。
- 找到解仍會立即返回；總耗時會受候選、IK 分支與後退量的嘗試次數影響。

### 重複計算

- 同一個固定 source／target 評估中，完全相同的 approach query 可重用結果；鍵包含起終點、物體姿態、活動手臂與搜尋設定等。
- 不跨不同場景或 target revision 沿用失敗結果；超時不能被解讀成幾何上必然無解。
- Hand preshape／Approach／Pregrasp／Grasp／Squeeze 的來源路徑失敗時，略過無法改變來源路徑的 place seed。
- 雙手 forward planner 不使用舊的 place q56，因此每個抓取分支只做一次該規劃；單手後續規劃仍保留有意義的目的地分支。

### 右側進度

- 顯示階段、候選 ID、已訪問候選數、grasp／place seed、後退量、Cartesian／RRT 方法、目前預算與經過時間、waypoint、最近失敗原因。
- UI 約每 0.25 s 更新；各 target 的 `planning_progress.json` 約每秒更新，並保存結束／取消狀態。
- 以 revision／取消檢查防止舊 worker 覆蓋新的 target。
- 舊 Python 程序必須重啟才能載入修改；Reset Scene 不等於重新載入程式。

主要實作：

- [approach 搜尋與快取](../../src/ada_grasp_ctrl/pipeline/cartesian_approach.py)
- [分支去重](../../src/ada_grasp_ctrl/pipeline/placement_preview.py)
- [雙手規劃預算](../../src/ada_grasp_ctrl/pipeline/paired_simulation_placement.py)
- [進度資料](../../src/ada_grasp_ctrl/motion_planning/progress.py)
- [側欄與落盤](../../src/ada_grasp_ctrl/placement/target_ui.py)

## 3. 原始場景的驗證結果

來源：[驗證摘要](../../output/simulation/planning_progress_20261202/validation_summary.json)、[驗證說明](../../output/simulation/planning_progress_20261202/validation.md)。這些 output 檔案只在本機，不納入提交。

| 場景 | 規劃結果 | 執行／物理結果 |
| --- | --- | --- |
| 原大罐子 can | 9 次規劃嘗試，約 252.7 s；略過 54 個重複 place 分支；失敗報告集中在 Approach | 本次搜尋未找到計畫，不能宣稱物件絕對不可抓 |
| milk | 5 次嘗試，約 167.8 s；選到 `both_full:c0473`；略過 12 個重複分支 | 執行到 Retreat 的 RRT 超時，`pipeline_completed=false` |
| book | 1 次嘗試，約 67.1 s；選到 `both_full:c0460` | 動作報告 `completed`，但物件掉離桌面，物理放置失敗 |

必須區分「找到計畫」、「動作流程走完」與「物件穩定放置成功」。增加預算改善搜尋機會，不能保證抓取或放置成功。

## 4. 小罐子：Settle 突然停止

原始目錄：`output/simulation/manual_20261202_124223/attempt_0023/placement/target_0016`。

- 物件 `ddg_gd_can_poisson_016`，scale `0.06`，seed `4`，來源 XY `[0.703, -0.901]`、yaw 約 `-165°`。
- 候選 `right:right_three:c0135`，活動手為 `right`，是單手 nominal 執行，MPC 未啟用。
- 原始 [execution_report.json](../../output/simulation/manual_20261202_124223/attempt_0023/placement/target_0016/execution_report.json) 記錄 `motion_failed`、`live_collision`、`pipeline_completed=false`。
- 模擬時間 59.08 s 結束 Place，59.12 s 在 Settle 中止，只經過 0.04 s；尚未 Release／Retreat。
- 最後成功記錄的 observation 是 59.08 s，沒有失敗那一幀的 robot/table 接觸，不能拿該幀手指接觸當作中止原因。

獨立重播使用原計畫與保存狀態，未改原始碼、物理或碰撞門檻，沒有占用使用者視窗。重播在相同模擬時間與階段重現錯誤，擷取到：

| 項目 | 重播量測 |
| --- | --- |
| 碰撞部位 | `simulation_table` ↔ `right_J4_link` |
| 分類 | `robot_table`，手臂而非手指 |
| 穿透 | `1.7976247651142478e-05 m`，約 `0.018 mm` |
| 現行手臂門檻 | `1e-5 m`，即 `0.010 mm` |

證據：[diagnosed_collision.json](../../output/simulation/small_can_stop_20261202_diagnosis/diagnosed_collision.json)。這是重播的精確碰撞明細；原始執行沒有保存該幀的碰撞 pair，不能聲稱兩次完整軌跡逐點完全相同。

紀錄缺口位於 [simulation_executor.py](../../src/ada_grasp_ctrl/pipeline/simulation_executor.py)：通用 `forbidden_contacts` 檢查直接拋出 `live_collision`，早於 observation 落盤；只有後面的 planner live-check 例外才會填入 `collision_failure`。後續應讓前一個分支也保存時間、階段、姿態及實際被拒絕的接觸。此修正尚未實作。

## 5. 雙手 Approach 預覽拇指碰物體

使用者已明確說明是「預覽時就接觸」，不能以實際運動的追蹤誤差解釋這個觀察。

程式已確認的路徑：

1. [paired_simulation_placement.py](../../src/ada_grasp_ctrl/pipeline/paired_simulation_placement.py) 設定 `scene.pregrasp_approach = True`。
2. [placement_collision.py](../../src/ada_grasp_ctrl/motion_planning/placement_collision.py) 的 `observe()` 將這種 Approach 的手／物體檢查映射為 `pregrasp`。
3. [multi_arm.py](../../src/ada_grasp_ctrl/grasp_selection/multi_arm.py) 的 `forbidden_contacts()` 對活動手的手／物體接觸，在 Initial／Pregrasp 使用 `0.01 m` 穿透門檻；Grasp／Squeeze 等後續階段則允許活動手接觸物體。
4. 預覽直接呈現計畫的關節 reference；Cartesian 與 RRT 都依相同碰撞政策篩選路徑。

因此「有碰撞檢查」不等於「Approach 完全不碰物體」：現行政策會放行未超過 10 mm 的主動手／物體穿透。延長 RRT 時間不會修正這個判定。

限制：尚未取得使用者所指雙手預覽的確切 target、時間位置及拇指穿透量。最後檢查到的 `attempt_0025/placement/target_0015` 是右手單手且已取消，不能用它冒充該雙手案例。已確認的是程式放行機制，尚未完成特定預覽幀的幾何重建。

## 6. Approach／Retreat 收緊方案：尚未實作

原則：讓正安全間隙可以縮小，保留搜尋機會；不要用厘米級穿透換取「找到解」。以下是待驗證方案，不是已生效設定或已證實的成功率。

### Approach／Pregrasp

- 試驗分級正間隙：`2 mm → 1 mm → 0.5 mm`，前一級找不到時才嘗試較小間隙。
- 正間隙與允許穿透是不同概念；上述數字不是新的穿透容許值。數值誤差如何處理仍需獨立定義與驗證。
- 連同 Pregrasp 終點一起檢查整隻手，包含拇指、掌部與手指基部，不能只檢查手腕位置。
- 終點已穿透時，必須調整預張開姿態、接近位置或換候選；單純換一條中間路徑無法修復非法終點。
- 先增加真正不同的候選／姿態／搜尋嘗試，不回退到目前 10 mm 的碰撞容許。

### Retreat

- 起始可能仍有釋放後的接觸，不能一開始就要求所有碰撞 pair 消失。
- 允許既有接觸逐步脫離，禁止穿透加深；分離後禁止再碰回去，連接段結束必須分離。
- 現有 `EdgePolicy` 已有上述 hand/object 定向脫離與 connector 範圍檢查；不能把它描述成完全不存在。應確認目前選用的 nominal／runtime／雙手分支是否一致採用，並核對 live-check 與 warning policy。
- 手／桌面、手臂／桌面、雙臂互撞要分別檢查；手／物體的脫離例外不應成為忽略其他碰撞的理由。

### 驗證與顯示

- 候選篩選、路徑驗證、預覽與執行的階段政策應一致；明確標示任何預覽限制。
- 側欄未來增加目前間隙級別、碰撞 pair、距離／穿透、最後拒絕原因；這些新欄位尚未加入。
- 驗證雙手與單手、拇指提前接觸、非法 Pregrasp 終點、Retreat 起始接觸、穿透加深、重新接觸，以及完整放置的穩定性。
- 用相同場景比較候選接受率、搜尋時間、碰撞與物理成功；不能只以 planner 回傳 success 當驗收。

## 7. 已有驗證與限制

以下是搜尋／進度修改完成時的既有驗證，來源為本機 `planning_progress_20261202/validation_summary.json`；不代表本次整理文件時重跑全部：

- Focused：73 tests 通過，含獨立 port 的真實 Viser WebSocket 驗證。
- Full：1001 tests，897 passed、102 skipped、2 failures。兩個失敗均曾在未修改 HEAD 重現：calibrated nominal hardware fixture 無候選；active-launch fixture 遇到使用者占用的 8089。
- Maintained quick gate 未通過既有 Shadow expected inventory：68 success、4 failure、21 invalid、7 degraded、0 errors；100 個輸入的結果與前一次相同。Allegro／LEAP 未執行到，未修改 golden。
- Ruff／compile 通過；當時 16 個修改 Python 檔格式通過。全 repo 另有 8 個既有未符合格式的檔案。
- 上述驗證使用當時完整工作區，包含其他既有視覺化修改；不能直接宣稱等同本次選擇性提交的獨立驗證。

本次提交前另將 Git index 匯出至 `/tmp/ada-planning-staged-phtbvi0s`，使用實際待提交的 Python 檔案驗證，兩個 UI 檔不含未提交視覺化修改：

- `test_cartesian_approach`、`test_bimanual_placement`、`test_simulation_placement_retry`、`test_planning_progress`：39 tests 全部通過，含真實 Viser WebSocket；紀錄 `/tmp/ada-planning-staged-focused.log`。
- `ruff check src tests script` 通過；本次 16 個 Python 檔案的 `ruff format --check` 通過。使用既有 uv cache 的 Ruff executable，未安裝新依賴。
- `python -m compileall -q src tests` 與原 repo 的 `git diff --cached --check` 通過。
- 本次未重跑 full suite／quick gate；既有失敗與物理限制仍如上，不宣稱全套驗證全綠。

## 8. 本次提交範圍與後續工作

本次納入搜尋預算、快取／重試去重、進度顯示、相關測試、重播腳本的缺少 selection report 處理及本文件。既有 force HUD、手臂／target 視覺化等其他工作保留在工作區，不混入本次提交。Generated output 與 `/tmp` 診斷 wrapper 不納入 Git。

下一步工作順序：定位並保存雙手接觸預覽的確切案例；補失敗幀碰撞紀錄；實作並驗證分階段的 Approach／Retreat 政策；最後比較搜尋可行性與真正的物理放置結果。現階段不宣稱碰撞收緊或物理成功問題已解決。
