# 2026-12-01 模擬控制、碰撞與手部模型交接

本文件整理本輪對話的修改、診斷及尚未解決的問題，作為歷史交接紀錄，不是新的專案規範。
工作目錄：`/home/hao-fang/hugs-workspace/ada-grasp-ctrl`；修改前 HEAD：`34a3a7b`。
原始任務：`/home/hao-fang/hugs-workspace/agent_tasks/ADA_Grasp_CTRL_Cartesian_IK_Whole_Hand_Force_Agent_Prompt.md`。
本輪只操作模擬與離線驗證，沒有啟動硬體。收尾時使用者要求 commit 與 push；實際結果以 Git 歷史及最終回覆為準。

## 快速結論

| 狀況 | 已確認的原因／結果 | 狀態 |
| --- | --- | --- |
| 多次 Execute，畫面看似不動 | 力箭頭顏色型別錯誤使 Viser atomic buffer 卡住；物理仍可能繼續 | 已修正；舊程序須重新啟動載入 |
| 箭頭消失、數字無色、HUD 位置錯誤 | HUD 版面退化；箭頭另受狀態清除、尺寸與遮擋影響 | 已恢復左上角及分類顏色；獨立瀏覽器驗證通過 |
| 張手／撤退時拇指打桌 | 舊規劃允許手／桌穿透 10 mm，接受仍交疊的張手目標 | 已收緊單臂模擬 Release／Retreat 規劃；實際擦桌未完全消除 |
| 瓶子 MPC OFF 完成，但仍約 0.36 mm 擦桌 | 完成代表流程與返回完成，不代表全程無接觸 | 已釐清；不能推論真實硬體是否受損 |
| 瓶子 MPC ON 在 Place 停止 | 被拒絕的是左臂 J6 與物體碰撞，不是物體正常接觸桌面 | 已定位，未修控制或路徑 |
| 接觸前 MPC 末端移動 | 該案例其實是 mug；Stage 1 已允許手臂動，X/Y 權重為零 | 已診斷，未修改 |
| core jar 手臂繞很遠 | MPC OFF；較近 grasp 分支後續 carry 規劃失敗，選到遠分支，Approach RRT 形成長路徑 | 已診斷，未改善 Approach 選擇 |
| 最新 core jar MPC 又停止 | Lift 起點驗證使用保持的手指目標，掌／拇指目標碰撞超過 10 mm | 已定位；不是實際手已穿透 10.77 mm |
| 拇指掌骨與手掌重疊 | 凸包近似確實有誤判；目標姿勢連原始碰撞 mesh 也相交；視覺幾何仍待核對 | 模型問題未修，不能直接判定 joint limit 數值錯誤 |

## 已實作修改

### Cartesian carry 與整手力顯示

- 單臂預設模擬的 Lift／Reorient／Transport／Place 使用密集 Cartesian IK 路徑；Place 從接受的終點反向延續。
- 保留多個 Place／grasp 分支；候選內加入 elbow-up 偏好。Transport 可使用既有經碰撞檢查的 RRT fallback。
- MPC ON／OFF 都使用這套 nominal carry 規劃。Approach 仍是既有 RRT；關掉 MPC 不會取消新 carry IK。
- 整手／物體、物體／桌、機器人／桌使用同一物理時間的接觸資料。藍色為整手／物體、綠色為物體／桌、紅色為機器人／桌。
- 桌面力只是顯示，不加入手部目標力。scalar normal sum 與 resultant norm 分開。
- 主要檔案：`pipeline/cartesian_carry.py`、`pipeline/simulation_placement.py`、`pipeline/placement_schedule.py`、`robot_environment/posture.py`、`contact/simulation_forces.py`（皆位於 `src/ada_grasp_ctrl/`）。
- 完整實作與早期驗證：[Cartesian carry 報告](../../docs/cartesian_carry_and_whole_hand_forces.md)。該報告包含早期失敗，後續 tail 改善應以以下新版結果為準。

### Execute 看似失效與力 HUD

- `ArrowsHandle.colors` 原先收到 tuple，已改用 `np.uint8` array。
- 已安裝的 Viser atomic context 在例外時可能未正常退出；現在在 context 內攔住渲染例外，讓它正常退出後才交由既有錯誤邊界處理。
- 恢復左上角 HUD 與分類顏色。錯誤／取消／編輯狀態會清除箭頭；每接觸點箭頭較小且可能被物體遮住，不能把看不到箭頭解讀成沒有力。
- 真實 Viser server、WebSocket 回歸及獨立 Chrome 合成接觸驗證已做；不代表使用者每個視角都能看見所有箭頭。
- 原本已卡住的 Python 程序需要重啟；只刷新瀏覽器或重按 Execute 無法清掉 server 舊狀態。本輪沒有替使用者停止或重啟程序。
- 證據：`output/simulation/force_hud_release_diagnosis_20261201_145542/`。

### 已獲同意的 Release／Retreat 碰撞收緊

使用者先同意收緊 retreat，再同意關節下限稍微放寬。

- 新增 `motion_planning/simulation_tail_collision.py` 的 `SimulationTailScene`。
- 單臂模擬 Release／Retreat 的 active-hand／table 新穿透門檻由原先 10 mm 改為 `1e-5 m`（0.01 mm）。
- 起始已存在的實際接觸可沿穿透不增加的方向分離；不允許新接觸、更深穿透、分離後再接觸，最終目標需脫離起始例外。
- 這是有限取樣的規劃規則，不是連續碰撞證明，也沒有替換 live executor 的既有碰撞規則。
- `simulation_planning_state.py` 只把「量測下限微小越界可投影到規劃副本」的容許量從 `1e-6 rad` 調至 `1e-5 rad`；上限仍是 `1e-6 rad`。
- **未放寬來源 URDF、實際關節限制或控制命令。** 每次副本調整保留 raw value 與容許量。
- 完整範圍與重現方式：[tail 規則報告](../../docs/simulation_tail_table_policy.md)。

## 案例與證據

以下路徑皆相對於 repository root。不同案例、互動執行與離線 replay 必須分開，不要混成同一次執行。

### 1. 瓶子張手打桌與 MPC OFF 返回

來源：`output/simulation/squeeze_cases_20261201_144151/attempt_0001/placement/target_0011`。

- 原本停止於 Release 2，尚未進入 Retreat；使用者看到的末段動作不能直接稱為 Retreat。
- 固定手臂完全張手目標穿桌約 18.762 mm；舊 fallback 上抬 10 mm 後仍剩 8.762 mm，卻被舊 10 mm 門檻接受。
- 實際 Release 2 最大記錄穿透約 0.507 mm；最後 arm error 約 0.015321 rad 超過 0.01 rad，而 hand error 約 0.126691 rad 在 0.15 rad 容許內。先前把到達失敗歸因到手指誤差的說法已更正。
- 新規則拒絕 10 mm 抬高手腕的目標，接受 20 mm 抬高。
- `bottle_final_off` 完成 Release、Retreat 及返回初始手臂位置；實際 Release 2 仍有最大約 0.361 mm 擦桌，Retreat 初段約 0.334 mm，後續分離。
- `mug_final_off`／`mug_final_on` 完成且未記錄到 tail 手／桌接觸。
- 「完成」不是「物理無碰撞」，也不是硬體安全／無損壞證明。
- 證據：`output/simulation/strict_tail_validation_20261201_154123/`。

### 2. 瓶子 MPC ON 在 Place 停止

沿用上述瓶子的 nominal plan，獨立 replay 定位到：

- 被拒絕接觸：`left_J6_link` 與物體，穿透約 **0.51665 mm**。
- 不是物體／桌面支撐接觸；正常 Placement 允許物體落桌，並不代表允許手臂撞物體。
- 發生在 Place，尚未進入新的 runtime Release／Retreat 規則，因此不能拿這個結果評估 tail 修改成功與否。
- 證據：`output/simulation/mpc_contact_diagnosis_20261201_172725/bottle_on/` 與同層 `rejected_contacts.jsonl`。

### 3. 接觸前 MPC 末端移動

實際來源是 mug：`output/simulation/squeeze_cases_20261201_171750/attempt_0003/placement/target_0015`。

- 16.08–18.38 s 無接觸，共 2.3 s、23 個 MPC steps。
- Stage 1 base weights 為 `[0, 0, 100, 10, 10, 10]`，X/Y 沒有該目標項的約束權重；接觸前已啟用手臂調整。
- wrist target 偏離 nominal 約 9.8796 mm；實際路徑約 10.0685 mm、淨位移 10.0172 mm。
- 接觸前沒有明顯反覆反向，主要是漂移；首次接觸約 0.18684 N 後才反向。
- 曾建議接觸前維持 nominal、接觸後平順接管，但**未實作**。
- 證據：`output/simulation/mpc_contact_diagnosis_20261201_172725/diagnosis.json`。

### 4. core jar 手臂大幅繞路（MPC OFF）

來源：`output/simulation/squeeze_cases_20261201_171750/attempt_0011/placement/target_0002`。
候選：`left:right_full:c0233`。

- 較近 grasp seed 5，effort 約 0.35127，四個下游 Place 分支 carry 規劃失敗／逾時；這不證明它在數學上不可能。
- 選到較遠 grasp seed 1，effort 約 34.77410；J3 從約 −30.004° 到 205.235°，相差約 235.240°。
- Approach RRT 34 點，shortcut 未縮短；規劃路徑時長約 75.077 s。
- wrist 直線端點距離約 0.3273 m，規劃路徑長約 3.499 m，最高 world Z 約 1.16685 m。
- 實際停止前走約 2.8667 m，最大 tracking error 約 14.58 mm；大繞路主要已存在於計畫中。
- replay 在 64.08 s 因 `left_thumb_DP`／`right_J2_link` 接觸約 0.09172 mm 停止。
- 新 Cartesian IK 的範圍是 carry；Approach 還是 RRT，且目前缺少避免這種遠分支／長 approach 的選擇機制。未修。
- 證據：`output/simulation/core_jar_approach_diagnosis_20261201_173400/`，含 `analysis.md`、`diagnosis.json`、`approach_paths.png`、`collision.json`、`replay/`。

### 5. 最新 core jar MPC 停止與手部模型

來源：`output/simulation/squeeze_cases_20261201_171750/attempt_0016/placement/target_0029`。
物體：`core_jar_32dc55c3e945384dbc5e533ab711fd24`；候選：`left:right_full:c0235`；MPC ON 15 N。

停止於 **Lift 開始前的 nominal path 驗證，alpha = 0**：

```text
within_robot
left_hand_C_MC / left_thumb_MC
left_hand_C_MC_collision_0 / left_thumb_MC_collision_0
penetration_m = 0.01076652999447476
```

- 這是既有 self-collision 10 mm 規則，不是新收緊的 hand／table 規則。
- 驗證使用 handoff 保持的手指**命令目標**；最後實際姿態的該對 MuJoCo 接觸只有約 **0.49236 mm**。
- 最後 `left_thumb_CMC_AA`：實際 −0.160188 rad、目標 0.335379 rad，相差約 0.495567 rad（28.4°）。
- 最後 `left_thumb_CMC_FE`：實際 1.207608 rad、目標 1.592028 rad，相差約 0.384421 rad。
- 不能把「目標幾何穿透 10.77 mm」說成「實際手已經穿進去 10.77 mm」，也不能據此宣稱越過 joint limit。

MPC 最後幾步：

| 時間 s | 接觸數 | 量測力 N | 當步 desired N |
| --- | ---: | ---: | ---: |
| 20.52 | 0 | 0 | 7.018 |
| 20.62 | 1 | 0.335 | 7.700 |
| 20.72 | 1 | 0.0124 | 8.3818 |
| 20.82 | 3 | 5.4101 | 9.0636 |
| 20.92 | 12 | 91.2091 | — |

所有 solver 結果被接受；最後進入 `native_complete`。目前完成條件使用路徑索引到尾端與力超過 target，沒有穩定時間窗。此處只是診斷，未修改完成條件。

#### 使用者最新關切：硬體／模型本身為何容許掌骨與手掌重疊

應優先回答模型有效性，不要再次只歸因於 MPC。

檢查材料：同一 session 的 `robot_snapshot/`（`model.urdf`、`resolved.urdf`、來源 URDF、mesh）及 `attempt_0016/scene.mjb`。

- 這一對是 **mesh collision，不是碰撞球**；兩個 geom 的 contype／conaffinity 均為 1，並未完全停用互撞。
- 來源與編譯後關節範圍一致：CMC FE 約 −10°～110°（−0.1745～1.9199 rad），CMC AA 約 ±20°（±0.3491 rad）。一致不等於已經對照真實機構驗證正確。
- 原始 palm collision mesh 非凸；MuJoCo 的 mesh collision 採凸包近似，可能填平凹槽。
- 使用最後實際 q 與目標 q，載入相同 compiled model，不推進物理；`mj_geomDistance` 分別重現 −0.49236 mm 與 −10.76653 mm。
- 另以 `hppfcl.BVHModelOBBRSS` 對原始三角面進行碰撞／距離檢查，避免直接凸包化，結果如下。

| 姿態 | 原始 collision mesh | collision convex hull | 原始 visual mesh |
| --- | --- | --- | --- |
| 最後實際 q | 無表面相交，最近距離約 **5.458 mm** | 相交 | 相交 |
| 最後目標 q | 相交 | 相交 | 相交 |

上述獨立三角面檢查是在本輪互動診斷中執行；尚未建立獨立可重跑的正式 audit script／結果 JSON。原始輸入保存在上述 case 與 snapshot，可重建。

能下的結論：

1. 相對原始 collision mesh，凸包確實在實際姿態產生碰撞誤判。
2. 目標姿態連原始 collision mesh 都相交，不能把全部問題歸咎於凸包。
3. visual mesh 在實際姿態也相交，但非封閉 mesh，尚未定位是外殼互穿或內部接合結構；不能由此直接判定真實硬體可否到達。
4. 各軸獨立上下限沒有表達所有可行角度組合；目前尚不能判定是哪個數字、軸或座標設錯，需要可靠 CAD／原廠機構資料對照。
5. 真實實體零件不會互相穿透；模擬採接觸求解而非完全剛性的幾何禁止。現有模型接觸近似與柔性求解不能當作硬體機械保證。

**尚未修改 mesh、joint axis／origin／range、自碰撞排除表、MPC 權重、接觸參數或力完成條件。** 不應只縮小碰撞幾何、忽略該 pair 或任意放寬門檻來消除報錯。

## 驗證狀態與限制

以下是本輪程式修改階段已完成的紀錄，收尾寫文件不代表重新執行全部測試。

- 力顯示／Viser 修正：21 個 focused tests 通過，另有獨立 Chrome 合成接觸畫面驗證。
- tail／planning-copy 最終 focused tests：63 個通過。
- 最終 full discovery：937 tests、102 skipped、2 failures。兩個 failure 已在 untouched HEAD 重現：
  - `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`
  - `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts`
- 固定 port 的 browser integration classes 為保護使用者的 8089 程序而明確跳過。
- Repository Ruff、compileall、修改檔格式與 whitespace 檢查通過。
- Quick gate 在 Shadow classification inventory mismatch 停止：68 success、4 failure、21 invalid initialization、7 degraded、0 execution errors；100 筆 status／details／message 與已驗證的 untouched-HEAD baseline 相同。
- Allegro／LEAP gate 未執行；沒有更換 golden、放寬比較 tolerance，也不能宣稱整個 gate 全綠。
- 原始 logs：`output/simulation/strict_tail_validation_20261201_154123/checks/`；分類對照為同根目錄 `quick_gate_baseline_comparison.json`。

## 下次接續工作

1. **優先完成手模型 audit**：保存可重跑的 mesh／凸包／visual 比較，定位交線與接觸位置，核對 mesh origin、joint frame、軸向與原廠幾何／可行角度組合。再決定修碰撞形狀、kinematics 或聯合關節限制。
2. 檢查保持的手指命令與實際姿態差距，以及進入 Lift 前的可行性；不要把直接寫 qpos 的幾何姿態當成物理已達到。
3. 另案處理 MPC 接觸前漂移、接觸瞬間力暴增與完成條件；這些尚未獲得實測修正結果。
4. 改善 Approach 分支選擇／長路徑，避免下游 carry 可行就接受極遠的 grasp branch；不應把這歸因於 MPC。
5. 若要求真正無擦桌，需另外處理實際追蹤誤差與 clearance，而非只引用已變嚴格的規劃門檻。

維護注意：使用 `.conda/bin/python`；部分 Pinocchio／hppfcl 操作需先 `import torch`。新 replay 使用新的 output root。不要重用或覆蓋既有證據，也不要接管使用者 8089 viewer 或啟動真實硬體。
原本無關的兩份未追蹤文件應保留：`agents/tasks/20261129-three-camera-grasp-placement-diagnosis.md`、`agents/tasks/ADA_Grasp_CTRL_Approach_Candidate_Retry_Agent_Prompt (1).md`。
