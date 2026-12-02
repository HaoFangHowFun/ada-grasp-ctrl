# MPC、直線 IK 與五指接觸問題交接（2026-12-01）

本文件是本輪工作的交接紀錄，不是專案指令。工作目錄：
`/home/hao-fang/hugs-workspace/ada-grasp-ctrl`；實作前 HEAD：
`374529620aee2e8ae77c72715286d1fd9f3f3112`。
使用者已要求把最新接觸問題記入交接並 commit / push；實際提交與推送結果以 Git 歷史為準。
本輪只執行模擬、離線診斷與預覽，沒有啟動硬體。

## 接手先讀

- [MPC delivery / Extended Stage 2 實作與驗證](mpc_native_stability_carry_validation.md)
- [Task 9 Approach 實作與驗證](task9_approach_validation.md)
- [Jar 繞路與 singularity 診斷](jar_approach_singularity_diagnosis.md)
- [最新：採用 forward Cartesian IK 終點](continuous_ik_branch_adoption.md)

以上文件中的「未 commit / push」是當時驗證階段的歷史狀態。
最新的 forward endpoint adoption 已取代早期 Task 9 必須匹配舊終點關節分支的限制。
原始任務位於 repo 外：
`/home/hao-fang/hugs-workspace/agent_tasks/ada_grasp_mpc_stability_agent_prompt.md`、
`/home/hao-fang/hugs-workspace/agent_tasks/ada_grasp_task9_approach_improvement.md`。

## 已完成與仍未完成

- MPC 10 Hz 求解結果以 50 Hz 分五次送達；物理 250 Hz、nominal arm reference 25 Hz 保持獨立。
- 原生抓取完成後，模擬 Carry 使用 Extended Stage 2；Place / Settle 保留 Stage 4，硬體保留既有 Stage 3。
- Handoff 分開保存量測幾何與實際已送出的手指命令。模擬規劃使用限定範圍的同手自碰撞過濾，實際物理與 live checks 保留。
- 自動 squeeze ratio：實際派送 MPC 的候選為 1，nominal 為 2；明確指定值優先。MPC 開關在 Confirm Scene 鎖定，Reset 解鎖。
- 使用者看過 A/B 預覽，確認連續直線解才是期望的姿態，並同意採用它的 Pregrasp / Place 關節終點，再重建後續階段。
- 預設單臂模擬採 Cartesian-first Approach 與 forward placement continuation；無法通過既有檢查時才走經檢查的 RRT fallback。選擇報告與預覽更新為實際採用的終點。
- Jar nominal Approach 路徑由 3.499372 m 降為 0.327284 m，實際 Approach 完成。
- **Jar 的穩定抓取與實際放置仍未完成。路徑改善、native grasp complete、流程走到 Settle 都不是物理成功證明。**

## 最新待處理問題：五指模式為何只有兩指接觸

使用者問：「所以我們的 MPC 不會等五隻手指都碰到物體嗎？為甚麼其他三隻沒有想抓住的企圖？」
以下是已核對的現況；本次只記錄，沒有新增接觸完成門檻或修改控制目標。

### 五指模式不保證五指接觸

目前預覽的 Jar 候選是 `left:right_full:c0233`，來源 `right_full`，鏡射後為 `left_full`，
provenance 為 `mirrored_right_full`，raw index 233。它是全手抓姿模式，但不是五指接觸保證。

21.68 s 附近的整手接觸力紀錄（各手指多個接觸 body 的 normal load 加總）：

| 手指 | 接觸力 |
| --- | ---: |
| 拇指 | 約 7.535 N |
| 無名指 | 約 8.119 N |
| 食指、中指、小指 | 各 0 N |

這份 force evidence 總和約 15.655 N；native completion 診斷另記錄 15.639271 N。
兩份是各自取樣的紀錄，不要將數值強制視為完全相同。接觸點數也不是接觸手指數。

### 原生完成條件只檢查路徑與總力

`src/ada_grasp_ctrl/dual_mpc/policy.py` 的 `_CoordinatedWrenchPolicy.should_stop()`：

```python
step.index >= len(runner.qpos_path) and step.current_sum_force > self.final_sum_force
```

本次 force target 為 15 N。沒有要求五指全部接觸、每指最低力或穩定時間窗；
因此拇指與無名指就能滿足總力條件，進入 Lift。

### 原生抓取有姿態追蹤，但沒有明確的接觸搜尋目標

`src/ada_grasp_ctrl/dual_mpc/grasp_controller.py` 的 `_build_control_problem()`：
手指位置權重先由 `hand_joint_position * eye(n_hand_dof)` 建立。
原生 Stage 2 在啟用 `stage2_incontact_force_only` 時，只移除目前接觸 Jacobian 涉及關節的姿態權重；
未接觸手指仍有朝 recorded grasp / squeeze 關節參考移動的目標。

這個目標是「到參考角度」，不是「找到物體表面並建立接觸」。若參考姿態沒碰到物體，
沒有額外接觸搜尋目標保證繼續收攏。尚未完成逐指 reference / command / measured trajectory
及表面距離的定量比較，因此不能斷言其他三指從未移動，或已精確到達各自參考角度。

### Extended Stage 2 Carry 移除所有手指姿態追蹤

本輪依原始任務實作的 `extended_stage2=True` 會執行：

```python
w_q_hand[:] = 0
```

這包含尚未接觸的手指，不只是已有接觸的關節。
`pipeline/mpc_episode.py` 在原生完成後，將模擬 Lift / Reorient / Transport / Preplace 派送到這個模式。
此時保留現有接觸的力控制與運動正則項，但沒有未接觸手指的參考追蹤或新接觸搜尋目標。
因此另外三指沒有繼續主動補上接觸的控制目標；這不是五指模式自動提供的能力。
若所有接觸都消失，現有求解會省略 force equality；空接觸的 accepted solve 不代表達成 15 N。

### 後續建議與授權界線

1. 先用保存的紀錄逐指比對 grasp / squeeze reference、實際送出命令、量測角度、表面距離與接觸時序，定位三指沒有碰到的原因。
2. 評估在 Carry 保留未接觸手指姿態追蹤，及必要時加入表面接近／接觸建立目標；單純恢復參考追蹤仍不保證碰到物體。
3. 另行討論抬升前需要哪些手指接觸、接觸品質與穩定性；不能把所有模式一律改成必須五指。
4. 這些都是尚未實作的設計選項。更改目標、權重或完成條件前，依專案規則取得使用者對具體方案的同意。

## Jar 掉落與放置失敗證據

證據根目錄：`output/simulation/continuous_branch_20261201_agent/`。
目前重播使用 `jar_on/`，與 `jar_off/` 的 nominal plan 來自 `jar_v1/`；
`jar_selection/` 是另外完成的新一輪候選選擇驗證，不要混成同一次物理執行。

- MPC ON 15 N：21.68 s native complete，物體原點最高只上升約 19.336 mm，計畫 Lift 是 150 mm。
- 23.58 s 總力約 101.537 N；當步 solver status 8，約束診斷拒絕候選，既有 `apply_candidate` policy 仍套用有限且有界的候選。
- 23.68 s 接觸力與接觸點歸零，23.78 s 桌面支撐重新出現。尚未隔離證明 rejected command 是掉落的單一原因。
- Reorient / Transport / Place / Settle 沒有手物接觸；Release 2 再接觸，最終 Retreat RRT 逾時，仍有拇指／物體殘留接觸。
- 全程 667 MPC steps，1 次 rejected solve；最後目標位置誤差約 54.605 mm、朝向誤差 91.177°。
- MPC OFF：抓取力峰值僅約 0.325 N，Squeeze 結束即無接觸，Lift 空手移動；最後位置誤差約 53.948 mm、朝向誤差 102.584°。
- Jar 初始已側躺（底面法線傾角 98.295°），OFF 最後 98.321°；不要重複先前已更正的「後來才傾倒」說法。

主要紀錄：`physics.jsonl`、`force_evidence.jsonl`、`truth.jsonl`、`mpc_episode.json`、
`placement_outcome_detail.json`、`execution_report.json`。
這些是本機生成證據，不納入 Git；另一台機器只有原始碼與交接文件不會自動取得完整重播資料。

## 8095 預覽

本輪已啟動 `http://localhost:8095` 的實際紀錄重播。它讀取量測機器人／物體姿態與同期力資料，
不重新執行 MPC 或物理。支援播放、暫停、時間滑桿、抓取抬升及掉落前跳轉；瀏覽器驗證已通過。
程序是否仍存活應現場確認，勿假設跨 session 永久存在。

本機重播程式：`output/simulation/jar_mpc_replay_20261201_agent/replay.py`。
確認 8095 沒有被占用後，可從 repo root 啟動：

```bash
PYTHONPATH=src .conda/bin/python output/simulation/jar_mpc_replay_20261201_agent/replay.py
```

舊 A/B 姿態比較保留在 `output/simulation/jar_pose_preview_20261201_agent/`。
不要任意停止其他使用者 viewer；現有程序也不會自動重新載入修改後原始碼。

## 驗證與提交範圍

最新實作的完整驗證：958 tests，865 passed、90 skipped、3 個已在基線重現的 failures、0 errors。
三個 failures 是舊 fingertip HUD 文字、hardware placement integration 無可行候選、nominal hardware placement 無可行候選。
確切 test names、執行命令及重現方式見 [最新驗證報告](continuous_ik_branch_adoption.md#checks-and-reproduction)。
Focused suite 24 tests 通過；Ruff lint、compileall、當次修改檔格式及 whitespace 檢查通過。
完整 repository format 仍有 8 個既有未修改檔案不符合格式。

Fresh quick gate 在 Shadow classification inventory mismatch 停止：68 success、4 failure、
21 invalid initialization、7 degraded、0 execution errors；Allegro / LEAP 未跑。沒有更換 golden 或放寬 tolerance，不能稱為 release gate 通過。
證據與 source hashes：`output/simulation/continuous_branch_20261201_agent/verification_manifest.json`；
logs：同目錄 `verification/`。此次交接收尾不修改控制程式，完整測試結果沿用上述已完成驗證。
收尾另外核對 15 個 source / document hashes 與驗證快照一致，重新執行 Ruff lint、compileall 與 whitespace 檢查皆通過。

提交範圍是本輪 MPC / Task 9 / continuous IK 原始碼、測試與五份文件。
兩份原本無關的 untracked 文件保留不提交：
`agents/tasks/20261129-three-camera-grasp-placement-diagnosis.md`、
`agents/tasks/ADA_Grasp_CTRL_Approach_Candidate_Retry_Agent_Prompt (1).md`。
