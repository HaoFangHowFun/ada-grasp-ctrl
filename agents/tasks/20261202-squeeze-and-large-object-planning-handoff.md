# 2026-12-02 Squeeze、MPC 姿態與大物件規劃交接

本文件是本輪工作與證據的歷史交接，不是新的專案規範。所有操作限於模擬、離線分析與程式驗證，未啟動硬體。

- Repository：`/home/hao-fang/hugs-workspace/ada-grasp-ctrl`。
- 本次提交前 HEAD：`1515710a33d4337fb74da83021e8f3691eff8c9c`，已推送至 `origin/main`。
- 原始任務：`/home/hao-fang/hugs-workspace/agent_tasks/ada_grasp_posture_maintenance_agent_prompt.md`。
- 使用者最後要求整理交接 MD、commit、push；本次提交結果以 Git 歷史為準。

## 狀態與使用者決定

| 項目 | 現況 |
| --- | --- |
| 抓取後維持手部姿態 | 已在 `1515710` 實作並推送；不保證五指接觸或成功放置 |
| 模擬量測關節越界容許值 | 使用者同意改為 5°；納入本次提交 |
| Squeeze | 使用者要求 ×2；明確設定為 2.0，納入本次提交 |
| Reorient 加速 | 使用者要求暫緩，速度未改 |
| Squeeze ×1／×2 獨立預覽 | 已建立並展示，依使用者要求關閉；不要自行重開 |
| 大罐子無法產生 P&P | 雙手候選被預設單手規劃流程過濾；尚未修正 |
| 大清潔劑容器無法產生 P&P | Approach／Pregrasp 碰撞，最後搜尋被取消；尚未修正 |

## 已完成的程式修改

### 前次提交：抓取姿態維持

`1515710` 在 native grasp 結束時擷取最後實際套用的 actuator target，映射為活動手的關節目標並保留獨立唯讀副本。Extended Stage 2 carry 與 Stage 4 Place／Settle 使用原有非零手指位置權重維持該姿態；Release 前清除。

Native Stage 1／2、硬體流程、力限制及驗收定義未因此變更。該提交亦包含既有的 mode-aware completion 與 timeout-to-Lift 前置修改。

驗收不是全面成功：native replay 精確相符，但 Jar 的 retention 變差，Bottle 可搬運但最終放置不準。詳細證據見 [驗證報告](../../docs/mpc_grasp_posture_maintenance_validation.md)。

### 本次提交：量測容許值與 Squeeze

1. `src/ada_grasp_ctrl/pipeline/simulation_executor.py`：live measured joint overshoot 門檻從 `0.01 rad` 改成 `np.deg2rad(5.0)`。
   - 僅放寬模擬執行時的這一個量測檢查。
   - URDF／模型關節上下限、MPC command 檢查及其他規劃起點驗證都未放寬。
   - 因此仍可能被其他 source joint-limit 檢查阻擋，不能解讀為任何地方都允許超限 5°。
2. `tests/test_dual_mujoco_simulation.py`：增加左右手、上下限、1°／4.999°／5.001° 的回歸測試，並確認模型仍拒絕超限 configuration。
3. `src/ada_grasp_ctrl/config/experiments/dual_grasp_pipeline.yaml`：`simulation.squeeze_extrapolate_ratio: 2.0`。
   - 明確數值優先於自動選擇，因此 MPC ON／OFF 都是 ×2。
   - 設回 `null` 才恢復自動 MPC=1、nominal=2；解析程式未改。
   - 舊 Python 程序需要重啟才能載入修改；Reset Scene 不等同重新載入程式。

## 杯子：有 ×2 手指目標，但不等於完整 ×2 姿態

本節案例根目錄：
`output/simulation/squeeze_cases_20261202_003635`。

- 15 N：`attempt_0003/placement/target_0016`。
- 10 N：`attempt_0005/placement/target_0032`。
- 兩筆候選均為 `left:right_full:c0235`。

已重建 raw candidate 的 `grasp + 2 * (squeeze - grasp)`，與 MPC 最終 22 個手指關節 reference 比對，兩筆最大差異皆為 **0**。所以「MPC 沒拿到 ×2 手指角度」不是原因。

先前只報中指／無名指誤差約 0.007°／0.020°，容易讓人誤以為整隻手已到完整 Squeeze 姿態；這個解釋不完整，後續已更正：

- Native Stage 2 有手臂 `dq_arm=0` 約束，不會繼續追完整 nominal Squeeze 的手臂目標。
- `stage2_incontact_force_only: true` 會將接觸相關關節的位置權重關掉，不能把 reference 存在理解為所有關節都有位置追蹤權重。
- 10 N 案例，實際手掌相對完整 Squeeze 目標平移約 16.8 mm；手掌／物件相對位置誤差約 17.869 mm，物件轉動約 3.652°。
- 15 N 案例，手掌／物件相對位置誤差約 25.178 mm，物件轉動約 7.01°。
- 靜態放置完整 Squeeze 目標與原始物件，五指都會接觸甚至穿入；換成實際手臂、目標手指與實際物件，10 N 只剩拇指／小指，15 N 只剩拇指。
- 新的 posture hold 在 native grasp 結束後才開始，不能補回 native 階段尚未建立的接觸。

15 N 曾短暫五指同時接觸，但當時總力僅約 1.5–3.5 N，未達完成門檻；最後以 timeout 進 Lift，之後被 source joint-limit 檢查阻擋。10 N 從未同時五指接觸，最多四指，之後 carry 接觸流失。相鄰 MPC OFF 案例能保有五指接觸，但並非嚴格控制條件的 A/B 實驗。

離線診斷腳本：`/tmp/ada_squeeze_target_audit.py`（暫存檔，未提交）。量測超限姿態使用 MuJoCo 直接 FK，沒有為通過模型驗證而 clip 關節。

預覽資產：`output/simulation/cup_squeeze_preview_20261202_agent/`。專用 server 與瀏覽器已關閉；不得將靜態預覽當作實際 MPC 狀態。

## Reorient 速度

案例中 Reorient 約 35.88 s，Lift 6.60 s、Transport 5.52 s、Place 3.68 s。各階段最大關節 reference 速度相近，約 4.35–4.64°/s；Reorient 長主要是 J6 旋轉約 155°、J4 約 100°。

使用者認為旋轉是必要動作，要求加速先擱置。不要自行縮短旋轉或改速度參數。

## 大罐子：與 MPC 開關無關的規劃模式不相容

證據目錄：`output/simulation/squeeze_cases_20261202_003635/attempt_0007/placement/target_0010/`。

- 物件：`ddg_gd_can_poisson_016`，scale 0.267，來源 XY `[0.45, -0.45]`。
- Inference 成功產生 10 個候選，全部 `both_full`。
- Availability：`both_full=1.0`，`right_full≈5.6579e-6`；合格模式只有雙手。
- `placement_selection_report.json`：`no_feasible_candidate`，total=10、evaluated=0；全部 `disabled_mode`，未進入 IK。

確定的程式原因：

```python
# pipeline/placement_preview.py, select_live_hierarchical call
single_only = self.config.get("simulation", {}).get("placement_planner") != "rrt_connect"
```

`pipeline/dual_selection.py` 依此將 enabled modes 限為單手。這個判斷**完全不讀 MPC checkbox**。UI 的 MPC 設定在執行時凍結，關掉 MPC 不會切換 planner。因此使用者沒有勾 MPC 仍會遇到相同過濾；不能說是使用者誤開 MPC。

下游 `pipeline/simulation_placement.py::prepare_branch` 也要求 `required_arms == [selected_side]`，否則拋出 `Deferred release requires a single active arm`。**只移除 single_only 過濾並不是完整修正。**

現有雙手入口是 `rrt_connect`；CLI 對 simulation `both_only` 也要求這個 planner。不過該路線採取 runtime carry 規劃，且已有 collision warnings／linear fallback 的 completion policy，與預設路線的驗證語義不同。不要為了讓結果產生而默默切換或放寬碰撞標準，也不要因此聲稱雙手 MPC 已支援。現有 paired execution 是 nominal；single-arm MPC + rrt_connect 另有明確不支援檢查。

此筆後來 Reset Scene，run report 的最終 CANCELED 不會推翻先前 selection report 的零評估證據。當時沒有 Execute 的 MPC settings 快照，不能用 session 預設值反推當時 checkbox；阻擋條件與 checkbox 無關這點已由程式確認。

## 大清潔劑容器：接近路徑碰撞，搜尋未全部完成

證據目錄：`output/simulation/squeeze_cases_20261202_003635/attempt_0009/placement/target_0001/`。

- 物件：`sem_Detergent_547fa0085800c5c3846564a8a219239b`，scale 0.32，XY `[0.544, -0.487]`，yaw -85°。
- Inference 成功產生 30 個候選：20 個單手來源候選（含鏡射）及 10 個雙手候選。
- `planning_attempts.json` 記錄 9 個不同單手候選、123 次失敗分支，累計約 200.1336 s。
- 每分支試 0／10／20／30／40／50 mm 的 pregrasp 後退量，共 738 次 offset 嘗試：630 次 Approach 失敗、108 次 Pregrasp 失敗。
- Approach 失敗都是帶有 robot/object penetration 的 `invalid_goal`；Pregrasp 可見 Cartesian `edge_collision`。

例：`left:right_full:c0235`、seed 0，未後退時 `left_hand_C_MC` 穿入約 48.03 mm，超過該階段允許的 10 mm。往後退到 40 mm 仍有手掌／手指基部穿透；50 mm 可進一步嘗試 Pregrasp，但路徑約 20% 處碰撞。另一個已記錄分支 `left:right_full:c0272`、seed 2，在 50 mm 仍有手掌 10.09 mm、小指掌骨 10.61 mm 穿透。

`default_retreat_exhausted` 出自 `pipeline/nominal_placement.py` 的 Approach 搜尋，指**抓取前後退距離已試完**，不是放下後的 Retreat 失敗。

`failure.json` 記錄 `InterruptedError: Planning canceled`；最後有 Reset Scene。因此只能說已嘗試分支失敗，不能宣稱所有候選都試完或物件絕對不可抓。這筆也在 MPC 執行之前失敗，調整 squeeze 或 live 5° 容許值無法直接解決。

## 驗證與限制

修改期間已完成：

- 5° 修改 focused suite：48 tests 通過，`/tmp/ada-five-degree-focused.log`。
- 全套：976 tests，873 passed、101 skipped、2 failures，`/tmp/ada-five-degree-full.log`。
  - `test_nominal_hardware_placement.CompiledNominalTests.test_real_calibrated_model_selection_and_complete_plan_without_physics`：selected 為 None；已知先前失敗。
  - `test_task1_active_pipeline.ActiveLauncherTests.test_explicit_one_command_routes_real_components_without_prompts`：既有服務占用 8089；未停止使用者服務。
- Maintained quick gate 未通過：Shadow 68 success、4 failure、21 invalid、7 degraded、0 execution errors，分類與 retained expected inventory 不符；未繼續其他手。紀錄 `/tmp/ada-five-degree-quick.log`，產物 `/tmp/ada-five-degree-quick-20261202/`。未更新 golden 或放寬比較標準。
- Squeeze 修改後相關 26 tests 通過，且直接確認左右／雙手與 MPC ON／OFF 的明確 ratio 皆為 2。
- 本次提交前重新執行的 focused、compile 與 Ruff 結果見本文件下方收尾驗證。

以上全套及 quick 結果是修改期間的既有驗證，不是假稱本次收尾重新跑過的結果。輸出與 `/tmp` 檔案只保留在本機，未納入 Git。

## 下一步

1. 優先處理大罐子的雙手候選與 placement planner 相容性。釐清預設 checked planning 對雙手的實作範圍，保持既有驗證政策；不能僅刪除過濾或把關 MPC 當成修正。
2. 以已保存的大罐子 scene／候選重現，加入 MPC OFF 雙手候選的回歸，確認不再零評估，並驗證後續完整規劃與執行；尚未完成這些工作。
3. 清潔劑容器另案檢查張手姿態、接近方向、後退範圍與 Cartesian connector，保留真實碰撞證據，勿直接放寬 10 mm 門檻。
4. 若繼續改善杯子五指接觸，必須同時檢查手臂／物件相對姿態與 native Stage 2 權重，不能只看手指 reference 誤差。

本次刻意保留、不納入提交的既有無關變更：

- `src/ada_grasp_ctrl/pipeline/simulation_placement.py`：preview JSON tuple/list normalization。
- `tests/test_continuous_branch.py`：上述修正的測試。
- `agents/tasks/20261129-three-camera-grasp-placement-diagnosis.md`。
- `agents/tasks/ADA_Grasp_CTRL_Approach_Candidate_Retry_Agent_Prompt (1).md`。

## 本次收尾驗證

- `PYTHONPATH=src:tests MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .conda/bin/python -m unittest test_dual_mujoco_simulation test_simulation_mpc_stability test_simulation_mpc_bounds test_dual_mpc_integration -q`：47 tests，全部通過（19.878 s）；log：`/tmp/ada-handoff-20261202-focused.log`。
- `PYTHONPATH=src MPLCONFIGDIR=/tmp/ada_grasp_ctrl_mpl .conda/bin/python -m compileall -q src tests`：通過。
- `ruff check src tests script`：通過。
- `ruff format --check src tests script`：8 個既有無關檔案需格式化，411 個已符合；未混入格式重寫。本次修改的兩個 Python 檔案皆符合。
- `git diff --check`：通過。
- 未重跑已記錄失敗原因的 full suite 與 quick gate，未宣稱 release gate 通過。
