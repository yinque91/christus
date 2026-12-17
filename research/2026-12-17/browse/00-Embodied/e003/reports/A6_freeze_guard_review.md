# A6 冻结机制审查

日期：2026-10-31
范围：`src/experiments/run_e003.py` 正式入口

## 1. 实现的校验

正式模式（`--mode formal`）依次检查：

1. **禁止 CLI 覆盖**：`seeds/episodes/train-maps/test-maps/tasks/action-mask/features/alpha/tag/outdir` 任一非空即拒绝；
2. **批准文件存在**：`manifests/formal_approval.json`；
3. **批准文件内容**：必须含 `approver`、`approved_at`、`config_sha256`、`preregistration_sha256`、`stats_sha256`、`environment_sha256`、`source_sha256`；缺字段拒绝；
4. **哈希一致**：批准文件中的配置、预注册、统计脚本、环境清单哈希必须与当前文件一致；逐文件比对全部源码 SHA-256；任何不匹配拒绝；
5. **环境清单**：`manifests/environment_manifest.json` 参与哈希（`environment_sha256`），环境记录变化会阻止运行；
6. **运行记录**：`manifests/run_records/<run_id>.json` 初始 `status=started`；正常结束改为 `completed` 并写 `completed` 时间；异常改为 `failed` 并写 `failed` 时间与错误类型；中断不会留下“成功”记录。

## 2. 已实测

- 无批准文件：`REFUSED: formal mode is blocked ...`（退出码非 0）；
- 带 `--seeds 1`：`REFUSED: formal mode forbids CLI overrides: ['seeds']`；
- 缺批准文件字段 / 哈希不匹配的路径已在代码中实现，测试覆盖了前两项（`test_formal_guard_refuses*`）。

## 3. 未创建的文件（明确）

- `manifests/formal_approval.json`：**未创建**；
- `manifests/run_records/`：**未创建**（无正式运行）；
- 旧的 `freeze_hashes.json` 机制已被批准文件内嵌哈希取代，不再要求该文件。

## 4. 仍需注意

- 批准文件的 `source_sha256` 必须与批准时刻的 `manifests/source_manifest.json` 完全一致；任何代码改动（包括注释）都会导致拒绝；
- 环境清单包含 Python 版本与依赖可用性；换机器或升级 Python 需重新批准；
- `run_records` 里的 `completed` 只在 `main()` 正常返回后写入；若进程被强杀，记录停留在 `started`，可通过 `status != completed` 识别为中断。
