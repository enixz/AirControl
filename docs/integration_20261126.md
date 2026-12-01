# 本地与 GitHub 合并记录（2026-11-26）

以 `D:\airControl` 为基础，工作分支 `codex/integrate-local-github`。本次只在本地合并、验证和提交，不推送、不创建 Release。

## 来源与取舍

| 来源 | 合并前状态 | 处理 |
| --- | --- | --- |
| `D:\airControl` | `f3f664e`，相对 GitHub 有 19 个独有提交 | 全部保留，包括主手连续性、捏合状态机、预测手防误清屏、影子 ZOOM、DirectML 串行门和云端功能的后续修复 |
| GitHub `master` | `e20f4c4`，相对上述本地分支有 3 个独有提交 | 合并 README 与六张示意动图更新，接受移除旧个人演示 GIF 的改动 |
| `D:\AC-trae` | `e81686b` 是基础分支的祖先，无独有已提交代码 | 不覆盖新实现；迁入未提交的多手诊断脚本、两个 BAT 和 8 月 25 日交接增补 |
| `airControl` 未提交的 `main_ui.py` | 打包自检仍检查旧配置路径 | 保留修复，与 spec 中 `config.defaults.json` 一致 |

两个诊断脚本放在 `scripts/`，支持显式录像目录、CLI 帮助及清楚的错误信息；异常时释放资源并恢复临时 crop 参数。三个姿态录制/对比 BAT 改为相对仓库路径，优先使用本仓库 `.venv`。标准自检 BAT 的旧根目录脚本路径也已修正。

历史实验数据只表示当时样本结果，未被当作当前版本验收。默认引擎仍为 `mediapipe`，自动切换与影子 ZOOM 默认仍关闭；个人运行配置不因此改变。

## CI 修复

- 修复全部 98 项既有 Ruff 问题，保留规则和全仓库检查；复用了本地既有纯 lint 补丁，未引入另一 MoMA 分支的产品默认值。
- CI 为 Python 3.10 / 3.12 创建隔离虚拟环境，避免 runner 预装 `pipx` 对 `packaging` 的要求污染项目 `pip check`，无需升级已验证依赖锁。
- 编译范围明确覆盖 `app`、`scripts`、`tests`、`experiments`、`build.py`，不再遍历虚拟环境和构建产物。
- 增加实验回归测试步骤；历史快照测试使用 `tmp_path` 生成合法快照，保留完整性与异常恢复检查，不依赖开发机私有旧产物。
- 文件哈希改用分块 SHA-256，兼容 Python 3.10；新增空文件、短内容、跨块内容回归，保持大录像处理内存有界。

## 验证

- 原开发环境：应用测试 741 passed、1 skipped、195 subtests passed；实验测试 56 passed。
- 全仓库 Ruff、源码编译、`selftest.bat --only lint`、诊断 CLI 帮助与错误路径通过。
- 隔离源码目录的 Windows 构建成功；EXE FileVersion / ProductVersion 均为 `1.4.0`，`--self-test` 退出码为 0。
- 使用 Python 3.12 干净环境的最新开发依赖再次构建并完成 EXE 自检，退出码仍为 0。
- 构建包包含 `config.defaults.json`，不包含个人 `config.json` 或可选 `hand_yolov8n.onnx`；原 `build/`、`dist/` 未被覆盖。
- Python 3.10.7 / 3.12.1 干净环境均安装成功，`pip check`、Ruff 0.17.6、编译检查通过；各自应用测试 741 passed、1 skipped、195 subtests passed，实验测试 59 passed。
- 唯一跳过项需要可选的 yolov8n-pose 等模型；未跳过已有的模型无关回归测试。应用测试覆盖率为 60%。

GitHub 上的 CI 不会被本次本地工作触发；在线状态仍是此前运行结果，需日后获准推送后才会重新运行。

## 备份与保留的本机文件

- 原始提交保存在本地分支 `codex/backup-before-integration-20261126`。
- 两份工作区修改的补丁、Git 引用和小体积未提交文件备份在 `artifacts/integration-backup-20261126/`。
- `D:\AC-trae` 保持原样；12 张诊断 JPG 与历史 JSON 另存 `artifacts/person_pose_multihand/reference-20260825/`。
- 个人 `config.json` 保持原始内容、留在提交外；旧 `AirControl-1.4.0-win64.zip` 和 `docs/project.json` 也不纳入提交。
- 测试日志、覆盖率和隔离构建位于忽略的 `artifacts/`。

摄像头、远距连续手感与影子 ZOOM 的实机验收仍需按现有验收文档另行完成。本次没有提高版本号或启用实验默认项。
