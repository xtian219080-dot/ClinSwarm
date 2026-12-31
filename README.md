# Helix • Luma (`ClinSwarm Studio v0.1`)

> **动态心电图极简美学 + 人类主权掌控的可进化蜂群微内核**

## 核心设计

1. **60fps 荧光余辉动态心电图（HTML5 Canvas）双态无缝变形**
   - **初始静息态（Hero State）**：深空黑曜石暗室荧光显微基调（`#0A0D12`），支持一键切换「洁净晨光白」浅色模式；屏幕中央呈现平稳窦性 P-QRS-T 荧光波形。
   - **任务激发态（Active Morph State）**：发起刺激瞬间以 `cubic-bezier(0.22, 1, 0.36, 1)` 弹簧动效丝滑缩略泊入顶部中央「生命体征灵动岛（Vital Pill）」，实时映射并发心率、木桶慢节点（琥珀金 `#FBBF24`）与硬熔断告警（珊瑚红 `#FB7185`）；点击灵动岛可展开多导联电位监控。
2. **载玻片交付台 & 可收纳 Luma 光学突触抽屉**
   - 主屏 C 位只呈现 **1 份提纯后的最终成品**，拒绝多模型原始废话堆砌。
   - 右上微光胶囊默认收纳，展开后呈现有机贝塞尔活体突触图谱（点击节点直接生成修剪/替换提案）、代际演化滑块（`Gen 1 -> Gen N` 一键回滚）、优缺点体检单、主治医师医嘱台、教学病例库收割与 `mlx-lm` LoRA 规培触发器。
3. **三条绝对工程红线（代码层硬执行）**
   - **血脑屏障（BBB）物理隔离**：`data/mem_private.json` 永不拼接至任何云端 API 请求，出境前自动执行指纹脱敏与硬断言。
   - **ATP 预算硬熔断（`BUDGET_LIMIT`）**：默认单次红线 `¥0.05`，达到阈值立即切断后续云端并发调用。
   - **人类主权进化闭环**：系统体检与模型推演绝不静默覆盖 `data/rules.json`，所有改动必须生成带 Diff 的「进化提案单」，经人类点击「批准上线」后生效，并保留完整版本时光机。

## 目录结构

```text
ClinSwarm/
├── run_studio.py                  # 一键启动入口 (http://127.0.0.1:8765)
├── studio_app.py                  # FastAPI + SSE 实时推流后端
├── requirements.txt               # Python 依赖
├── kernel/
│   ├── config.py                  # 物理保险丝、BBB 锁、算力节点与进化权限配置
│   ├── memory.py                  # BBB 双轨记忆引擎 (mem_private.json / mem_shared.json)
│   ├── doctors_adapter.py         # 自动复用本地 doctors.py (call_doctor) + Apple MLX 探测降级
│   ├── router.py                  # 稳态蜂群路由：硬熔断、超时降级、BBB 过滤与 SSE 推流
│   ├── plugin_loader.py           # 热插拔插件扫描加载器 (plugins/*/plugin.py)
│   └── evolution.py               # 人类主权提案 Diff/审批/回滚 + 病例库 + MLX LoRA 触发
├── plugins/
│   ├── contract_coder/plugin.py   # 契约并发写码 + 语法联调插件
│   └── bbb_memory/plugin.py       # 双轨血脑屏障记忆管理插件
├── static/
│   └── index.html                 # Helix • Luma 单页旗舰极简前端
├── data/                          # 运行时数据（mem_private.json 已列入 .gitignore）
└── tests/
    └── test_self_check.py         # 自动化工程红线自检套件
```

## 快速启动（本机 Mac `~/ClinSwarm/` 无缝复用 `.env` 与 `doctors.py`）

仓库的 `.gitignore` 已忽略 `.env` 与 `data/mem_private.json`，不会覆盖你本机已有的密钥与 `doctors.py`。

```bash
# 1. 安装依赖（使用本机 Python 3.14）
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 -m pip install -r requirements.txt

# 2. 一键启动 Helix • Luma Studio（自动打开 http://127.0.0.1:8765）
/Library/Frameworks/Python.framework/Versions/3.14/bin/python3.14 run_studio.py
```

## 运行自动化红线自检

```bash
pytest -v tests/test_self_check.py
```
