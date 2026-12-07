# mecanum-dualrate-sim

麦轮（Mecanum）底盘**双速率同步控制**仿真器。

同一个底盘上如果两个驱动回路的采样/执行速率不一致，会引入同步误差。这个项目把这件事单独拿出来做成一个可配置的仿真工具：内置底盘动力学、执行器饱和、通信延迟与丢帧、编码器偏差，可以对比不同同步策略在相同随机种子下的表现。

纯数值仿真，无硬件依赖。

## 能做什么

- 麦轮底盘运动学 + 执行器动力学（含转矩限幅、转速量化、打滑）
- 双速率回路：控制周期与执行周期可分别配置
- 通信扰动注入：延迟、丢帧、共模编码器偏移
- 多种同步策略 / 基线控制器对比，配对随机种子设计
- 统计分析与图表一键生成

## 快速开始

```bash
pip install numpy scipy pandas matplotlib
cd src
python run_campaign.py          # 跑主实验
python analyze.py               # 统计汇总
python make_figures.py          # 出图
```

单个模块可以直接 import：

```python
from mecanum_sim_v9 import Params, run_trial
p = Params(omega_nom_max=165.0)
```

## 目录

```
src/
├── mecanum_sim_v9.py       # 核心模型与参数
├── diff_drive_sim.py       # 差速底盘对照模型
├── run_campaign.py         # 批量实验入口
├── run_e1_e0.py            # 步长/确定性自检
├── run_gain_sweep.py       # 参数扫描
├── run_orig_err.py         # 误差分解
├── run_fix_*.py            # 各类专项实验脚本
├── analyze.py              # 统计分析
└── make_figures.py         # 绘图
```

## 说明

- 所有实验由 `trial seed` 驱动，相同种子结果可复现。
- 默认参数是演示值，不代表任何具体实物平台。
- 结果全部为仿真数据，不含实测。

## License

MIT
