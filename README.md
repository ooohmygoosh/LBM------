# case-driven 动态 AMR-LBM 原型

本项目现在采用“一个仿真 case 一个 Python 文件”的结构。用户通常只需要编辑：

```text
cases/cylinder_amr_case.py
```

即可配置几何、初始条件、边界、AMR 阈值、运行参数、后处理和实时窗口样式。不建议为了调整算例参数直接修改 solver 核心。

## 文件结构

```text
run_case.py              # 命令行入口，动态加载 case
dynamic_amr_lbm.py       # D2Q9/BGK/AMR/subcycling/prolongation/restriction/regrid
config_models.py         # 配置 dataclass
boundaries.py            # TYPE_F/TYPE_S/TYPE_E、周期和 bounce-back 边界
postprocess.py           # composite 场、完整网格线、静态图片保存
live_viewer.py           # 通用 LiveAMRViewer
cases/
  __init__.py
  cylinder_amr_case.py   # 圆柱绕流 case
tests/
  ...
```

## 安装依赖

```bash
pip install numpy matplotlib pytest
```

Windows 上也可以使用：

```bash
py -3.11 -m pip install numpy matplotlib pytest
```

## 运行测试

```bash
pytest -q
```

或：

```bash
py -3.11 -m pytest -q
```

## 运行 case

实时运行：

```bash
python run_case.py --case cases/cylinder_amr_case.py --live
```

启动后暂停：

```bash
python run_case.py --case cases/cylinder_amr_case.py --live --start-paused
```

无窗口运行并保存最终图：

```bash
python run_case.py --case cases/cylinder_amr_case.py --headless --steps 1000 --save-final output/cylinder_open.png
```

覆盖显示字段：

```bash
python run_case.py --case cases/cylinder_amr_case.py --live --field speed
```

## 输出文件

无窗口模式保存：

- `output/cylinder_open.png`：composite 流场、solid 几何、coarse 网格、fine 网格和 block outline。
- `output/cylinder_open_mesh.png`：白色背景 mesh 结构图，包含全域 coarse 网格、active FineBlock 内部 fine 网格、block outline 和 solid 几何。

## case 文件包含什么

`cases/cylinder_amr_case.py` 包含：

- 几何参数和 `is_solid(x, y)`
- 初始宏观场 `initialize_macroscopic(x, y)`
- 入口速度函数
- 边界 flags 配置函数
- AMR 细化指标函数
- mandatory refinement 函数
- `SimulationCase` 对象

solver 只通过 `SimulationCase` 的 `domain`、`physics`、`amr`、`runtime`、`render` 和 `hooks` 获取信息，不导入具体 case。

## 实时窗口快捷键

- `Space`：暂停 / 继续
- `N`：单步推进
- `R`：重置
- `Q`：退出
- `Escape`：退出
- `V`：显示涡量
- `U`：显示速度大小
- `P`：显示密度扰动

窗口按钮：

- Pause / Resume
- Step
- Reset
- Quit

## 当前限制

- 当前仅 D2Q9。
- 当前仅 BGK collision。
- 当前默认最多两层：L0 coarse + L1 FineBlock。
- `TYPE_E` 是简化平衡态边界，不是严格无反射边界。
- 当前是 Python 研究原型，性能有限。
- 尚未实现 GPU。
- 尚未实现多 GPU。
- 尚未实现生产级复杂几何边界。
- 尚未实现严格 coarse/fine refluxing。

下一步最值得改进的是 coarse/fine 界面的严格通量匹配或 refluxing，以降低长时间尾流穿越 AMR 界面时的质量和动量误差。
