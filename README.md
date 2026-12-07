# 基于行为克隆的 Fetch 机械臂目标到达实验

本项目在 MuJoCo 的 `FetchReach-v4` 环境中训练七自由度机械臂，使末端执行器到达随机生成的三维目标点。专家控制器提供示范动作，多层感知机通过行为克隆（Behavior Cloning，BC）学习控制策略。部署时，网络在每个控制步读取新的位置误差并输出动作。

## 1. 配置运行环境

在 macOS 终端进入包含 `fetchreach_bc.py` 的项目目录。以下命令使用 Python 3.11 和 CPU。首次运行时创建虚拟环境：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

提交包中包含 `requirements.txt`，使用其中记录的实际环境版本：

```bash
python -m pip install -r requirements.txt
```

也可使用以下参考组合安装依赖。已跑通实验的电脑可直接激活原有虚拟环境，跳至第 2 节。

```bash
python -m pip install "mujoco==3.3.3" "gymnasium==1.2.1" "gymnasium-robotics==1.4.1" numpy scikit-learn matplotlib joblib imageio imageio-ffmpeg
python -m pip check
```

## 2. 复现实验

在项目目录的终端中依次执行：

```bash
# 检查仿真环境，并运行一个专家控制回合
python fetchreach_bc.py check

# 采集专家轨迹、训练 BC 模型、在独立目标上评估三种策略
python fetchreach_bc.py collect --episodes 200
python fetchreach_bc.py train --epochs 60
python fetchreach_bc.py evaluate --episodes 100
```

默认采集配置为 200 条轨迹，每条 50 步，共 10,000 个状态和动作样本。脚本按整条轨迹划分训练集与验证集（80% / 20%），保存验证集动作均方误差最低的模型。测试时，随机、专家和 BC 策略使用同一组 100 个测试种子（100000 至 100099），便于在相同目标上比较。

已有训练好的 `outputs/bc_model.joblib` 时，可直接运行评估、演示或视频导出。重新采集、训练和评估会覆盖对应的同名输出文件。

## 3. 演示与视频导出

在 Mac 上使用虚拟环境中的 **python** 启动 Gymnasium 渲染窗口。此项目已使用以下命令成功打开实时演示：

```bash
python fetchreach_bc.py demo --episodes 5
```

将 10 个目标的演示合并导出为一个 MP4，然后检查播放效果和大小：

```bash
python fetchreach_bc.py video --episodes 10
open outputs/demo.mp4
stat -f '%z bytes' outputs/demo.mp4
```


## 4. 策略与评价方法

- **输入**为目标位置减去当前末端位置得到的三维误差，按 0.15 m 归一化。
- **专家动作**为位置误差（单位 m）乘以 8，再逐轴限制在 [-1, 1]。动作的第四维是夹爪控制量，在本任务中固定为 0。
- **学习策略**使用 3 → 64 → 64 → 3 的全连接网络，两个隐藏层使用 ReLU。优化器为 Adam，学习率为 0.001，批大小为 128。
- **最终成功率**统计最后一步末端与目标距离小于 0.05 m 的回合比例。**曾到达比例**统计回合内至少一次进入该范围的比例，包含初始状态。

## 5. 实验结果

以下数据取自本次实验的 `summary.json`。表中距离由米换算为毫米，标准差按各回合的最终误差计算。

| 策略 | 测试回合数 | 最终成功率 | 曾到达比例 | 最终误差均值 ± 标准差（mm） |
|---|---:|---:|---:|---:|
| 随机策略 | 100 | 2% | 25% | 220.323 ± 88.060 |
| 专家策略 | 100 | 100% | 100% | 1.808 ± 4.431 |
| 行为克隆 | 100 | 100% | 100% | 1.734 ± 4.454 |

在这 100 个测试目标上，行为克隆策略复现了专家的到达成功率，平均最终误差约为 1.7 mm。

## 6. 输出文件

所有输出均写入脚本所在目录下的 `outputs/`。

| 运行阶段 | 生成文件 | 内容 |
|---|---|---|
| collect | `demonstrations.npz` | 状态、专家动作、轨迹编号 |
| train | `bc_model.joblib` | 验证误差最低的策略模型 |
| train | `training_loss.csv`、`training_loss.png` | 各轮训练与验证 MSE 及其曲线 |
| evaluate | `evaluation.csv` | 各策略在每个测试回合的最终误差与成功标记 |
| evaluate | `summary.json`、`evaluation.png` | 汇总指标、成功率对比及平均距离曲线 |
| video | `demo.mp4` | 训练完成的 BC 策略演示视频 |


