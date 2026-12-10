# Iris 分类器可视化项目

本项目使用 Matplotlib 展示 Iris 鸢尾花分类器的预测区域、类别概率、三维决策边界和概率探针。项目包含 Task 1–3 的六张核心图，以及 Task 4 的“决策平面与概率探针叠加”拓展图。

## 运行环境与实测版本

以下版本是在本次运行验证中检测到的版本。项目已在该环境下运行 `python main.py --completed`，七张图均成功生成，且未发现未完成的绘图调用。

| 项目 | 实测版本 |
| --- | --- |
| 操作系统终端 | Windows PowerShell |
| Python | 3.14.0 |
| NumPy | 2.5.5 |
| Matplotlib | 3.11.2 |
| scikit-learn | 1.9.1 |
| Pillow | 12.3.0 |

实测验证集准确率：逻辑回归为 **0.911**，随机森林为 **0.956**。结果来自固定的分层训练/验证划分（`random_state=42`）；更换数据、代码或依赖版本后，结果可能不同。

## 项目结构

```text
project2-visualization-student/
├── main.py                 # 数据划分、模型训练和图表生成入口
├── tasks.py                # Task 1–3 绘图及 Task 4 拓展
├── requirements.txt        # Python 依赖及版本范围
├── data/
│   ├── learning_history.csv
│   └── learning_states.npz
├── task-sources/           # 各任务的讲义 PDF
└── outputs/                # 程序生成的图片
```

## 安装

在 PowerShell 中进入项目根目录，然后创建并启用虚拟环境：

```powershell
cd "项目所在路径\project2-visualization-student"
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

如果已使用项目目录外的 Python 环境，可跳过虚拟环境创建和启用步骤。依赖也可以直接通过 `python -m pip install -r requirements.txt` 安装。

## 依赖清单

依赖范围由 `requirements.txt` 指定：

| 依赖 | 版本范围 | 用途 |
| --- | --- | --- |
| NumPy | `>=1.26,<3` | 数组和网格计算 |
| Matplotlib | `>=3.6,<4` | 绘制并保存图表 |
| scikit-learn | `>=1.3,<2` | Iris 数据、标准化和分类模型 |
| Pillow | `>=10,<13` | 图像处理依赖 |

## 运行

在项目根目录运行：

```powershell
python main.py --completed
```

程序会在 `outputs/` 目录生成以下图片：

1. `logistic_regions.png`：逻辑回归分类区域
2. `logistic_probabilities.png`：逻辑回归三类概率图
3. `forest_regions.png`：随机森林分类区域
4. `forest_probabilities.png`：随机森林三类概率图
5. `boundary_3d.png`：二分类模型的三维决策平面
6. `probability_3d.png`：三维空间中的 Virginica 概率探针
7. `extension_boundary_probability_3d.png`：决策平面与概率探针叠加图（Task 4）

图片默认写入当前工作目录下的 `outputs/`。如需指定输出目录，可运行：

```powershell
python main.py --completed --out results
```

`--completed` 会在必需绘图函数仍未完成时返回非零退出状态。

## 方法说明

- Task 1 使用花瓣长度 `x₃` 和花瓣宽度 `x₄`（单位：厘米）比较逻辑回归与随机森林。数据按物种分层划分为 105 条训练数据和 45 条验证数据；标准化器只在训练数据上拟合，再用于验证数据和预测网格。
- Task 2 和 Task 3 使用萼片宽度 `x₂`、花瓣长度 `x₃`、花瓣宽度 `x₄` 三个特征，单位均为厘米。二分类模型使用全部 100 条非 Setosa 样本拟合。
- Task 3 和 Task 4 按模型的 `classes_` 查找 Virginica 对应的概率列，并将概率颜色范围固定为 0–1。
- Task 4 将二分类决策平面与三维概率探针放在同一视图中，便于同时观察分类边界和模型置信度的空间变化。

## 复现说明

训练/验证划分使用 `random_state=42`，随机森林使用 `random_state=42`。使用相同数据和代码时，结果应可复现。提交前请检查生成图的坐标轴、单位、图例和颜色说明，并将六张核心图及拓展图纳入实验报告。
