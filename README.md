# ai-image-filter

批量筛选 AI 生成图片的轻量级命令行工具:自动识别并分类以下类型的图片,按类别移入对应子目录。

针对动漫风格 AI 生成图(如 ComfyUI/Krea 输出)设计,基于 **onnxruntime + 小型 ONNX 模型**(CPU 推理,无需 GPU/PyTorch)。

## 分类标准

| 类别 | 子目录 | 判定依据 |
|---|---|---|
| 多图网格 | `04-多图网格` | 2x2/3x3 等网格布局、多栏对比图(检测分割线 + 等距分块) |
| 无人物 | `01-无人物` | 未检测到人脸/人物(纯背景、物体、风景等) |
| 多人 | `02-多人` | 检测到 2 个及以上人物 |
| 非蒂法 | `07-非蒂法` | 露脸人物经 WD14 角色标签判定 **非 Tifa Lockhart**(tifa_lockhart 标签置信度 < 阈值) |
| 结构异常 | `05-结构异常` | 人体结构畸形:单人物 3+ 手(多余肢体)、大尺寸清晰手部 6+ 指、面部严重错位 |
| 眼睛异常 | `03-眼睛异常` | 人物眼睛缺乏明显红色/暗红/黑色系瞳孔与虹膜特征(蓝/灰/白/空洞眼) |
| 无法识别 | `06-无法识别` | 图片损坏无法解码 |
| 保留(归档) | `年/月/日`(如 `2026/08/12`) | 以上均不命中且为蒂法,按**文件创建时间**归档到多层日期目录 |

**优先级**:网格 > 无人物 > 多人 > 非蒂法 > 结构异常 > 眼睛异常(多标签时取最高优先级,全部标签记录在报告中)。

**角色识别(蒂法)**:基于 WD14 danbooru 角色标签分类器(SmilingWolf MOAT ONNX,约 326MB,首次自动下载)。对检测到人脸且非多人/网格/无人的图片打分 `tifa_lockhart` 标签置信度,低于 `tifa_threshold`(默认 0.6)即判定为"不够像蒂法",归档到 `07-非蒂法`。遮脸/无脸图不参与判定(避免误伤眼罩图等)。

**人体结构畸形检测**(轻量启发式):
- **多余肢体**:单人画面检测到 3+ 只手(2+ 手时用人物检测器确认真实人数,避免误判多人场景)。
- **畸形手部**:手框足够大时,用轮廓凸包凹陷(convexity defects)数指尖;6+ 指即判定畸形。
- **面部错位**:同一脸内两只眼的垂直落差或大小比超过极端阈值才判定(容错头部倾斜与侧脸透视,且排除检测器重复框)。

**成对 JSON**:图片旁边的 `X.json` 与 `X_api.json`(ComfyUI 生成参数)会随图片一起移动;历史运行遗留的孤儿 JSON 会在启动时自动回填到图片所在目录。

## 视觉算法(轻量级)

- **人脸 / 眼睛 / 人物检测**:[dghs-imgutils](https://github.com/deepghs/imgutils) 的 YOLO 系 nano ONNX 模型(每模型约 12MB),首次运行自动从 HuggingFace 下载缓存。
- **虹膜颜色分析**:在检测到的眼睛框内,统计深色(灰度 < 130)与红色(R 通道显著高于 G/B 且亮度低于皮肤)像素的紧凑连通域或覆盖率 —— 存在即视为"有虹膜特征"。皮肤的高亮度排除了误判。
- **网格检测**:纯 OpenCV —— 在降采样图上计算梯度剖面,用中值基线找窄强峰(分割线),聚类后校验等距分块;单缝情况要求缝隙为明显亮/暗带(区分场景中的内容边缘)。

## 安装

要求:Python 3.12+,Windows/macOS/Linux。

```bash
# 使用 uv(推荐)
uv sync

# 或 pip
pip install -e .
```

## 使用

```bash
# 长程运行:分批处理,直到目录中不再有未处理图片(每批 50 张,避免一次性全量 IO)
ai-image-filter run "\\192.168.1.10\Assets\...\蒂法（Tifa Lockhart）"

# 只分类不移动(生成 _filter_report.csv 供人工审阅)
ai-image-filter run "目录" --dry-run

# 只扫描一轮后退出
ai-image-filter run "目录" --once

# 关闭日期归档(保留图留在根目录,旧行为)
ai-image-filter run "目录" --no-archive

# 查看运行进度(读取 _filter_progress.json)
ai-image-filter stats "目录"

# 按角色细分某目录(如 07-非蒂法)中的图片到各角色子文件夹
ai-image-filter subdivide "目录\07-非蒂法" --cuda-dll-dir "D:\...\torch\lib"

# GPU 推理:传 CUDA/cuDNN DLL 目录(如 ComfyUI 的 torch\lib)即可启用,
# WD14 角色判定从 ~3.8s/张 降到 ~0.1s/张,且释放 CPU
ai-image-filter run "目录" --cuda-dll-dir "D:\Comfy-Desktop\ComfyUI-Installs\ComfyUI (1)\ComfyUI\.venv\Lib\site-packages\torch\lib"
```

### 运行产物(写入目标目录)

| 文件 | 内容 |
|---|---|
| `_filter_report.csv` | 每张图片的判定结果:类别、全部命中标签、人脸数、虹膜检测、分割线位置 |
| `_filter_progress.json` | 机器可读进度(已处理数、各分类计数、最后处理文件),供外部监控 |
| `_filter.log` | 运行日志 |

## 长程运行特性

- **分批扫描**:`Path.iterdir()` 惰性迭代,每批只持有 `batch_size` 个文件路径,网络共享上不产生全量枚举的 IO 尖峰。
- **断点续跑**:已移动的文件自然不会再处理;重启进程即从剩余文件继续。
- **幂等**:每文件每轮仅处理一次(内置已见文件名集合)。
- **容错**:网络抖动自动退避重试;单文件解码/分析失败隔离为"无法识别",不影响批次。
- **空轮终止**:连续两轮无文件移动(含间隔复查)即判定完成,期间新到达的文件会被处理。

## 调参

所有阈值集中在 `src/ai_image_filter/config.py`(pydantic 模型),常用项:

| 参数 | 默认 | 说明 |
|---|---|---|
| `batch_size` | 50 | 每批文件数(CLI `--batch-size`) |
| `max_dim` | 800 | 分析图像最大边长(越小越快,小脸检测变弱) |
| `face_conf_threshold` | 0.35 | 人脸检测置信度 |
| `eye_conf_threshold` | 0.15 | 眼睛检测置信度(低值提升小脸召回) |
| `iris_dark_v` | 130 | 虹膜"深色"灰度上限 |
| `iris_red_ratio_g` | 1.1 | 虹膜"红色"的 R/G 比值下限 |
| `grid_gap_lum_diff` | 15 | 单缝网格判定的缝隙亮度差(中位数) |

## 开发

```bash
uv run pytest          # 测试(合成图像,确定性)
uv run ruff check .    # 代码质量
uv run basedpyright src # 类型检查
```

模型权重:首次运行从 [HuggingFace](https://huggingface.co/deepghs) 下载缓存;离线运行请设置 `HF_HUB_OFFLINE=1`。
