# DriveAvatar-GS

**基于街景 3D Gaussian Splatting 与个性化数字人的行人遮挡场景生成及感知评测原型。**

将双目街景重建为可复用的三维背景，把已有 SMPL-H 人体高斯接入步行动作，在车辆遮挡区域生成行人序列，导出完整 / 可见标签，并分析检测器的失败条件。

[可视化结果](docs/可视化结果.md) · [业务场景与技术流程](docs/业务场景与技术流程.md) · [复现指南](docs/复现指南.md) · [实验报告](docs/实测报告.md) · [个人高斯步行接入](docs/个人高斯步行接入.md)

![个人高斯人物在两段重建街景中步行](docs/assets/walking.gif)

左侧为个人高斯人物的步态近景，右侧为同一人物在两段重建街景中的同步回放。[30 fps MP4](docs/assets/walking.mp4) · [高清静帧](docs/assets/preview.png) · [步态相位](docs/assets/gait_phases.png)。GIF 为便于网页展示的约 10 fps 预览，30 fps 是视频播放设置。

## 要解决什么问题

在行人被停放车辆遮挡的场景中，感知团队需要知道：**行人露出多少时开始被检出？距离和输入裁剪方式如何影响漏检？同一地点能否重复生成可对比的测试样本？**

实拍可以提供真实案例，但难以反复控制人物身份、出场位置和运动时序。本项目把重建街景与可驱动人物拆成可复用资产，支持离线构造场景、输出标签和诊断失败。重建深度还用于语义候选标注与复核排序，探索同一份三维背景在数据生产中的复用方式。

|使用环节|项目中的处理|交付物|
|---|---|---|
|重建场景资产|双目估深、官方位姿对齐、3DGS 训练与留出评测|场景模型、RGB / 深度 / 透明度缓存、质量指标|
|准备数字人资产|读取已有 PhysHO 人体高斯，映射 SMPL-H 步态，估计支撑脚位移|人体中间资产、逐帧姿态、根位移和来源记录|
|生成遮挡样本|配置背景、起始深度、朝向和水平放置位置|视频、完整 / 可见掩码、边框、可见率和相机参数|
|诊断感知弱点|冻结检测器，比较整图和窗口布局，按距离及可见率分桶|命中统计、耗时对照、失败案例|
|安排标注复核|跨帧语义融合，用熵与分歧为图块排序|候选标签、复核队列、固定预算的错分召回|

这是面向自动驾驶数据生产与离线感知验证的个人研究原型，业务场景用于说明用途；当前没有企业部署或车辆闭环验证。

## 技术流程

```mermaid
flowchart LR
    A[双目图像 / 标定 / 官方位姿] --> B[SGBM 深度与点云初始化]
    B --> C[街景 3DGS 训练]
    C --> D[RGB / 深度 / 透明度]
    P[已有 PhysHO 人体高斯] --> Q[SMPL-H 步态与根位移]
    Q --> R[人体高斯中间资产]
    D --> S[地面对齐与深度遮挡合成]
    R --> S
    S --> T[视频 / 完整及可见标签]
    T --> U[冻结检测器与失败分桶]
    D --> V[跨帧语义融合]
    V --> W[候选标签与复核队列]
```

背景与人体分别渲染，使用期望深度和透明度进行遮挡合成；尚未实现背景与人体的联合高斯排序。背景采用已知相机位姿，本项目不估计相机轨迹。各模块的坐标、公式、数据接口和业务取舍见 [技术流程文档](docs/业务场景与技术流程.md)。

## 当前已完成

|模块|已验证结果|实验范围|
|---|---|---|
|街景重建|base → plus：LPIPS **0.2472 → 0.1961**；同点数 dense 为 **0.2032**|00 / 03 / 05 三段，9 组训练；每段 80 个训练时刻、20 个留出时刻|
|语义候选标注|新增 02 段道路 / 人行道两类平均 IoU **57.58% → 58.57%**|单帧 A → 深度检查融合 C；边界 F1 同时下降，详见消融|
|复核排序|02 段复核前 10% 图块，错分像素召回 **38.58% → 48.51%**|固定同一份 C 错分图，比较单帧熵与融合熵 + 分歧|
|个人高斯步行|**54,632** 个人体高斯；**4 段 × 136 帧 = 544 帧**|2 街景 × 2 起始深度；同一人物与步态，逐段视频 / 掩码校验通过|
|检测输入布局|合成样本命中 **53 → 517 / 1,440 帧**；真实抽查 **13 → 64 / 104 实例次**|冻结 SSDLite320，整图 → 四窗口；合成数据来自早期 CesiumMan 分支|
|结果重载|10 个场景模型、200 张留出渲染与缓存的 8 位 RGB 一致|验证保存 / 重载一致性|

**上述结果来自不同实验，不能互相替代。** 检测统计尚未在最新个人高斯步行数据上重跑；真实抽查是定向选样，不是官方 AP。项目没有训练“真实 + 合成”检测器，也没有验证数据增广提升。

![个人高斯步行的合成图像与完整、可见标签](docs/assets/occlusion_labels.png)

从被车辆遮挡到逐步露出：橙色与绿色共同表示完整人体，绿色表示当前可见部分。图中比例直接取自对应帧的标签元数据。

重建对照、深度、复核曲线、失败案例和指标来源统一放在 [可视化结果](docs/可视化结果.md)，完整口径见 [首轮实验](docs/实测报告.md) 与 [新增路段及消融](docs/第二轮与上手实验.md)。

## 代码结构

```text
src/
  street.py / fit.py         双目预处理、点云与场景高斯训练
  fusion.py / lesson.py      语义融合、复核排序与队列检查
  physho_avatar.py           个人高斯人物渲染、街景放置、标签和校验
  body.py / sim.py           公开 CesiumMan 人物与早期批量场景分支
  detect.py / real.py        冻结检测器、合成与真实抽查
  speed.py / verify.py       输入布局计时与结果一致性检查
tools/
  walk_motion.py            SMPL 到 SMPL-H 映射、步态循环与根位移
  export_physho.py           外部 PhysHO 资产导出
  preview_walk.py            人物近景与街景同步预览
docs/
  assets/                   GitHub 可直接显示的精选图片、GIF 与视频
  results/                  精选实验 JSON 与重载 / 步行校验记录
```

## 使用与复现

查看本页和结果图库不需要数据或 GPU。运行实验需要 Linux、NVIDIA CUDA 环境、按用途获取的 KITTI-360 数据及模型权重；个人数字人分支另需已有的 PhysHO 人物资产和 SMPL-H 模型。

```bash
git clone https://github.com/niuyaya1111/DriveAvatar-GS.git
cd DriveAvatar-GS
# 按复现指南准备环境、数据和权重后，检查已有实验产物：
source env.sh
python src/check.py
python src/verify.py --audit-only
```

Git 不包含数据集、人体检查点、SMPL-H 模型和完整 `runs/`。仅克隆代码时，上述产物检查不会通过；从零运行、最小场景实验及个人数字人接入见 [复现指南](docs/复现指南.md)。完整 `run.sh` 覆盖早期公开人物实验与第二轮评测，个人步行分支使用独立入口。

## 当前限制与下一步

- **人物与场景覆盖：** 个人步行目前只有一个身份、两段固定机位街景；新姿态裤腿局部仍有拖影，缺少真实阴影和完整碰撞 / 接触求解。
- **遮挡精度：** 期望深度合成会受背景几何误差和半透明边缘影响，需要检查接触区域及遮挡轮廓。
- **评测闭环：** 下一步先在个人步行样本上重跑冻结检测器，输出相同口径的遮挡分桶，再扩展身份、路线和独立真实测试集。
- **增广有效性：** 后续对比真实、真实 + 二维贴图、真实 + 三维合成三组训练，以独立真实集指标检验收益；当前结论止于场景生成与离线诊断。

学习材料：[跟着代码学](docs/跟着代码学.md) · [第一周学习与早期接入记录](docs/个性化数字人接入与后续计划.md)。早期动作回放已归档，当前人物入口为步行版本。

## 数据与上游

- [KITTI-360](https://www.cvlibs.net/datasets/kitti-360/)：[数据申请](https://www.cvlibs.net/datasets/kitti-360/download.php)、[标定与位姿格式](https://www.cvlibs.net/datasets/kitti-360/documentation.php)。使用与再分发遵循其条款。
- [gsplat](https://github.com/nerfstudio-project/gsplat)、[SegFormer B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024)、[Torchvision SSDLite](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html)、[LPIPS](https://github.com/richzhang/PerceptualSimilarity)。
- 个性化分支复用已有 PhysHO 训练人物及 SMPL-H 模型；本仓库提供资产适配与街景合成代码，不分发上游检查点、模型和原始人物数据。步态来自现有 `walking.npy`，源采集与原帧率未核实，30 fps 为选定回放速度。
- 早期公开人物使用 [CesiumMan](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan)，© 2017 Cesium，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目改变颜色、尺寸、动作时序并重采样为高斯，Cesium 标识声明见上游。

实现和首轮复验使用 Codex 辅助；人物学习资产来自已有独立项目。实验范围与实现归属见各阶段记录。
