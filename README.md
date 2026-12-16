# DriveAvatar-GS｜从双目街景到车后行人

**第二轮入口** · [15 分钟上手、消融表和两版简历](docs/第二轮与上手实验.md) · [复核与遮挡曲线](runs/v2/curves.png) · [复核反例](runs/v2/example.png)

**个人数字人步行版** · [自己的高斯人物 + 步行动作：运行与说明](docs/个人高斯步行接入.md)。54,632 个人体高斯由步态驱动，在两段街景中行走并从车后穿出；30 fps，抛掷回放已退出当前入口。[步行演示](runs/personalized/walk_preview_v3/walking.mp4)。

面向卓驭 3D 稠密重建与数据闭环岗位的个人研究原型。使用 KITTI-360 官方位姿，不估计相机轨迹。背景用 gsplat 真正训练，人体可选 CesiumMan 蒙皮资产或自己的 SMPL-H 高斯人物，原检测实验权重冻结。建议打开 [实测报告](docs/实测报告.md) 和 [跟着代码学](docs/跟着代码学.md)，再看 [84 秒演示](runs/show/DriveAvatar.mp4)。

## 先看现成结果

在 172.31.233.6 的终端：

```bash
cd /data1/liuyading/xiangmu/DriveAvatar-GS
source env.sh
python src/lesson.py --seq 02 --top 128
python src/check.py
python src/verify.py --audit-only
cat runs/03/plus/fusion.json
ls runs/show
```

|位置|内容|
|---|---|
|src/street.py → src/fit.py|左右匹配、SegFormer 缓存、点云、高斯训练与留出评测|
|src/fusion.py|目标反投影、概率融合、A/B/C/D 消融、复核图块坐标|
|src/body.py → src/sim.py|glTF 关节、表面高斯、局部路面、合成与掩码|
|tools/walk_motion.py → tools/export_physho.py → src/physho_avatar.py|个人高斯、SMPL-H 步态、支撑脚位移、完整协方差与球谐外观、街景步行|
|src/detect.py、src/real.py|冻结 SSDLite，整图与固定窗口对照，另测真实抽样|
|runs/00、03、05|street.npz；base/dense/plus 各有 model.pt、views.npz、scores.json。plus 下 A–D.npy 顺序为 20 个留出帧，类别 0/1/2|
|runs/sim/每段|rgb.mp4、meta.json、mask.npz、pred.json。mask 用 np.unpackbits(...,axis=-1) 解成 [60,2,188,704]，通道依次完整、可见。框为 xyxy，右下不含|
|runs/sim/audit.json、runs/real.json|按视频汇总、未匹配候选和真实抽样计数|
|runs/02、runs/v2/|新增路段 02 仅训练 plus；v2 下有各段消融、排序、五种布局计时及重载检查|
|runs/show/|演示、重建、深度、复核、失败帧、人体局部图|

## 复现

已有机器直接用项目 .venv；其 base.pth 只读引用 /data1/liuyading/miniconda3/envs/sam2/lib/python3.10/site-packages，新增包在项目内。删除或改变这个基础环境可能影响运行。新机器可在干净代码目录运行 bash tools/setup.sh 独立安装；要求 Linux、Python 3.10、CUDA 编译工具链、Noto Sans CJK、unzip。env.sh 针对 4090 / CUDA 12.8，其他卡改架构与路径。PyTorch 2.5.1+cu121 / torchvision 0.20.1+cu121 / gsplat 1.5.3。新机脚本未在第二台机器验证；LPIPS 首次运行需要 AlexNet 权重。服务器已经有缓存。

```bash
# 仅新环境第一次执行。KITTI-360 需本人按官方入口登记并满足用途条件
bash tools/setup.sh
bash tools/download.sh
# 服务器已有全部输入。先看共享 GPU 空闲情况，指定一张空闲卡
nvidia-smi
GPU=6 bash run.sh
```

run.sh 会覆盖同名实验结果。保留原结果可在项目旁另建代码副本，把 data 和 weights 链接过去，使用独立 runs。随机种子 2026，CUDA 并行归约存在小波动。实测按阶段运行过，完整脚本为相同命令的串联。Git 不包含数据、权重、虚拟环境与运行产物。

## 上游与用途

- [KITTI-360 数据申请](https://www.cvlibs.net/datasets/kitti-360/download.php) · [格式](https://www.cvlibs.net/datasets/kitti-360/documentation.php) · [类别定义](https://github.com/autonomousvision/kitti360Scripts/blob/master/kitti360scripts/helpers/labels.py)。本次按用户已登记的研究用途使用；对外演示或发布请按数据条款办理。
- [gsplat](https://github.com/nerfstudio-project/gsplat) · [SegFormer B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024) · [SSDLite](https://pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) · [LPIPS](https://github.com/richzhang/PerceptualSimilarity)。
- [CesiumMan](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/CesiumMan) © 2017 Cesium，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目改变颜色、尺寸、动作时序并重采样为高斯；Cesium 标识另见上游声明。该分支人体为公开工程资产。新增的个性化分支使用已有 PhysHO 训练人物，说明见上方接入文档。
