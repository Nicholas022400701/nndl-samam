# 共享环境（A 建，2026-09-27 07:05 UTC）
- venv：`/data/samam/.venv`（python 3.13.14，系统 python3 -m venv）。激活：`source /data/samam/.venv/bin/activate` 或直接 `/data/samam/.venv/bin/python`。
- 上游：`/data/samam/upstream/SaMam` @ b0911ac655c208e8bcedff8d5a5c4e335c0f6577（git clone + checkout，不要改）。
- 包版本（pip list）：
```
einops              0.8.2
gdown               6.4.0
lpips               0.1.4
matplotlib          3.11.2
numpy               2.5.2
pillow              12.3.0
pytest              9.1.1
pytorch-lightning   2.6.6
scikit-image        0.26.0
scipy               1.18.1
tensorboardX        2.6.5
torch               2.14.0+cpu
torchvision         0.29.0+cpu
```
- torch 是 CPU 版（download.pytorch.org/whl/cpu）。本机 2 CPU / 4 GB，无 GPU，无 nvcc；mamba-ssm 装不了，纯 torch 路径 `mamba_from_trion=0`（ARCHI/selective_scan_torch.py，Python 循环 L 步）。
- 冒烟（common/smoke_cpu.py，随机权重，64×64）：x8 19,772,007 参数、前向 0.44 s；x4 20,140,775 参数、前向 2.0 s。256×256 时 x8 的 L=1024，x4 的 L=4096，CPU 前向分别约十几秒 / 一两分钟量级（未精测）。
- 加载工具：`common/samam_io.py`：`buildModel(patch, mamba)`、`loadCkpt(net, ckpt)`（官方 Lightning ckpt 只取 model.* 去前缀，不需要 VGG）、`loadImg`、`stylize`（自动把 H/W 反射补到 8 的倍数再裁回，计时与峰值显存）、`envInfo`。用前 `sys.path.insert(0, '/data/samam/common')`。
- 注意：上游 TEST/test_image.py 里 torch.load 写死 map_location='cuda:0'，CPU 上会报错；LightningModel(**args) 构造时会加载 LOSS/vgg_ckp/vgg_normalised.pth（没有文件直接报错）。CPU 本机用 samam_io 的路径即可绕开这两点。
- 上游 LOSS/losses.py 的损失定义：内容损失 = MSE(normal(relu4_1)) + MSE(normal(relu5_1))（mean/std 归一化后比较）；风格损失 = relu1_1…relu5_1 五层 mean/std 的 MSE 之和；VGG 是 AdaIN 版 vgg_normalised.pth（首层 1×1 conv 3→3）。
