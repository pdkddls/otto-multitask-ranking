# AutoDL 快速开始

1. 在 AutoDL 中启动实例，把本项目 ZIP 上传到 `/root/autodl-tmp/` 并解压。
2. 如果希望服务器自动下载数据，上传 Kaggle API 文件到 `/root/autodl-tmp/kaggle.json`，并执行：

   ```bash
   mkdir -p ~/.kaggle
   cp /root/autodl-tmp/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

3. 进入项目根目录：

   ```bash
   cd /root/autodl-tmp/otto_din_ple_recsys
   ```

4. 执行一次性准备脚本：

   ```bash
   bash scripts/prepare_autodl.sh
   ```

5. 先检查 `nvidia-smi`、`free -h` 和验证输出，再运行真实小规模 smoke：

   ```bash
   python scripts/run_full.py --config configs/real_smoke.yaml
   ```

6. smoke 正常后，运行 400K profile：

   ```bash
   python scripts/run_full.py --config configs/full.yaml
   ```

注意：`prepare_autodl.sh` 会检查现有 CUDA 版 PyTorch、安装其余依赖、通过 Kaggle API 下载所需的训练文件（若缺失）、抽样 400K Session。它不会尝试替换 AutoDL 镜像自带的 PyTorch。Kaggle 凭证和比赛访问权限需要用户自己配置；下载数据需要足够磁盘空间和网络带宽。
