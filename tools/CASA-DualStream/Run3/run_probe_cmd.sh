set -e
source /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/train_scripts/CASA-DualStream/Run2/environment.sh
export CUDA_VISIBLE_DEVICES=1
cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe
python probe.py --arm ALL --dataset SYSU-CD-256 --splits val,test --workers 4 --out /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe > sysu_probe.log 2>&1
python probe.py --arm ALL --dataset LEVIR-CD-256 --splits val,test --workers 4 --out /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe > levir_probe.log 2>&1
tail -n 6 sysu_probe.log
tail -n 6 levir_probe.log
