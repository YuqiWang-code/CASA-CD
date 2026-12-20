set -e
source /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/train_scripts/CASA-DualStream/Run2/environment.sh
export CUDA_VISIBLE_DEVICES=1
cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe
python train_fit_probe.py > trainfit.log 2>&1
echo ALLDONE
