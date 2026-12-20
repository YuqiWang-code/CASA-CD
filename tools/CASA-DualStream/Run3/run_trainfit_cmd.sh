set -e
source /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/runtime/train_scripts/CASA-DualStream/Run2/environment.sh
export CUDA_VISIBLE_DEVICES=1
cd /home/yqwang/outputs/CASA-CD/CASA-DualStream/Run2/analysis/run3_probe
python error_analysis_run2.py --arm ALL --dataset SYSU-CD-256 --workers 4 > err_ALL_SYSU.log 2>&1
python error_analysis_run2.py --arm ALL --dataset LEVIR-CD-256 --workers 4 > err_ALL_LEVIR.log 2>&1
python error_analysis_run2.py --arm WO_ATTN --dataset SYSU-CD-256 --workers 4 > err_WOATTN_SYSU.log 2>&1
python error_analysis_run2.py --arm BASE --dataset SYSU-CD-256 --workers 4 > err_BASE_SYSU.log 2>&1
python train_fit_probe.py > trainfit.log 2>&1
echo ALLDONE
