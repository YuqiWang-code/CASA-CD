%% run_all.m —— 一键运行 v1 + v2 + ILSR-BN 全部仿真（失败不中断，最后汇总状态）
%% 注：ILSR-BN 的 S11 训练消融约 30 分钟，未放入一键流程（见 ILSR_BN/README.md）。
clear; clc; close all;
BASE = fileparts(mfilename('fullpath'));
addpath(genpath(BASE));
results = {};
runs = {fullfile(BASE,'repvgg','run_repvgg.m'), 'v1 向量层折叠等价 (run_repvgg)';
        fullfile(BASE,'conv','run_conv.m'),           '任务2 切空间卷积 (run_conv)';
        fullfile(BASE,'expand','run_expand.m'),       'v3 LRepExpand 可合并性/参数比/折叠/知识 (run_expand)';
        fullfile(BASE,'training','run_training_ablation.m'), '任务1 训练收益消融 (run_training_ablation)';
        fullfile(BASE,'training','run_repopt.m'),     '任务3 LRepOpt (run_repopt)';
        fullfile(BASE,'ILSR_BN','experiments','s10_geometry.m'),    'ILSR-BN S10 几何审计';
        fullfile(BASE,'ILSR_BN','experiments','s10b_degeneracy.m'), 'ILSR-BN S10b 合成退化';
        fullfile(BASE,'ILSR_BN','experiments','s13_retrieval.m'), 'ILSR-BN S13 检索读出';
        fullfile(BASE,'ILSR_BN','experiments','s14_cost.m'),      'ILSR-BN S14 部署成本';
        fullfile(BASE,'ILSR_BN','s13v2','s13v2_run.m'),           'ILSR-BN S13-v2 学习型 Q/K 检索';
        fullfile(BASE,'ILSR_LC','experiments','lc1_geometry.m'),  'ILSR-LC LC1 几何与对比响应';
        fullfile(BASE,'ILSR_LC','experiments','lc2_fold.m'),      'ILSR-LC LC2 严格折叠';
        fullfile(BASE,'ILSR_LC','experiments','lc3_response.m'),  'ILSR-LC LC3 方向与质量';
        fullfile(BASE,'ILSR_LC','experiments','lc4_learning.m'),  'ILSR-LC LC4 RepVGG 训练';
        fullfile(BASE,'ILSR_LC','experiments','lc5_change_task.m'),'ILSR-LC LC5 变化检测';
        fullfile(BASE,'ILSR_LC_v2','matlab','lr1_local_reference.m'), 'ILSR-LC v2 LR1 局部参考几何';
        fullfile(BASE,'ILSR_LC_v2','matlab','lr2_background.m'),      'ILSR-LC v2 LR2 背景抑制';
        fullfile(BASE,'ILSR_LC_v2','matlab','lr3_fold.m'),            'ILSR-LC v2 LR3 严格折叠';
        fullfile(BASE,'ILSR_LC_v2','matlab','lr4_response.m'),        'ILSR-LC v2 LR4 响应';
        fullfile(BASE,'LA_LGR','la_verify.m'),                         'RepH v3 LA-LGR 数学验收'};
for k = 1:size(runs,1)
    fprintf(1, '\n======== 运行 %s ========\n', runs{k,2});
    t0 = tic;
    try
        run(runs{k,1});
        results{end+1,1} = runs{k,2}; results{end,1} = sprintf('OK (%.0fs)', toc(t0));
    catch ME
        results{end,1} = sprintf('FAIL: %s', ME.message);
        fprintf(2, '!! %s\n', ME.message);
    end
end
fprintf(1, '\n======== 汇总 ========\n');
for k = 1:size(results,1)
    fprintf(1, '%-45s %s\n', results{k,1}, results{k,2});
end
