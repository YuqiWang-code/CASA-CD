%% run_all.m —— 一键运行 v1 + v2 全部仿真（失败不中断，最后汇总状态）
clearvars -g; clc; close all;
BASE = fileparts(mfilename('fullpath'));
addpath(genpath(BASE));
results = {};
runs = {fullfile(BASE,'repvgg','run_repvgg.m'), 'v1 向量层折叠等价 (run_repvgg)';
        fullfile(BASE,'conv','run_conv.m'),           '任务2 切空间卷积 (run_conv)';
        fullfile(BASE,'training','run_training_ablation.m'), '任务1 训练收益消融 (run_training_ablation)';
        fullfile(BASE,'training','run_repopt.m'),     '任务3 LRepOpt (run_repopt)'};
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
