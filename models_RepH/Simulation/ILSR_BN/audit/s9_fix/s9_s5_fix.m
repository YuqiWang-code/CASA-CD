%% s5_train.m — S5：公平验证“多分支展开训练是否更有效”
% 任务 A（优化正控制）：给定目标矩阵 M*，目标 Y* = N_L(M* X)，坐标 MSE。
%   7.1 固定几何字典（严格同族、同初值）：H-Direct-dict / H-Rep-dict / H-Rep-dict-Folded
%   7.2 可学习 ILSR（同初值）：H-Rep / H-Rep-Folded / H-Plain-cone / H-Rep-Init / H-Single-Isometry
%   7.3 欧氏对照与消融：E-Plain / E-Rep / H-Rep-R / H-Rep-B / H-Rep-Dup
% 输出 results/s5_runs.csv（边跑边写，崩溃不丢结果）、s5_summary.txt、s5_curves.png
clear; clc;

BASE = fullfile(fileparts(mfilename('fullpath')), '..', '..', '..', 'ILSR'); % [S9-FIX] 审计目录 -> ILSR
addpath(genpath(BASE));
resdir = fullfile(fileparts(mfilename('fullpath')), '..', 'results'); % [S9-FIX] 输出到 audit/results
if ~exist(resdir, 'dir'); mkdir(resdir); end
csvfile = fullfile(resdir, 's9_s5_runs.csv'); % [S9-FIX]
HDR = {'dim','group','task','lr','seed','train_mse','val_mse','test_mse', ...
       'steps_1e-1','steps_1e-2','steps_1e-3','wall_s','nparams','fold_check','grad_norm'};

OPTS = struct('Ntr', 768, 'Nva', 384, 'Nte', 384, 'batch', 64, ...
              'steps', 1200, 'rmax', 2.0, 'seed0', 2334, 'nseed', 5);
LRS = [1e-3 3e-3 1e-2];
DIMS = [4 8];
THRS = [1e-1 1e-2 1e-3];

% [S9-FIX] 只重跑受影响单元：欧氏自由度对照 + H-Rep 展开
group_names = {'E-Plain','E-Rep','E-Rep-K','H-Rep','H-Rep-Folded'};
rows = {};
curves = struct('d', {}, 'group', {}, 'step', {}, 'val', {});

for d = DIMS
    st = RandStream('mt19937ar', 'Seed', 5100 + d);
    D = s5_make_dict(d, 16, st);
    st = RandStream('mt19937ar', 'Seed', 5200 + d);
    Mstar_dict = s5_combine_dict(D, [0.4 0.25 0.2 0.15], [1 4 7 11]);
    Mstar_ilsr = s5_ilsr_target(d, st);
    Xtr = sample_lorentz(d, OPTS.Ntr, OPTS.rmax, st);
    Xva = sample_lorentz(d, OPTS.Nva, OPTS.rmax, st);
    Xte = sample_lorentz(d, OPTS.Nte, OPTS.rmax, st);
    tasks = {struct('name','dict','Mstar',Mstar_dict,'Xtr',Xtr,'Xva',Xva,'Xte',Xte), ...
             struct('name','ilsr','Mstar',Mstar_ilsr,'Xtr',Xtr,'Xva',Xva,'Xte',Xte)};

    for gi = 1:numel(group_names)
        gname = group_names{gi};
        if any(strcmp(gname, {'H-Direct-dict','H-Rep-dict','H-Rep-dict-Folded'}))
            task = tasks{1};
        else
            task = tasks{2};   % [S9-FIX] E-Plain/E-Rep/E-Rep-K/H-Rep 同一目标
        end
        Ytr = lorentz_normalize(task.Mstar * task.Xtr);
        Yva = lorentz_normalize(task.Mstar * task.Xva);
        Yte = lorentz_normalize(task.Mstar * task.Xte);

        % ---- 学习率：seed 2334，仅验证集 ----
        best = struct('lr', LRS(1), 'val', inf);
        for lr = LRS
            INIT = s5_init(d, RandStream('mt19937ar', 'Seed', 5300 + d));
            G0 = mk_group(gname, d, D, task.Mstar, INIT); % [S9-FIX]
            [G, hist] = s5_train_adam(G0, task.Xtr, Ytr, lr, OPTS);
            vl = s5_eval_group(G, task.Xva, Yva);
            if vl < best.val; best.lr = lr; best.val = vl; end
        end

        % ---- 5 seeds 正式训练（每个 seed 一份共享初值） ----
        for si = 1:OPTS.nseed
            sd = OPTS.seed0 + si - 1;
            INIT = s5_init(d, RandStream('mt19937ar', 'Seed', 6000 + 100*d + si));
            G0 = mk_group(gname, d, D, task.Mstar, INIT); % [S9-FIX]
            tic;
            [G, hist] = s5_train_adam(G0, task.Xtr, Ytr, best.lr, OPTS);
            wall = toc;
            trl = s5_eval_group(G, task.Xtr, Ytr);
            val = s5_eval_group(G, task.Xva, Yva);
            tel = s5_eval_group(G, task.Xte, Yte);
            [fc, gc] = s5_group_checks(G, task.Xte, Yte);
            stp = zeros(1, numel(THRS));
            for q = 1:numel(THRS); stp(q) = s5_steps_to(hist, THRS(q)); end
            rows(end+1, :) = {sprintf('d=%d', d), gname, task.name, sprintf('%.0e', best.lr), ...
                sprintf('%d', sd), sprintf('%.6e', trl), sprintf('%.6e', val), sprintf('%.6e', tel), ...
                sprintf('%d', stp(1)), sprintf('%d', stp(2)), sprintf('%d', stp(3)), ...
                sprintf('%.2f', wall), sprintf('%d', G.nparams), ...
                sprintf('%.3e', fc), sprintf('%.3e', gc)}; %#ok<SAGROW>
            write_csv(csvfile, HDR, rows);      % 增量落盘
            if si == 1
                curves(end+1) = struct('d', d, 'group', gname, 'step', hist.step, 'val', hist.val); %#ok<SAGROW>
                fprintf('d=%d %-20s lr=%.0e test=%.3e steps(1e-2)=%d wall=%.2fs fold=%.1e grad=%.1e\n', ...
                    d, gname, best.lr, tel, stp(2), wall, fc, gc);
            end
        end
    end
end

% ---------- [S9-FIX] 汇总 ----------
fid = fopen(fullfile(resdir, 's9_s5_summary.txt'), 'w');
fprintf(fid, 'S9 S5 DOF-matched rerun, coordinate MSE, mean +- std over %d seeds\n', OPTS.nseed);
fprintf(fid, 'lr selected on val split of seed 2334 only (same protocol as s5_train.m).\n');
fprintf(fid, 'E-Rep-K: K=d^2 fixed Lorentz atoms + d^2 scalar mixture weights; nparams=d^2 (matches E-Plain).\n\n');
fprintf(fid, '%-12s %-4s %-14s %-14s %-8s %-8s\n','group','dim','test mean','test std','params','lr');
for gi = 1:numel(group_names)
    gname = group_names{gi};
    for d = DIMS
        sel = strcmp(rows(:,2), gname) & strcmp(rows(:,1), sprintf('d=%d', d));
        if ~any(sel); continue; end
        v = cellfun(@str2double, rows(sel, 8));
        np = str2double(rows{find(sel,1), 13});
        lr = rows{find(sel,1), 4};
        fprintf(fid, '%-12s d=%-2d %-14.4e %-14.4e %-8d %-8s\n', gname, d, mean(v), std(v), np, lr);
    end
end
fprintf(fid, '\nPaired same-seed comparisons (test MSE):\n');
for d = DIMS
    for a = {'E-Plain','E-Rep','H-Rep'}
        va = cellfun(@str2double, rows(strcmp(rows(:,2),a{1}) & strcmp(rows(:,1),sprintf('d=%d',d)), 8));
        vb = cellfun(@str2double, rows(strcmp(rows(:,2),'E-Rep-K') & strcmp(rows(:,1),sprintf('d=%d',d)), 8));
        if numel(va)==numel(vb)
            fprintf(fid, '  d=%d %-8s vs E-Rep-K: mean diff %.4e (E-Rep-K - other)\n', d, a{1}, mean(vb-va));
        end
    end
end
fclose(fid);
% ---------- 曲线图 ----------
figure('Position', [100 100 900 420], 'Color', 'w'); hold on; grid on;
selg = {'H-Direct-dict','H-Rep-dict','H-Rep','H-Plain-cone','E-Plain'};
cols = lines(numel(selg));
for k = 1:numel(selg)
    for c = 1:numel(curves)
        if curves(c).d == 4 && strcmp(curves(c).group, selg{k})
            semilogy(curves(c).step, curves(c).val, '-', 'Color', cols(k,:), 'LineWidth', 1.2);
        end
    end
end
xlabel('step'); ylabel('training MSE'); legend(selg, 'Location', 'northeast');
title('S5 task A: training curve (d=4, seed 2334)');
exportgraphics(gcf, fullfile(resdir, 's5_curves.png'), 'Resolution', 150);
close(gcf);
fprintf('S5 done: %d runs\n', size(rows, 1));

function G = mk_group(gname, d, D, Mstar, INIT)
% [S9-FIX] E-Rep-K: K=d*d 个固定 Lorentz 原子 + d*d 个标量混合权重，使可训练标量数=d*d=E-Plain
if strcmp(gname, 'E-Rep-K')
    DK = s5_make_dict(d, d*d, RandStream('mt19937ar', 'Seed', 5400 + d));
    G = s5_group_init('E-Rep', d, DK, Mstar, RandStream('mt19937ar','Seed',7), INIT);
    G.name = 'E-Rep-K';
    G.nparams = numel(DK);      % 每个固定原子一个标量权重 -> d^2 个可训练标量
    G.kind = 'e_rep';
else
    G = s5_group_init(gname, d, D, Mstar, RandStream('mt19937ar','Seed',7), INIT);
end
end
