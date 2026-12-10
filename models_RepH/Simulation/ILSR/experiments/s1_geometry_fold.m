%% s1_geometry_fold.m — S1：几何合法性与等价折叠
% 对 d ∈ {2,8,16,32,64}、5 个种子，验证：
%   (1) 每个分支矩阵满足 Lorentz 群约束 L'JL = J，且把上半支映射到上半支；
%   (2) 展开前向 N(Σ w_i L_i X) 与折叠前向 N(M X) 在实数运算中一致；
%   (3) 归一化后的流形约束、锥余量、两两测地距离保持一致；
%   (4) Rotation 保测地半径、所有等距变换保两两距离（负控制前提）。
% 结果写 results/fold_errors.csv、results/s1_summary.txt、worst_case_s1.mat。
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

seeds = 2334:2338;
dims  = [2 8 16 32 64];
cfgs  = {'min3',  {'I','BR','RB'}; ...
         'ilsr4', {'I','BR','BR','RB','RB'}};
wtags = {'uniform','softmax','dominant'};

% FP64 正常范围门槛（论文方案 §6 S1）
TOL_GROUP = 1e-12;
TOL_GEOM  = 1e-12;
TOL_FOLD  = 1e-12;
TOL_MAN   = 1e-12;

rows = {};
worst = struct('val', -inf);
t_start = tic;

for d = dims
    for seed = seeds
        st = RandStream('mt19937ar', 'Seed', seed);
        N  = 256;
        X  = sample_lorentz(d, N, 2.0, st);
        X(:, 1) = [1; zeros(d, 1)];                    % 原点
        X(:, 2) = X(:, 3);                             % 重复点
        X(:, 4) = X(:, 5); X(2:end, 4) = -X(2:end, 5); % 相反方向、同半径

        % 等距变换的负控制前提：旋转保半径，所有等距变换保距离
        Rg = lorentz_rotation(rotation_givens(0.4*randn(st, d*(d-1)/2, 1)));
        Bg = lorentz_boost(0.5*randn(st, d, 1));
        D0 = lorentz_dist2(X);
        iso_rot   = max(abs(lorentz_dist2(Rg*X) - D0), [], 'all');
        iso_boost = max(abs(lorentz_dist2(Bg*X) - D0), [], 'all');
        rho0 = acosh(max(X(1, :), 1));
        RX = Rg * X;
        rhoR = acosh(max(RX(1, :), 1));
        rot_radius_err = max(abs(rhoR - rho0));
        iso_rot_group   = max(abs(Rg'*lorentz_J(d+1)*Rg - lorentz_J(d+1)), [], 'all');
        iso_boost_group = max(abs(Bg'*lorentz_J(d+1)*Bg - lorentz_J(d+1)), [], 'all');

        for c = 1:size(cfgs, 1)
            P = ilsr_init_params(d, cfgs{c, 2}, st, 0.5);
            [Ls, parts] = ilsr_build(P);
            K = numel(Ls);

            % 分支合法性
            gerr = 0; bmin_t = inf; bgeom = 0;
            for i = 1:K
                Li = Ls{i};
                gerr = max(gerr, max(abs(Li'*lorentz_J(d+1)*Li - lorentz_J(d+1)), [], 'all'));
                Xi = Li * X;
                qq = sum(Xi .* (lorentz_J(d+1) * Xi), 1);
                bgeom = max(bgeom, max(abs(qq + 1)));
                bmin_t = min(bmin_t, min(Xi(1, :)));
            end

            for wtag = 1:numel(wtags)
                switch wtags{wtag}
                    case 'uniform'
                        w = ones(K, 1) / K;
                    case 'softmax'
                        w = softmax_logits(randn(st, K, 1));
                    case 'dominant'
                        w = zeros(K, 1);
                        w(1) = 0.7;
                        w(2:end) = 0.3 / (K - 1);
                end

                S  = ilsr_expand(X, Ls, w);
                [Y, q, ok1] = lorentz_normalize(S);
                M  = ilsr_fold(Ls, w);
                [Yf, qf, ok2] = lorentz_normalize(M*X);

                fold_abs = max(abs(Y - Yf), [], 'all');
                fold_rel = fold_abs / max(1, max(abs(Y), [], 'all'));
                man_err  = max(abs(sum(Y .* (lorentz_J(d+1)*Y), 1) + 1));
                man_fold = max(abs(sum(Yf .* (lorentz_J(d+1)*Yf), 1) + 1));
                d2diff   = max(abs(lorentz_dist2(Y) - lorentz_dist2(Yf)), [], 'all');
                pass = ok1 && ok2 && gerr <= TOL_GROUP && bgeom <= TOL_GEOM && ...
                       fold_abs <= TOL_FOLD && man_err <= TOL_MAN && man_fold <= TOL_MAN;

                rows(end+1, :) = {cfgs{c,1}, num_str(d), num_str(seed), wtags{wtag}, ...
                    num_str(K), num_str(gerr,'%.3e'), num_str(bgeom,'%.3e'), ...
                    num_str(bmin_t,'%.6f'), num_str(fold_abs,'%.3e'), ...
                    num_str(fold_rel,'%.3e'), num_str(man_err,'%.3e'), ...
                    num_str(min(qf),'%.6f'), num_str(d2diff,'%.3e'), ...
                    num_str(iso_rot,'%.3e'), num_str(iso_boost,'%.3e'), ...
                    num_str(rot_radius_err,'%.3e'), num_str(iso_rot_group,'%.3e'), ...
                    num_str(iso_boost_group,'%.3e'), num_str(pass)}; %#ok<SAGROW>

                if fold_abs > worst.val
                    worst.val = fold_abs;
                    worst.X = X; worst.M = M; worst.Y = Y; worst.Yf = Yf;
                    worst.d = d; worst.seed = seed; worst.cfg = cfgs{c,1};
                end
            end
        end
    end
    fprintf('S1 d=%d done (%.1fs)\n', d, toc(t_start));
end

header = {'config','d','seed','weights','K','branch_group_err','branch_geom_err', ...
    'branch_min_time','fold_abs','fold_rel','manifold_err','min_q_fold', ...
    'dist2_max_diff','iso_rot_dist_err','iso_boost_dist_err','rot_radius_err', ...
    'iso_rot_group_err','iso_boost_group_err','pass'};
write_csv(fullfile(resdir, 'fold_errors.csv'), header, rows);

save(fullfile(resdir, 'worst_case_s1.mat'), '-struct', 'worst');

% 汇总
fid = fopen(fullfile(resdir, 's1_summary.txt'), 'w');
fprintf(fid, 'S1 geometry and fold equivalence (FP64, radius in [0,2])\n');
fprintf(fid, 'seeds 2334-2338, N=256, 3-branch and ILSR-4, 3 weight schemes\n');
fprintf(fid, 'thresholds: group<=%.0e geom<=%.0e fold_abs<=%.0e manifold<=%.0e\n\n', ...
    TOL_GROUP, TOL_GEOM, TOL_FOLD, TOL_MAN);
fprintf(fid, '%-6s %-6s %-8s %-12s %-12s %-12s %-12s %-6s\n', ...
    'd','cfg','weights','max_group','max_fold','max_manifold','max_dist2','pass');
for d = dims
    for c = 1:size(cfgs, 1)
        for wtag = 1:numel(wtags)
            sel = strcmp(rows(:,1), cfgs{c,1}) & strcmp(rows(:,2), num_str(d)) & ...
                  strcmp(rows(:,4), wtags{wtag});
            g = max(cellfun(@(s) str2double(s), rows(sel, 6)));
            fe = max(cellfun(@(s) str2double(s), rows(sel, 9)));
            me = max(cellfun(@(s) str2double(s), rows(sel, 11)));
            de = max(cellfun(@(s) str2double(s), rows(sel, 13)));
            pa = all(cellfun(@(s) str2double(s), rows(sel, 19)));
            fprintf(fid, '%-6d %-6s %-8s %-12.3e %-12.3e %-12.3e %-12.3e %d\n', ...
                d, cfgs{c,1}, wtags{wtag}, g, fe, me, de, pa);
        end
    end
end
npass = sum(cellfun(@(s) str2double(s), rows(:, 19)));
fprintf(fid, '\nconfigurations: %d, passed: %d, failed: %d\n', size(rows,1), npass, size(rows,1)-npass);
fprintf(fid, 'worst fold_abs = %.3e (d=%d, seed=%d, %s)\n', worst.val, worst.d, worst.seed, worst.cfg);
fprintf(fid, 'elapsed %.1f s\n', toc(t_start));
fclose(fid);

fprintf('S1: %d configs, %d passed, worst fold_abs=%.3e\n', ...
    size(rows,1), npass, worst.val);
