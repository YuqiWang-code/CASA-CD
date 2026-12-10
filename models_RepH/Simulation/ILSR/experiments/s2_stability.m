%% s2_stability.m — S2：数值稳定性扫描（半径 × 快度 × 精度）
% 关键区分（本实验的核心）：
%   * fold_rel  : FP32 下两条代数路径（展开 / 折叠）之差 —— 检验“等价性数值实现”；
%   * prec_abs/rel : FP32 前向相对 FP64 参考的误差 —— 检验“部署数值精度”。
% 二者不是一回事：两条路径可以在 FP32 下互相吻合到 1e-6，而各自都偏离 FP64 真值 1e-3。
% 归一化中间量比较三种算法：
%   naive    : q = t^2 - ||z||^2
%   factored : q = (t-nz)(t+nz), nz=||z||
%   mixed    : q 用 FP64 从 FP32 的 t、nz 计算（仅规范化 O(Nm) 部分升精度）
% 输出 results/stability.csv、results/s2_summary.txt、results/s2_stability.png
clear; clc;

BASE = fileparts(fileparts(mfilename('fullpath')));
addpath(genpath(BASE));
resdir = fullfile(BASE, 'results');
if ~exist(resdir, 'dir'); mkdir(resdir); end

rhos = [0 0.01 0.1 0.5 1 2 3 4 5 6 8 10];
etas = [0 0.5 1 2 4];
dims = [2 8 32 64];
wtags = {'uniform','softmax','dominant'};
KINDS = {'I','BR','BR','RB','RB'};
N = 64;
TOL_ABS_FP32 = 2e-4;   % 部署折叠一致性量级（论文 §12/§13）
TOL_REL_FP32 = 1e-5;

rows = {};
t0 = tic;

for d = dims
    for irho = 1:numel(rhos)
        rho = rhos(irho);
        for ieta = 1:numel(etas)
            eta = etas(ieta);
            st = RandStream('mt19937ar', 'Seed', 7000 + 13*d + irho);
            X64 = sphere_points(d, N, rho, st);
            P = ilsr_init_params(d, KINDS, st, eta);
            [Ls64, ~] = ilsr_build(P);
            K = numel(Ls64);
            for iw = 1:numel(wtags)
                switch wtags{iw}
                    case 'uniform'
                        w64 = ones(K, 1) / K;
                    case 'softmax'
                        w64 = softmax_logits(randn(st, K, 1));
                    case 'dominant'
                        w64 = zeros(K, 1); w64(1) = 0.7; w64(2:end) = 0.3 / (K - 1);
                end
                S64 = ilsr_expand(X64, Ls64, w64);
                M64 = ilsr_fold(Ls64, w64);

                % FP64 参考
                Yref = norm_stable(S64);                     % 单位化后的参考
                Yref_fold = norm_stable(M64 * X64);
                [~, ~, qref, cond] = q_stats(S64);

                % FP32 完整前向
                X = single(X64); Ls = cellfun(@single, Ls64, 'UniformOutput', false);
                w = single(w64); M = single(M64);
                S = ilsr_expand(X, Ls, w);
                Sn = M * X;
                [Y32, ok32] = norm_stable(S);
                [Y32f, okf32] = norm_stable(Sn);
                prec_abs = maxdiff_finite(double(Y32), Yref);
                prec_rel = prec_abs / max(1, maxabs_finite(Yref));
                fold_rel = maxdiff_finite(double(Y32), double(Y32f)) / max(1, maxabs_finite(Y32));

                % 三种 q 的精度（对照 FP64 的 qref）
                t = S(1, :); nz = sqrt(sum(S(2:end, :).^2, 1));
                qn = t.^2 - sum(S(2:end, :).^2, 1);
                qf = (t - nz) .* (t + nz);
                tm = double(t); nzm = double(nz);
                qm = (tm - nzm) .* (tm + nzm);
                qe_n = max(abs(double(qn) - qref) ./ max(qref, realmin));
                qe_f = max(abs(double(qf) - qref) ./ max(qref, realmin));
                qe_m = max(abs(qm - qref) ./ max(qref, realmin));

                rej = mean(~ok32);
                nf = mean(~isfinite(double(Y32(:))));
                maxY = maxabs_finite(Yref);
                fold_abs = fold_rel * max(1, maxabs_finite(Y32));

                rows(end+1, :) = {num_str(d), num_str(rho), num_str(eta), 'single', ...
                    wtags{iw}, num_str(K), num_str(min(qref),'%.6g'), num_str(cond,'%.3e'), ...
                    num_str(qe_n,'%.3e'), num_str(qe_f,'%.3e'), num_str(qe_m,'%.3e'), ...
                    num_str(fold_rel,'%.3e'), num_str(fold_abs,'%.3e'), ...
                    num_str(prec_abs,'%.3e'), num_str(prec_rel,'%.3e'), ...
                    num_str(maxY,'%.3e'), num_str(rej,'%.3e'), num_str(nf,'%.3e')}; %#ok<SAGROW>

                % FP64 自洽（作为路径等价性的上界）
                fold64 = maxdiff_finite(Yref, Yref_fold) / max(1, maxabs_finite(Yref));
                rows(end+1, :) = {num_str(d), num_str(rho), num_str(eta), 'double', ...
                    wtags{iw}, num_str(K), num_str(min(qref),'%.6g'), num_str(cond,'%.3e'), ...
                    num_str(0), num_str(0), num_str(0), ...
                    num_str(fold64,'%.3e'), num_str(fold64*max(1,maxY),'%.3e'), ...
                    num_str(0), num_str(0), num_str(maxY,'%.3e'), num_str(0), num_str(0)}; %#ok<SAGROW>
            end
        end
        fprintf('S2 d=%2d rho=%5.2f done (%.1fs)\n', d, rho, toc(t0));
    end
end

header = {'d','rho','eta','dtype','weights','K','min_q','cond_t2_over_q', ...
    'q_err_naive','q_err_factored','q_err_mixed','fold_rel','fold_abs','prec_abs', ...
    'prec_rel','max_abs_Y','reject','nonfinite'};
write_csv(fullfile(resdir, 'stability.csv'), header, rows);
EPS32 = double(eps('single'));

% ---------------- 汇总（逐行取最坏配置，避免各列 max 来自不同配置） ----------------
fid = fopen(fullfile(resdir, 's2_summary.txt'), 'w');
fprintf(fid, 'S2 numerical stability scan (N=%d points, ILSR-4)\n', N);
fprintf(fid, 'tol_abs=%.0e (deployment fold / FP64 fidelity), tol_rel=%.0e\n', TOL_ABS_FP32, TOL_REL_FP32);
fprintf(fid, 'cond = max(t^2/q): cancellation condition number of q = t^2-||z||^2.\n');
fprintf(fid, 'Each row below is one configuration: cond, q error, fold and precision from the SAME row.\n\n');

for d = dims
    fprintf(fid, '=== d=%d : worst-precision row and worst-fold row per radius ===\n', d);
    fprintf(fid, 'rho     cfg(eta,w)      cond      q_err_naive  prec_abs    prec_rel   | worst-fold: fold_abs  cond      cfg\n');
    for irho = 1:numel(rhos)
        sel = find(strcmp(rows(:,1), num_str(d)) & strcmp(rows(:,2), num_str(rhos(irho))) & ...
                   strcmp(rows(:,4), 'single'));
        if isempty(sel); continue; end
        pa = cellfun(@(s) str2double(s), rows(sel, 14));
        fa = cellfun(@(s) str2double(s), rows(sel, 13));
        pa(~isfinite(pa)) = inf;  fa(~isfinite(fa)) = inf;
        [~, i1] = max(pa); [~, i2] = max(fa);
        r1 = sel(i1); r2 = sel(i2);
        c1 = sprintf('%s/%s', rows{r1,3}, rows{r1,5});
        c2 = sprintf('%s/%s', rows{r2,3}, rows{r2,5});
        fprintf(fid, '%-7.2f %-15s %-9.2e %-12.2e %-11.2e %-10.2e | %-11.2e %-9.2e %s  (rej=%.2f)\n', ...
            rhos(irho), c1, str2double(rows{r1,8}), str2double(rows{r1,9}), ...
            str2double(rows{r1,14}), str2double(rows{r1,15}), ...
            str2double(rows{r2,13}), str2double(rows{r2,8}), c2, str2double(rows{r1,17}));
    end
    safe = -1;
    for irho = 1:numel(rhos)
        sel = find(strcmp(rows(:,1), num_str(d)) & strcmp(rows(:,2), num_str(rhos(irho))) & ...
                   strcmp(rows(:,4), 'single'));
        if isempty(sel); continue; end
        pa = max(cellfun(@(s) str2double(s), rows(sel, 14)));
        pr = max(cellfun(@(s) str2double(s), rows(sel, 15)));
        if ~isfinite(pa); pa = inf; end
        if ~isfinite(pr); pr = inf; end
        rj = max(max(cellfun(@(s) str2double(s), rows(sel, 17)), ...
                    cellfun(@(s) str2double(s), rows(sel, 18))));
        if pa <= TOL_ABS_FP32 && pr <= TOL_REL_FP32 && rj == 0
            safe = rhos(irho);
        elseif safe >= 0
            break;
        end
    end
    fprintf(fid, '  --> max safe radius (first-break scan): rho = %.2f\n\n', safe);
end

% 定量律：prec_abs ~ C * eps32 * cond * max|Y|
Xs = []; Ys = [];
for i = 1:size(rows, 1)
    if ~strcmp(rows{i,4}, 'single'); continue; end
    cond = str2double(rows{i,8}); pa = str2double(rows{i,14});
    maxY = str2double(rows{i,16});
    if ~isfinite(cond) || ~isfinite(pa) || ~isfinite(maxY) || pa <= 0 || maxY <= 0; continue; end
    Xs(end+1) = log10(EPS32 * cond * maxY); %#ok<SAGROW>
    Ys(end+1) = log10(pa); %#ok<SAGROW>
end
if numel(Xs) > 10
    p = polyfit(Xs, Ys, 1);
    r2 = 1 - sum((Ys - polyval(p, Xs)).^2) / sum((Ys - mean(Ys)).^2);
    fprintf(fid, '--- scaling law over %d FP32 rows ---\n', numel(Xs));
    fprintf(fid, 'log10(prec_abs) = %.3f*log10(eps32*cond*max|Y|) + %.3f   (R^2=%.3f)\n', p(1), p(2), r2);
    fprintf(fid, 'implied C = %.2f  (theory: prec_abs ~ 0.5*eps32*cond*|Y|)\n\n', 10^p(2));
end

% 折叠一致性 vs 精度：两条判据的分界
fprintf(fid, '--- fold vs precision: first radius where each criterion exceeds tol_abs ---\n');
for d = dims
    fb_fold = NaN; fb_prec = NaN;
    for irho = 1:numel(rhos)
        sel = strcmp(rows(:,1), num_str(d)) & strcmp(rows(:,2), num_str(rhos(irho))) & ...
              strcmp(rows(:,4), 'single');
        fa = max(cellfun(@(s) str2double(s), rows(sel, 13)));
        pa = max(cellfun(@(s) str2double(s), rows(sel, 14)));
        if isnan(fb_fold) && fa > TOL_ABS_FP32; fb_fold = rhos(irho); end
        if isnan(fb_prec) && pa > TOL_ABS_FP32; fb_prec = rhos(irho); end
    end
    fprintf(fid, 'd=%-3d fold_abs>%.0e first at rho=%.2f ; prec_abs>%.0e first at rho=%.2f\n', ...
        d, TOL_ABS_FP32, fb_fold, TOL_ABS_FP32, fb_prec);
end
fprintf(fid, '\n');

fprintf(fid, '\n--- branch count (eta=2, FP32) : max fold_rel / prec_abs per rho ---\n');
for d = dims
    st = RandStream('mt19937ar', 'Seed', 999);
    for irho = 1:numel(rhos)
        X64 = sphere_points(d, N, rhos(irho), st);
        line = sprintf('d=%d rho=%.2f :', d, rhos(irho));
        for K = [1 3 5 9]
            kinds = cell(1, K); kinds{1} = 'I';
            for i = 2:K
                if mod(i, 2) == 0; kinds{i} = 'BR'; else; kinds{i} = 'RB'; end
            end
            P = ilsr_init_params(d, kinds, st, 2.0);
            [Ls, ~] = ilsr_build(P);
            w = ones(K, 1) / K;
            S = ilsr_expand(X64, Ls, w);
            Yref = norm_stable(S);
            S1 = ilsr_expand(single(X64), cellfun(@single, Ls, 'UniformOutput', false), single(w));
            Y1 = norm_stable(S1);
            fr = maxdiff_finite(double(Y1), norm_stable(single(ilsr_fold(Ls, w)) * single(X64))) ...
                 / max(1, maxabs_finite(Y1));
            pa = maxdiff_finite(double(Y1), Yref);
            line = [line sprintf(' K%d=%.1e/%.1e', K, fr, pa)]; %#ok<AGROW>
        end
        fprintf(fid, '%s\n', line);
    end
end
fprintf(fid, '\nelapsed %.1f s\n', toc(t0));
fclose(fid);

% ---------------- 图：d=32 折叠误差与精度误差随半径 ----------------
figure('Visible', 'off', 'Position', [100 100 980 420]);
subplot(1, 2, 1);
for dsel = [8 32]
    for variant = 1:2
        vals = nan(1, numel(rhos));
        for irho = 1:numel(rhos)
            sel = strcmp(rows(:,1), num_str(dsel)) & strcmp(rows(:,2), num_str(rhos(irho))) & ...
                  strcmp(rows(:,4), 'single');
            if variant == 1
                vals(irho) = max(cellfun(@(s) str2double(s), rows(sel, 12)));
            else
                vals(irho) = max(cellfun(@(s) str2double(s), rows(sel, 13)));
            end
        end
        if variant == 1
            semilogy(rhos, max(vals, 1e-18), '-o'); hold on;
        else
            semilogy(rhos, max(vals, 1e-18), '--s'); hold on;
        end
    end
end
yline(TOL_ABS_FP32, 'k:');
xlabel('\rho (input radius)'); ylabel('error');
title('d=8/32: fold path diff vs FP64 precision');
legend({'d=8 fold','d=8 prec','d=32 fold','d=32 prec'}, 'Location', 'northwest');
grid on;

subplot(1, 2, 2);
for dsel = [2 8 32 64]
    vals = nan(1, numel(rhos));
    for irho = 1:numel(rhos)
        sel = strcmp(rows(:,1), num_str(dsel)) & strcmp(rows(:,2), num_str(rhos(irho))) & ...
              strcmp(rows(:,4), 'single');
        vals(irho) = max(cellfun(@(s) str2double(s), rows(sel, 9)));
    end
    loglog(rhos(2:end), max(vals(2:end), 1e-18), '-o'); hold on;
end
xlabel('\rho'); ylabel('q relative error (naive, FP32)');
title('cancellation in q = t^2-||z||^2');
legend({'d=2','d=8','d=32','d=64'}, 'Location', 'northwest'); grid on;
print(gcf, '-dpng', fullfile(resdir, 's2_stability.png'));

fprintf('S2: %d rows -> stability.csv\n', size(rows, 1));

%% ---------------- local functions ----------------
function X = sphere_points(d, N, rho, st)
u = randn(st, d, N);
u = u ./ sqrt(sum(u.^2, 1));
X = [cosh(rho) * ones(1, N); sinh(rho) * u];
end

function [Y, ok] = norm_stable(S)
t = S(1, :);
Z = S(2:end, :);
nz = sqrt(sum(Z.^2, 1));
q = (t - nz) .* (t + nz);
ok = isfinite(q) & q > 0 & isfinite(t) & t > 0;
r = sqrt(max(q, 0));
Y = S ./ r;
Y(:, ~ok) = NaN;
end

function [Y, ok, q, cond] = q_stats(S)
t = S(1, :);
nz = sqrt(sum(S(2:end, :).^2, 1));
q = (t - nz) .* (t + nz);
ok = isfinite(q) & q > 0;
cond = max(t.^2 ./ max(q, realmin));
if nargout > 1
    Y = [];
end
end

function v = maxdiff_finite(a, b)
if any(xor(isfinite(a), isfinite(b)), 'all')
    v = inf;
    return;
end
m = abs(a - b);
m(~isfinite(m)) = 0;
v = max(m(:));
if isempty(v); v = 0; end
end

function v = maxabs_finite(a)
m = abs(a);
m(~isfinite(m)) = 0;
v = max(m(:));
if isempty(v); v = 0; end
end
