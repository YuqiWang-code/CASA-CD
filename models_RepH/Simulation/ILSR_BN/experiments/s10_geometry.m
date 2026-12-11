% S10  Geometry and fold audit of the centring expansion.
% Checks, for every configuration:
%   (i)   the multi-branch eval forward equals the single-matrix fold,
%   (ii)  training-time outputs depend on the companion batch,
%   (iii) frozen statistics remove that dependence (exact in double),
%   (iv)  single-precision fold error.
% Writes results/s10_geometry.csv and results/s10_summary.txt.
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
if ~exist(outdir, 'dir'); mkdir(outdir); end
dims = [4, 8];
etas = [0, 0.5, 1];
sups = {'shared', 'distinct'};
wmodes = {'equal', 'learned'};
batches = [16, 32, 64];
rows = {};
fid = fopen(fullfile(outdir, 's10_summary.txt'), 'w');
fprintf(fid, 'S10 geometry audit (%s)\n', datestr(now, 'yyyy-mm-dd HH:MM:SS'));
fprintf(fid, 'fold_rel  : ||Y_eval - N(M X)||_inf / ||Y_eval||_inf   (double)\n');
fprintf(fid, 'batchdep  : ||Y(x | batch A) - Y(x | batch B)|| after normalisation (train stats)\n');
fprintf(fid, 'frozen_dep: same with statistics frozen at calibration (must be 0)\n');
fprintf(fid, 'fp32_abs  : ||Y_fold(single) - Y_fold(double)||_inf\n\n');
for d = dims
    for eta = etas
        for si = 1:numel(sups)
            for wi = 1:numel(wmodes)
                arm = 'H-Rep-C-Shared';
                if strcmp(sups{si}, 'distinct'); arm = 'H-Rep-C-Distinct'; end
                for nb = batches
                    seed = 100 * d + round(10 * eta) + si + wi + nb;
                    G = build_arm(arm, d, struct('eta', eta, 'seed', seed, 'wmode', 'equal'));
                    if strcmp(wmodes{wi}, 'learned')
                        G.alpha = G.alpha + 0.3 * randn(size(G.alpha));
                    else
                        G.learn_w = false;
                    end
                    B = gen_lorentz_batch(struct('d', d, 'N', 256, 'seed', seed));
                    idx = (1:nb).';
                    X = B.X(:, idx);
                    G.guide = B.guide(idx);
                    [Yt, ~, ~] = group_forward(G, X, struct('mode', 'train'));
                    % companion-batch dependence of the training forward
                    comp1 = nb + (1:nb);
                    comp2 = nb + nb + (1:nb);
                    bd = bdep(G, X, comp1, comp2, 'train', B);
                    G = finalize_stats(G, B);
                    [Ye, ~, ~] = group_forward(G, X, struct('mode', 'eval'));
                    Mf = fold_matrix(G);
                    Yf = normalize_checked(Mf * X);
                    fold_rel = max(abs(Ye(:) - Yf(:))) / max(1e-30, max(abs(Ye(:))));
                    fold_abs = max(abs(Ye(:) - Yf(:)));
                    et_tr = max(abs(Yt(:) - Ye(:))) / max(1e-30, max(abs(Ye(:))));
                    % frozen statistics: no companion dependence at all
                    Gf = build_arm('H-Rep-C-Frozen', d, struct('eta', eta, 'seed', seed));
                    Gf = finalize_stats(Gf, B);
                    bdf = bdep(Gf, X, comp1, comp2, 'train', B);
                    % single precision fold
                    Mfs = single(Mf); Xs = single(X);
                    Ss = Mfs * Xs;
                    Ys = single_normalize(Ss);
                    fp32_abs = max(abs(double(Ys(:)) - Yf(:)));
                    fp32_rel = fp32_abs / max(1e-30, max(abs(Yf(:))));
                    rows(end + 1, :) = {num_str(d), num_str(eta), sups{si}, wmodes{wi}, ...
                        num_str(nb), num_str(fold_rel), num_str(fold_abs), ...
                        num_str(et_tr), num_str(bd), num_str(bdf), ...
                        num_str(fp32_abs), num_str(fp32_rel)}; %#ok<SAGROW>
                    fprintf(fid, 'd=%2d eta=%.1f %-8s %-7s nb=%2d | fold %.1e | train-vs-eval %.1e | batchdep %.1e | frozen %.1e | fp32 %.1e\n', ...
                        d, eta, sups{si}, wmodes{wi}, nb, fold_rel, et_tr, bd, bdf, fp32_abs);
                    fprintf('d=%2d eta=%.1f %-8s %-7s nb=%2d fold %.1e bd %.1e fz %.1e fp32 %.1e\n', ...
                        d, eta, sups{si}, wmodes{wi}, nb, fold_rel, bd, bdf, fp32_abs);
                end
            end
        end
    end
end
header = {'d', 'eta', 'support', 'weights', 'batch', 'fold_rel', 'fold_abs', ...
    'train_eval_rel', 'batchdep', 'frozen_dep', 'fp32_abs', 'fp32_rel'};
write_csv(fullfile(outdir, 's10_geometry.csv'), header, rows);
R = cellfun(@str2double, rows(:, [6, 8, 9, 10, 11]));
fprintf(fid, '\nmax fold_rel %.3e\nmax train_eval_rel %.3e\nmax batchdep %.3e\nmax frozen_dep %.3e\nmax fp32_abs %.3e\n', ...
    max(R(:, 1)), max(R(:, 2)), max(R(:, 3)), max(R(:, 4)), max(R(:, 5)));
fclose(fid);
disp(readlines(fullfile(outdir, 's10_summary.txt')));

function v = bdep(G, X, comp1, comp2, mode, B)
X1 = [X(:, 1), B.X(:, comp1)];
X2 = [X(:, 1), B.X(:, comp2)];
g1 = G; g1.guide = [B.guide(1), B.guide(comp1)];
g2 = G; g2.guide = [B.guide(1), B.guide(comp2)];
[Y1, ~, ~] = group_forward(g1, X1, struct('mode', mode));
[Y2, ~, ~] = group_forward(g2, X2, struct('mode', mode));
v = norm(Y1(:, 1) - Y2(:, 1), inf);
end

function M = fold_matrix(G)
switch G.kind
    case 'ilsr'
        M = ilsrbn_fold(G);
    case 'plain'
        M = G.M;
    case 'plain_c'
        [C, ~] = center_boost(G.cbar, G.eta(1));
        M = C * G.M;
    case 'euclid'
        K = numel(G.Ws);
        w = softmax_w(G.alpha);
        M = zeros(size(G.Ws{1}));
        b = zeros(size(G.bs{1}));
        for i = 1:K
            M = M + w(i) * G.Ws{i};
            b = b + w(i) * G.bs{i};
        end
        M = [M, b - G.bmean];
    otherwise
        error('s10:kind', 'unknown');
end
end

function Y = single_normalize(S)
t = S(1, :); z = S(2:end, :);
q = t .^ 2 - sum(z .^ 2, 1);
Y = S ./ sqrt(q);
end
