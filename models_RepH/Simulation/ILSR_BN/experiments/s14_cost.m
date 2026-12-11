% S14  Deployment cost, frozen statistics and distribution-shift check.
% For the multi-branch eval graph, the folded single-matrix graph and a plain
% single matrix: parameter count, MAC per token, MATLAB CPU timing with timeit,
% and the loss change when deployment statistics are frozen vs recalibrated.
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
dims = [8, 16, 32];
Ns = [256, 1024, 4096];
rows = {};
fid = fopen(fullfile(outdir, 's14_summary.txt'), 'w');
for d = dims
    m = d + 1;
    Btr = gen_lorentz_batch(struct('d', d, 'N', 512, 'seed', 31 * d + 1));
    Bva = gen_lorentz_batch(struct('d', d, 'N', 512, 'seed', 31 * d + 2));
    Bsh = gen_lorentz_batch(struct('d', d, 'N', 512, 'seed', 31 * d + 3, 'noise', 0.08));
    G = build_arm('H-Rep-C-Distinct', d, struct('eta', 0.5, 'seed', 31 * d + 4, 'wmode', 'equal'));
    G = finalize_stats(G, Btr);
    M = ilsrbn_fold(G);
    K = numel(G.Ls);
    np_eval = 0;
    for i = 1:K
        np_eval = np_eval + d + d * (d - 1) / 2;
    end
    np_eval = np_eval + K;
    np_fold = m * m;
    mac_eval = K * m * m;
    mac_fold = m * m;
    for N = Ns
        X = Bva.X(:, 1 + mod(0:N - 1, size(Bva.X, 2)));
        t_eval = timeit(@() ilsrbn_forward(G, X, struct('mode', 'eval')), 1);
        t_fold = timeit(@() fold_forward(M, X), 1);
        rows(end + 1, :) = {num_str(d), num_str(N), num_str(K), num_str(np_eval), ...
            num_str(np_fold), num_str(mac_eval), num_str(mac_fold), ...
            num_str(mac_eval / max(1, mac_fold)), num_str(t_eval * 1e6), ...
            num_str(t_fold * 1e6)}; %#ok<SAGROW>
        fprintf('d=%d N=%d eval %.3f ms fold %.3f ms ratio %.2f\n', d, N, t_eval * 1e3, t_fold * 1e3, t_eval / t_fold);
        if fid > 0
            fprintf(fid, 'd=%d N=%d params(eval)=%d params(fold)=%d mac_eval=%d mac_fold=%d ratio=%.2f t_eval=%.3fms t_fold=%.3fms\n', ...
                d, N, np_eval, np_fold, mac_eval, mac_fold, mac_eval / mac_fold, t_eval * 1e3, t_fold * 1e3);
        end
    end
    Lf = eval_loss(G, Bsh);
    Gre = G; Gre.freeze_stats = false;
    [~, ~, c] = ilsrbn_forward(Gre, Bsh.X, struct('mode', 'train'));
    for i = 1:numel(G.eta)
        if G.eta(i) > 0; Gre.rbar{i} = c.ri{i}; end
    end
    Gre.freeze_stats = true;
    Lr = eval_loss(Gre, Bsh);
    L0 = eval_loss(G, Bva);
    fprintf('d=%d shift: frozen %.5e recalibrated %.5e (clean %.5e) delta %.2e\n', d, Lf, Lr, L0, Lr - Lf);
    if fid > 0
        fprintf(fid, 'd=%d shift: frozen=%.5e recalibrated=%.5e clean=%.5e delta=%.2e\n', d, Lf, Lr, L0, Lr - Lf);
    end
end
if fid > 0; fclose(fid); end
write_csv(fullfile(outdir, 's14_cost.csv'), ...
    {'d', 'N', 'K', 'params_eval', 'params_fold', 'mac_eval', 'mac_fold', 'mac_ratio', 't_eval_us', 't_fold_us'}, rows);
fprintf('wrote s14_cost.csv / s14_summary.txt\n');

function Y = fold_forward(M, X)
S = M * X;
q = S(1, :) .^ 2 - sum(S(2:end, :) .^ 2, 1);
Y = S ./ sqrt(max(q, 1e-12));
end

function L = eval_loss(G, B)
G.guide = B.guide;
[Y, ~, ~] = group_forward(G, B.X, struct('mode', 'eval'));
[L, ~] = pair_loss(Y, B.Y, 'lorentz_mse');
L = double(L);
end
