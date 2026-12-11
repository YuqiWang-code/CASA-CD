% S11  Training ablation on the controlled fitting task.
% Hyperbolic arms: H-Plain, H-Plain-C, H-Rep, H-Rep-C-Shared, H-Rep-C-Distinct,
% H-Rep-C-Frozen, H-Rep-C-Init, H-Dup.
% Euclidean chart arms: E-Plain, E-Plain-C, E-Rep, E-Rep-C.
% Metric: relative Lorentz-MSE reduction on a held-out validation split
% (statistics frozen, deployment mode).  Learning rate is selected on val for
% seed 1 and reused for the remaining seeds.
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
if ~exist(outdir, 'dir'); mkdir(outdir); end
arms = {'H-Plain', 'H-Plain-C', 'H-Rep', 'H-Rep-C-Shared', 'H-Rep-C-Distinct', ...
    'H-Rep-C-Frozen', 'H-Rep-C-Init', 'H-Dup', ...
    'E-Plain', 'E-Plain-C', 'E-Rep', 'E-Rep-C'};
dims = [4, 8];
lrs = [1e-3, 3e-3, 1e-2];
seeds = [11, 12, 13];
steps = 400; bs = 64;
rows = {};
for d = dims
    Btr = gen_lorentz_batch(struct('d', d, 'N', 512, 'seed', 90 + d));
    Bva = gen_lorentz_batch(struct('d', d, 'N', 256, 'seed', 190 + d));
    Bte = gen_lorentz_batch(struct('d', d, 'N', 256, 'seed', 290 + d));
    for ai = 1:numel(arms)
        name = arms{ai};
        if strncmp(name, 'E-', 2)
            BtrU = slice_targets(Btr); BvaU = slice_targets(Bva); BteU = slice_targets(Bte);
        else
            BtrU = Btr; BvaU = Bva; BteU = Bte;
        end
        best = struct('lr', NaN, 'val', inf);
        for li = 1:numel(lrs)
            G = build_arm(name, d, struct('eta', 0.5, 'seed', seeds(1), 'wmode', 'equal'));
            G = finalize_stats(G, BtrU);
            if ~(isfield(G, 'freeze_init') && G.freeze_init) && ~strcmp(name, 'H-Rep-C-Frozen')
                G.freeze_stats = false;
            end
            [G, ~] = train_arm(G, BtrU, struct('steps', steps, 'lr', lrs(li), 'batch', bs, 'seed', seeds(1)));
            Lv = eval_loss(G, BvaU);
            fprintf('  d=%d %-18s lr=%.0e val=%.5e\n', d, name, lrs(li), Lv);
            if Lv < best.val; best = struct('lr', lrs(li), 'val', Lv); end
        end
        for si = 1:numel(seeds)
            G = build_arm(name, d, struct('eta', 0.5, 'seed', seeds(si), 'wmode', 'equal'));
            G = finalize_stats(G, BtrU);
            if ~(isfield(G, 'freeze_init') && G.freeze_init) && ~strcmp(name, 'H-Rep-C-Frozen')
                G.freeze_stats = false;
            end
            L0 = eval_loss(G, BvaU);
            t0 = tic;
            [G, hist] = train_arm(G, BtrU, struct('steps', steps, 'lr', best.lr, 'batch', bs, 'seed', seeds(si)));
            el = toc(t0);
            Lv = eval_loss(G, BvaU);
            Lte = eval_loss(G, BteU);
            Ltr = eval_loss(G, BtrU);
            foldr = fold_rel(G, BtrU);
            bd = batch_dep_after(G, Btr);
            pcount = param_count(G);
            cert_ok = cert_status(G);
            rows(end + 1, :) = {num_str(d), name, num_str(seeds(si)), num_str(best.lr), ...
                num_str(steps), num_str(pcount), num_str(L0), num_str(Lv), num_str(Lte), ...
                num_str(Ltr), num_str((L0 - Lv) / max(1e-12, abs(L0))), num_str(foldr), ...
                num_str(bd), num_str(el), num_str(cert_ok)}; %#ok<SAGROW>
            fprintf('d=%d %-18s seed=%d lr=%.0e val %.4e -> %.4e (rel %.3f) fold %.1e bd %.1e p=%d\n', ...
                d, name, seeds(si), best.lr, L0, Lv, (L0 - Lv) / max(1e-12, abs(L0)), foldr, bd, pcount);
        end
    end
end
header = {'d', 'arm', 'seed', 'lr', 'steps', 'params', 'val_init', 'val_final', ...
    'test_final', 'train_final', 'rel_improvement', 'fold_rel', 'batchdep', 'seconds', 'cert_ok'};
write_csv(fullfile(outdir, 's11_runs.csv'), header, rows);
fprintf('wrote s11_runs.csv (%d rows)\n', size(rows, 1));

function B = slice_targets(B)
B.Y = B.Y(2:end, :);
end

function L = eval_loss(G, B)
G.guide = B.guide;
[Y, ~, ~] = group_forward(G, B.X, struct('mode', 'eval'));
if strcmp(G.kind, 'euclid')
    [L, ~] = pair_loss(Y, B.Y, 'euclid_mse');
else
    [L, ~] = pair_loss(Y, B.Y, 'lorentz_mse');
end
L = double(L);
end

function v = cert_status(G)
switch G.kind
    case {'plain', 'plain_c'}
        v = double(cone_certify(G.M));
    case 'ilsr'
        v = double(cone_certify(ilsrbn_fold(G)));
    case 'euclid'
        v = NaN;
end
end

function r = fold_rel(G, B)
G.guide = B.guide;
[Ye, ~, ~] = group_forward(G, B.X, struct('mode', 'eval'));
switch G.kind
    case 'ilsr'; M = ilsrbn_fold(G);
    case 'plain'
        [~, rep] = normalize_repair(G.M * B.X);
        r = rep; return
    case 'plain_c'
        [C, ~] = center_boost(G.cbar, G.eta(1));
        [~, rep] = normalize_repair(C * G.M * B.X);
        r = rep; return
    case 'euclid'
        K = numel(G.Ws); w = softmax_w(G.alpha);
        M = zeros(size(G.Ws{1})); bb = zeros(size(G.bs{1}));
        for i = 1:K; M = M + w(i) * G.Ws{i}; bb = bb + w(i) * G.bs{i}; end
        Xe = B.X(2:end, :);
        Yf = M * Xe + bb - G.bmean;
        r = max(abs(Ye(:) - Yf(:))) / max(1e-30, max(abs(Ye(:))));
        return
    otherwise
        error('s11:kind', 'unknown');
end
Yf = normalize_checked(M * B.X);
r = max(abs(Ye(:) - Yf(:))) / max(1e-30, max(abs(Ye(:))));
end

function v = batch_dep_after(G, B)
idx = (1:32).';
G1 = G; G2 = G;
c1 = (33:64).'; c2 = (65:96).';
G1.guide = B.guide([idx; c1]); G2.guide = B.guide([idx; c2]);
Y1 = group_forward(G1, [B.X(:, idx), B.X(:, c1)], struct('mode', 'train'));
Y2 = group_forward(G2, [B.X(:, idx), B.X(:, c2)], struct('mode', 'train'));
v = norm(Y1(:, 1:32) - Y2(:, 1:32), 'fro') / max(1e-30, norm(Y1(:, 1:32), 'fro'));
end

function n = param_count(G)
switch G.kind
    case 'ilsr'
        n = numel(G.alpha);
        for i = 1:numel(G.P.kind)
            if ~strcmp(G.P.kind{i}, 'I')
                n = n + numel(G.P.b{i}) + numel(G.P.raw{i});
            end
        end
    case {'plain', 'plain_c'}
        n = numel(G.M);
    case 'euclid'
        n = numel(G.alpha);
        for i = 1:numel(G.Ws); n = n + numel(G.Ws{i}) + numel(G.bs{i}); end
    otherwise
        n = 0;
end
end
