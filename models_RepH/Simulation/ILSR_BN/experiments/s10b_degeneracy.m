% S10b  Does the centring expansion stay non-degenerate?
% Reference test (design note S10b): with a shared support and full centring,
%     A_i = C(L_i nu) L_i / C(nu)
% must be diag(1, U_i): the centroid boost is cancelled and only a spatial
% rotation survives.  Row/column deviation from [1,0,...,0] and the orthogonality
% error of the spatial block measure that cancellation.  We also measure branch
% differentiation, centroid distances, contraction, effective rank and gradient
% redundancy, and compare against a partial-centring and an independent-support
% design as controls.
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
figdir = fullfile(here, '..', 'figures');
if ~exist(outdir, 'dir'); mkdir(outdir); end
if ~exist(figdir, 'dir'); mkdir(figdir); end
dims = [2, 4, 8];
designs = {'shared_e1', 'shared_e05', 'distinct_e1', 'distinct_e05', 'nocentre'};
rows = {};
for d = dims
    for di = 1:numel(designs)
        name = designs{di};
        switch name
            case 'shared_e1';   arm = 'H-Rep-C-Shared';   eta = 1;
            case 'shared_e05';  arm = 'H-Rep-C-Shared';   eta = 0.5;
            case 'distinct_e1'; arm = 'H-Rep-C-Distinct'; eta = 1;
            case 'distinct_e05';arm = 'H-Rep-C-Distinct'; eta = 0.5;
            case 'nocentre';    arm = 'H-Rep';            eta = 0;
        end
        seed = 31 * d + di;
        G = build_arm(arm, d, struct('eta', eta, 'seed', seed, 'wmode', 'equal'));
        B = gen_lorentz_batch(struct('d', d, 'N', 256, 'seed', seed));
        G.guide = B.guide;
        G = finalize_stats(G, B);
        K = numel(G.Ls); m = d + 1;
        % common reference: full-batch centroid, fully centred
        [nu_full, ~] = weighted_mean_lorentz(B.X, ones(1, size(B.X, 2)) / size(B.X, 2));
        [Cref, ~] = center_boost(nu_full, 1);
        row_err = 0; col_err = 0; orth_err = 0; row_err_centred = 0;
        Mi = cell(1, K); mu = cell(1, K);
        for i = 1:K
            Li = G.Ls{i};
            if G.eta(i) == 0
                Ci = eye(m); nui = nu_full; mu{i} = [];
            else
                if strcmp(name, 'distinct_e1') || strcmp(name, 'distinct_e05')
                    ai = support_weights(G.support{i}, B.guide, size(B.X, 2), G.epsw);
                    [nui, ~] = weighted_mean_lorentz(B.X, ai);
                else
                    nui = nu_full;
                end
                mui = Li * nui;
                [Ci, ~] = center_boost(mui, G.eta(i));
                mu{i} = mui;
            end
            Mi{i} = w_softmax_of(G, i);
            Ai = Ci * Li / Cref;
            r = max(abs(Ai(1, :) - [1, zeros(1, d)]));
            c = max(abs(Ai(:, 1) - [1; zeros(d, 1)]));
            U = Ai(2:end, 2:end);
            o = max(max(abs(U.' * U - eye(d))));
            row_err = max(row_err, r); col_err = max(col_err, c); orth_err = max(orth_err, o);
            if G.eta(i) == eta && eta > 0
                row_err_centred = max(row_err_centred, r);
            end
        end
        % unweighted branch matrices for differentiation / rank
        Mmat = cell(1, K);
        for i = 1:K
            if G.eta(i) == 0; Ci = eye(m); else
                nui = normalize_checked(G.rbar{i}); mui = G.Ls{i} * nui;
                [Ci, ~] = center_boost(mui, G.eta(i));
            end
            Mmat{i} = Ci * G.Ls{i};
        end
        w = softmax_w(G.alpha);
        diffm = 0;
        for i = 2:K
            diffm = max(diffm, norm(w(i) * Mmat{i} - w(1) * Mmat{1}, 'fro') / max(1e-30, norm(w(1) * Mmat{1}, 'fro')));
        end
        gd = 0; cnt = 0;
        for i = 1:K
            for j = i + 1:K
                if ~isempty(mu{i}) && ~isempty(mu{j})
                    gd = gd + lorentz_dist(mu{i}, mu{j}); cnt = cnt + 1;
                end
            end
        end
        if cnt > 0; gd = gd / cnt; end
        % contraction of the averaged branch map relative to the origin
        Ys = zeros(size(B.X));
        for i = 1:K; Ys = Ys + w(i) * (Mmat{i} * B.X); end
        Ys = normalize_checked(Ys);
        dX = acosh(max(B.X(1, :), 1));
        dY = acosh(max(Ys(1, :), 1));
        contraction = median(dY ./ max(dX, 1e-12));
        % effective rank of the stacked weighted branch matrices
        S = zeros(K, m * m);
        for i = 1:K; S(i, :) = reshape(w(i) * Mmat{i}, 1, []); end
        effrank = rank(S, 1e-9 * max(abs(S(:)))) / K;
        % gradient redundancy between the first two branch boosts
        [Y, ~, c] = group_forward(G, B.X, struct('mode', 'train'));
        [~, gY] = pair_loss(Y, B.Y, 'lorentz_mse');
        gr = group_backward(G, c, gY);
        cosine = nan;
        idxb = find(cellfun(@(x) ~isempty(x), gr.b));
        if numel(idxb) >= 2
            g1 = gr.b{idxb(1)}; g2 = gr.b{idxb(2)};
            if norm(g1) > 0 && norm(g2) > 0
                cosine = sum(g1 .* g2) / (norm(g1) * norm(g2));
            end
        end
        rows(end + 1, :) = {num_str(d), name, num_str(row_err_centred), num_str(col_err), ...
            num_str(orth_err), num_str(diffm), num_str(gd), num_str(contraction), ...
            num_str(effrank), num_str(cosine)}; %#ok<SAGROW>
        fprintf(1, 'd=%d %-12s row=%s orth=%s diff=%s gd=%s contract=%s effrank=%s cos=%s\n', ...
            d, name, num_str(row_err_centred), num_str(orth_err), num_str(diffm), ...
            num_str(gd), num_str(contraction), num_str(effrank), num_str(cosine));
        if d == 2 && (strcmp(name, 'shared_e05') || strcmp(name, 'distinct_e05'))
            fig2d(G, B, name, figdir);
        end
    end
end
header = {'d', 'design', 'row_err_centred', 'col_err', 'orth_err', 'branch_diff', ...
    'centroid_dist', 'contraction', 'eff_rank', 'grad_cosine'};
write_csv(fullfile(outdir, 's10b_degeneracy.csv'), header, rows);
disp('wrote s10b_degeneracy.csv');

function wv = w_softmax_of(G, i)
w = softmax_w(G.alpha); wv = w(i);
end

function fig2d(G, B, name, figdir)
d = 2; K = numel(G.Ls);
[th, rr] = meshgrid(linspace(0, 2 * pi, 36), [0.15 0.35 0.6 0.85 1.15]);
Z = [rr(:) .* cos(th(:)), rr(:) .* sin(th(:))].';
Xg = [sqrt(1 + sum(Z .^ 2, 1)); Z];
f = figure('visible', 'off', 'position', [100 100 1200 300]);
for i = 1:K
    if G.eta(i) == 0
        Yi = normalize_checked(G.Ls{i} * Xg);
    else
        nui = normalize_checked(G.rbar{i});
        mui = G.Ls{i} * nui;
        [Ci, ~] = center_boost(mui, G.eta(i));
        Yi = normalize_checked(Ci * G.Ls{i} * Xg);
    end
    z = Yi(2:3, :) ./ (1 + Yi(1, :));
    subplot(1, K, i); hold on; axis equal; axis off;
    for j = 1:size(z, 2)
        plot([0 z(1, j)], [0 z(2, j)], '.', 'color', [.65 .65 .65]);
    end
    plot(z(1, :), z(2, :), 'k.');
    title(sprintf('branch %d', i));
end
print(f, fullfile(figdir, sprintf('s10b_branches_2d_%s.png', name)), '-dpng', '-r120');
close(f);
end
