function [M, info] = ilsrbn_fold(G)
% ILSRBN_FOLD  Merge the frozen multi-branch eval graph into one matrix.
%   M = sum_i w_i * Cbar_i * L_i, and Y = N_L(M X) equals the eval forward
%   in exact arithmetic because every factor is input independent.
K = numel(G.Ls);
m = G.m;
w = softmax_w(G.alpha);
M = zeros(m);
info.eta = G.eta;
info.mui = cell(1, K);
info.Ci = cell(1, K);
for i = 1:K
    Li = G.Ls{i};
    if G.eta(i) == 0
        C = eye(m);
        info.mui{i} = [];
    else
        if isempty(G.rbar{i})
            error('ilsrbn:stats', 'Branch %d has no frozen statistics.', i);
        end
        nu = normalize_checked(G.rbar{i});
        mu = Li * nu;
        C = center_boost(mu, G.eta(i));
        info.mui{i} = mu;
    end
    info.Ci{i} = C;
    M = M + w(i) * (C * Li);
end
end
