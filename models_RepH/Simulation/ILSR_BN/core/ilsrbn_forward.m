function [Y, S, cache] = ilsrbn_forward(G, X, opts)
% ILSRBN_FORWARD  Multi-branch Lorentz forward with training-time centring.
%   mode 'train' uses batch statistics (or frozen ones when G.freeze_stats),
%   mode 'eval' uses the frozen deployment statistics only.
%   Supports are per branch: 'full' | 'high' | 'low' | 'alt'; eta(i)=0
%   disables the centroid of branch i (identity-style branch).
if nargin < 3 || isempty(opts); opts = struct(); end
mode = G.mode;
if isfield(opts, 'mode'); mode = opts.mode; end
X = double(X);
[m, N] = size(X);
K = numel(G.Ls);
w = softmax_w(G.alpha);
if ~isfield(G, 'guide') || isempty(G.guide); G.guide = zeros(1, N); end
S = zeros(m, N);
Mi = cell(1, K); Ci = cell(1, K); mui = cell(1, K); nu = cell(1, K);
mueta = cell(1, K); ai = cell(1, K); ri = cell(1, K);
ess = nan(1, K);
for i = 1:K
    Li = G.Ls{i};
    a = [];
    if G.eta(i) == 0
        Ci{i} = eye(m);
        nu{i} = []; mui{i} = []; mueta{i} = []; ri{i} = [];
    else
        if strcmp(mode, 'train') && ~G.freeze_stats
            a = support_weights(G.support{i}, G.guide, N, G.epsw);
            [nu{i}, ri{i}, ess(i)] = weighted_mean_lorentz(X, a);
        else
            if isempty(G.rbar{i})
                error('ilsrbn:stats', 'Frozen statistics requested but rbar{%d} is empty.', i);
            end
            ri{i} = G.rbar{i};
            nu{i} = normalize_checked(G.rbar{i});
        end
        mui{i} = Li * nu{i};
        [Ci{i}, mueta{i}] = center_boost(mui{i}, G.eta(i));
    end
    ai{i} = a;
    Mi{i} = Ci{i} * Li;
    S = S + w(i) * (Mi{i} * X);
end
Y = normalize_checked(S);
cache = struct();
cache.mode = mode; cache.X = X; cache.S = S; cache.w = w; cache.K = K; cache.N = N;
cache.Mi = Mi; cache.Ci = Ci; cache.mui = mui; cache.nu = nu; cache.mueta = mueta;
cache.a = ai; cache.ri = ri; cache.ess = ess;
end
