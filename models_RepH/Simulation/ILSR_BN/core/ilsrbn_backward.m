function [grad, gX] = ilsrbn_backward(G, cache, GY, wantX)
% ILSRBN_BACKWARD  Analytic backward through the centring multi-branch forward.
%   Y = N( sum_i w_i C_i L_i X ),  mu_i = L_i N(r_i),  C_i = C(mu_i^(eta_i))
%   grad.alpha, grad.b{i}, grad.raw{i}
%   gX: gradient with respect to X including the (training-time) batch
%   statistics path; empty unless wantX is true.
if nargin < 4 || isempty(wantX); wantX = false; end
K = cache.K;
X = cache.X;
w = cache.w;
GS = normalize_backward(cache.S, double(GY));
GM = cell(1, K);
gw = zeros(K, 1);
for i = 1:K
    GM{i} = w(i) * (GS * X.');
    gw(i) = sum(sum(GS .* (cache.Mi{i} * X)));
end
grad = struct();
grad.alpha = w .* (gw - sum(w .* gw));
grad.b = cell(1, K);
grad.raw = cell(1, K);
if wantX
    gX = zeros(size(X));
else
    gX = [];
end
for i = 1:K
    Li = G.Ls{i};
    GL = cache.Ci{i}.' * GM{i};
    if G.eta(i) > 0
        GC = GM{i} * Li.';
        mueta = cache.mueta{i};
        [g_te, g_ze] = center_diff_adjoint(mueta(1), mueta(2:end), GC);
        [gmu, ~] = partial_center_adjoint(cache.mui{i}, G.eta(i), g_te, g_ze);
        GL = GL + gmu * cache.nu{i}.';
        if wantX
            % statistics path: mu = L nu, nu = N(r), r = X a
            gnu = Li.' * gmu;
            gr = normalize_backward(cache.ri{i}, gnu);
            gX = gX + gr * (cache.a{i}.');
        end
    end
    if wantX
        gX = gX + w(i) * (Li.' * cache.Ci{i}.' * GS);
    end
    g = branch_param_grads(G.P.kind{i}, G.P, G.parts{i}, i, GL);
    grad.b{i} = g.b;
    grad.raw{i} = g.raw;
end
end
