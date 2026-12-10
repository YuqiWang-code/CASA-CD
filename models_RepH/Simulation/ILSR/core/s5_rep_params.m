function [p, qn, wg] = s5_rep_params(G)
% S5_REP_PARAMS  Hierarchical simplex: p_j = g_h * q_{j|h}.
%   q_{j|h} is the softmax restricted to the group, so sum_j p_j = 1 exactly.
wg = softmax_logits(G.params{1});
qq = softmax_logits(G.params{2});
K = numel(qq); Gg = numel(wg); per = K / Gg;
p = zeros(K, 1); qn = zeros(K, 1);
for g = 1:Gg
    sl = (g-1)*per + (1:per);
    qn(sl) = qq(sl) / sum(qq(sl));
    p(sl) = wg(g) * qn(sl);
end
end
