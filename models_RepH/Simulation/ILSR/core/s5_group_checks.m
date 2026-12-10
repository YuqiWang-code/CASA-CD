function [fc, gc] = s5_group_checks(G, X, Y)
% S5_GROUP_CHECKS  Fold consistency and gradient magnitude.
[~, grads] = s5_group_loss(G, X, Y);
gc = 0;
for i = 1:numel(grads)
    gc = max(gc, norm(grads{i}, 'fro') / max(1, numel(grads{i})));
end
switch G.kind
    case 'ilsr'
        Lb = s5_ilsr_branch_list(G.params{1}, G.params{2}, G.d);
        w = softmax_logits(G.params{3});
        M = zeros(G.m);
        for i = 1:numel(w)
            M = M + w(i) * Lb{i};
        end
        fc = max(abs(lorentz_normalize(M*X) - lorentz_normalize(s5_group_pre(G, X))), [], 'all');
    case {'dict_direct', 'dict_rep'}
        if strcmp(G.kind, 'dict_rep'); p = s5_rep_params(G); else; p = softmax_logits(G.params{1}); end
        M = zeros(G.m);
        for j = 1:numel(p)
            M = M + p(j) * G.D{j};
        end
        fc = max(abs(lorentz_normalize(M*X) - lorentz_normalize(s5_group_pre(G, X))), [], 'all');
    otherwise
        fc = 0;
end
end
