function S = s5_group_pre(G, X)
% S5_GROUP_PRE  Pre-normalization map M(X) (columns in the future cone).
switch G.kind
    case {'dict_direct', 'dict_rep', 'dict_rot', 'dict_boost', 'dict_dup'}
        if strcmp(G.kind, 'dict_rep')
            p = s5_rep_params(G);
        else
            p = softmax_logits(G.params{1});
        end
        switch G.kind
            case 'dict_direct'; Dl = G.D;
            case 'dict_rot';    Dl = G.rot;
            case 'dict_boost';  Dl = G.bo;
            case 'dict_dup';    Dl = G.dup;
            otherwise;          Dl = G.D;   % dict_rep
        end
        S = zeros(G.m, size(X, 2));
        for j = 1:numel(p)
            S = S + p(j) * (Dl{j} * X);
        end
    case 'ilsr'
        Lb = s5_ilsr_branch_list(G.params{1}, G.params{2}, G.d);
        w = softmax_logits(G.params{3});
        S = zeros(G.m, size(X, 2));
        for i = 1:numel(w)
            S = S + w(i) * (Lb{i} * X);
        end
    case 'cone'
        S = G.params{1} * X;
    case 'single'
        [U, ~] = rotation_cayley(G.params{1});
        B = lorentz_boost(G.params{2});
        S = blkdiag(1, U) * B * X;
    case 'e_plain'
        S = [ones(1, size(X, 2)); G.params{1} * X(2:end, :)];
    case 'e_rep'
        w = softmax_logits(G.params{1});
        Z = X(2:end, :);
        S2 = zeros(G.d, size(X, 2));
        for j = 1:numel(w)
            S2 = S2 + w(j) * (G.Ed{j} * Z);
        end
        S = [ones(1, size(X, 2)); S2];
    otherwise
        error('s5:badKind', 'bad kind %s', G.kind);
end
end
