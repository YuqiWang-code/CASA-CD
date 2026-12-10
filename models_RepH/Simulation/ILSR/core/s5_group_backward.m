function grads = s5_group_backward(G, X, gS)
% S5_GROUP_BACKWARD  Analytic gradients for every arm.
switch G.kind
    case {'dict_direct', 'dict_rot', 'dict_boost', 'dict_dup'}
        switch G.kind
            case 'dict_direct'; Dl = G.D;
            case 'dict_rot';    Dl = G.rot;
            case 'dict_boost';  Dl = G.bo;
            case 'dict_dup';    Dl = G.dup;
            otherwise;          Dl = G.D;
        end
        p = softmax_logits(G.params{1});
        gp = zeros(numel(p), 1);
        for j = 1:numel(p)
            gp(j) = sum(sum(gS .* (Dl{j} * X)));
        end
        grads = {p .* (gp - sum(p .* gp))};
    case 'dict_rep'
        [p, qn, wg] = s5_rep_params(G);
        qq = softmax_logits(G.params{2});
        gp = zeros(numel(p), 1);
        for j = 1:numel(p)
            gp(j) = sum(sum(gS .* (G.D{j} * X)));
        end
        K = numel(qq); Gg = numel(wg); per = K / Gg;
        gq = zeros(K, 1); gw = zeros(Gg, 1);
        for g = 1:Gg
            sl = (g-1)*per + (1:per);
            w = wg(g); Sg = sum(qq(sl));
            gw(g) = sum(gp(sl) .* qn(sl));
            gq(sl) = (w / Sg) * (gp(sl) - sum(gp(sl) .* qn(sl)));
        end
        grads = {wg .* (gw - sum(wg .* gw)), qq .* (gq - sum(qq .* gq))};
    case 'ilsr'
        Lb = s5_ilsr_branch_list(G.params{1}, G.params{2}, G.d);
        w = softmax_logits(G.params{3});
        gw = zeros(numel(w), 1);
        for i = 1:numel(w)
            gw(i) = sum(sum(gS .* (Lb{i} * X)));
        end
        gwt = w .* (gw - sum(w .* gw));
        [graw, gb] = s5_ilsr_param_grads(G, X, gS, w, Lb{2}, Lb{3});
        grads = {graw, gb, gwt};
    case 'cone'
        grads = {gS * X'};
    case 'single'
        [U, C] = rotation_cayley(G.params{1});
        [~, dB] = lorentz_boost(G.params{2});
        R = blkdiag(1, U);
        B = lorentz_boost(G.params{2});
        gM = gS * X';
        gRt = gM * B';
        grads = {cayley_backward(C, gRt(2:end, 2:end)), ...
                 boost_backward(R' * gM, G.params{2}, dB)};
    case 'e_plain'
        grads = {gS(2:end, :) * X(2:end, :)'};
    case 'e_rep'
        p = softmax_logits(G.params{1});
        gp = zeros(numel(p), 1);
        for j = 1:numel(p)
            gp(j) = sum(sum(gS(2:end, :) .* (G.Ed{j} * X(2:end, :))));
        end
        grads = {p .* (gp - sum(p .* gp))};
    otherwise
        error('s5:badKind', 'bad kind %s', G.kind);
end
end
