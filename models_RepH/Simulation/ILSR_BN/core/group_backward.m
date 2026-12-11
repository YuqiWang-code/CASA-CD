function grad = group_backward(G, cache, GY)
% GROUP_BACKWARD  Analytic gradients for every arm kind (double precision).
GY = double(GY);
switch G.kind
    case 'ilsr'
        [grad, ~] = ilsrbn_backward(G, cache, GY, false);
    case 'plain'
        GS = normalize_backward(cache.S, GY);
        grad.M = GS * cache.X.';
    case 'plain_c'
        GS = normalize_backward(cache.S, GY);
        GM1 = cache.C.' * GS * cache.X.';
        if isempty(cache.r0)
            % Statistics frozen: C is a constant map, only M is trained.
            grad.M = GM1;
            return
        end
        GC = GS * cache.S0.';
        [gte, gze] = center_diff_adjoint(cache.mueta(1), cache.mueta(2:end), GC);
        [gnu, ~] = partial_center_adjoint(cache.nu, G.eta(1), gte, gze);
        gr0 = normalize_backward(cache.r0, gnu);
        gY0 = gr0 * cache.a.';
        gS0 = normalize_backward(cache.S0, gY0);
        GM2 = gS0 * cache.X.';
        grad.M = GM1 + GM2;
    case 'euclid'
        grad = euclid_backward(G, cache, GY);
    otherwise
        error('group:kind', 'Unknown arm kind "%s".', G.kind);
end
end
