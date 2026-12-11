function G = finalize_stats(G, B)
% FINALIZE_STATS  Recompute deployment statistics on the full training set.
if isfield(B, 'guide'); G.guide = B.guide; end
switch G.kind
    case 'ilsr'
        G.freeze_stats = false;
        [~, ~, c] = ilsrbn_forward(G, B.X, struct('mode', 'train'));
        for i = 1:numel(G.eta)
            if G.eta(i) > 0; G.rbar{i} = c.ri{i}; end
        end
        G.freeze_stats = true;
    case 'plain_c'
        G.freeze_stats = false;
        [~, ~, c] = group_forward(G, B.X, struct('mode', 'train'));
        G.cbar = c.nu;
        G.freeze_stats = true;
    case 'euclid'
        G.bmean = mean(B.X(2:end, :), 2);
    case 'plain'
        % nothing to freeze
    otherwise
        error('finalize:kind', 'Unknown arm kind "%s".', G.kind);
end
end
