function P = pack_params(G)
% PACK_PARAMS  Flatten an arm's trainable arrays into a cell array.
switch G.kind
    case 'ilsr'
        K = numel(G.P.kind);
        P = [{G.alpha}];
        for i = 1:K
            if strcmp(G.P.kind{i}, 'I'); P{end + 1} = []; else; P{end + 1} = G.P.b{i}; end
        end
        for i = 1:K
            if strcmp(G.P.kind{i}, 'I'); P{end + 1} = []; else; P{end + 1} = G.P.raw{i}; end
        end
    case {'plain', 'plain_c'}
        P = {G.M};
    case 'euclid'
        P = [{G.alpha}];
        for i = 1:numel(G.Ws); P{end + 1} = G.Ws{i}; end
        for i = 1:numel(G.bs); P{end + 1} = G.bs{i}; end
    otherwise
        error('pack:kind', 'Unknown arm kind "%s".', G.kind);
end
P = P(:);
end
