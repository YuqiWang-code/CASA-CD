function GP = pack_grads(G, gr)
% PACK_GRADS  Flatten gradients in the same order as pack_params.
switch G.kind
    case 'ilsr'
        K = numel(G.P.kind);
        GP = {gr.alpha};
        for i = 1:K
            if strcmp(G.P.kind{i}, 'I'); GP{end + 1} = []; else; GP{end + 1} = gr.b{i}; end
        end
        for i = 1:K
            if strcmp(G.P.kind{i}, 'I'); GP{end + 1} = []; else; GP{end + 1} = gr.raw{i}; end
        end
        if isfield(G, 'learn_w') && ~G.learn_w
            GP{1} = zeros(size(GP{1}));
        end
    case {'plain', 'plain_c'}
        GP = {gr.M};
    case 'euclid'
        GP = {gr.alpha};
        for i = 1:numel(gr.Ws); GP{end + 1} = gr.Ws{i}; end
        for i = 1:numel(gr.bs); GP{end + 1} = gr.bs{i}; end
        if isfield(G, 'learn_w') && ~G.learn_w; GP{1} = zeros(size(GP{1})); end
    otherwise
        error('pack:kind', 'Unknown arm kind "%s".', G.kind);
end
GP = GP(:);
end
