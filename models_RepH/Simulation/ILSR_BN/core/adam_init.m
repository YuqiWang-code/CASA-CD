function S = adam_init(params, lr)
% ADAM_INIT  First/second moment buffers for a cell array of parameters.
S.m = cell(size(params));
S.v = cell(size(params));
for i = 1:numel(params)
    S.m{i} = zeros(size(params{i}));
    S.v{i} = zeros(size(params{i}));
end
S.t = 0;
S.lr = lr;
end
