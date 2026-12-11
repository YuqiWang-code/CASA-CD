function [Y, cache] = euclid_forward(G, X, opts)
% EUCLID_FORWARD  Euclidean chart arm: weighted sum of affine branches.
if nargin < 3 || isempty(opts); opts = struct(); end
mode = G.mode;
if isfield(opts, 'mode'); mode = opts.mode; end
X = double(X);
Xe = X(2:end, :);
K = numel(G.Ws);
w = softmax_w(G.alpha);
Yp = zeros(size(Xe, 1), size(Xe, 2));
for i = 1:K
    Yp = Yp + w(i) * (G.Ws{i} * Xe + G.bs{i});
end
if strcmp(mode, 'train') && ~G.freeze_stats
    bm = mean(Xe, 2);
else
    bm = G.bmean;
end
Y = Yp - bm;
cache = struct('Xe', Xe, 'Yp', Yp, 'bm', bm, 'w', w, 'Y', Y, 'mode', mode);
end
