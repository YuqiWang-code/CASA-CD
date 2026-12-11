function grad = euclid_backward(G, cache, GY)
% EUCLID_BACKWARD  Analytic gradients of the Euclidean chart arm.
K = numel(G.Ws);
w = cache.w;
grad = struct('alpha', zeros(K, 1), 'Ws', {cell(1, K)}, 'bs', {cell(1, K)});
gw = zeros(K, 1);
for i = 1:K
    grad.Ws{i} = w(i) * (GY * cache.Xe.');
    grad.bs{i} = w(i) * sum(GY, 2);
    gw(i) = sum(sum(GY .* (G.Ws{i} * cache.Xe + G.bs{i})));
end
grad.alpha = w .* (gw - sum(w .* gw));
if isfield(G, 'learn_w') && ~G.learn_w
    grad.alpha = zeros(K, 1);
end
end
