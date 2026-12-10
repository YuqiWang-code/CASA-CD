function [G, hist] = s5_train_adam(G, X, Y, lr, OPTS)
% S5_TRAIN_ADAM  Adam with optional sampled cone-feasibility backtracking.
beta1 = 0.9; beta2 = 0.999; eps = 1e-8;
Mv = cell(1, numel(G.params)); Vv = cell(1, numel(G.params));
for i = 1:numel(G.params)
    Mv{i} = zeros(size(G.params{i})); Vv{i} = zeros(size(G.params{i}));
end
N = size(X, 2);
hist.step = []; hist.val = []; hist.best_step = OPTS.steps;
st = RandStream('mt19937ar', 'Seed', 777);
for it = 1:OPTS.steps
    idx = randperm(st, N);
    idx = idx(1:min(OPTS.batch, N));
    [~, grads] = s5_group_loss(G, X(:, idx), Y(:, idx));
    for i = 1:numel(G.params)
        Mv{i} = beta1*Mv{i} + (1-beta1)*grads{i};
        Vv{i} = beta2*Vv{i} + (1-beta2)*(grads{i}.^2);
        mh = Mv{i} / (1 - beta1^it);
        vh = Vv{i} / (1 - beta2^it);
        step = lr * mh ./ (sqrt(vh) + eps);
        if strcmp(G.kind, 'cone')
            step = s5_cone_feasible_step(G.params{1}, step, X, G.m);
        end
        G.params{i} = G.params{i} - step;
    end
    if mod(it, 20) == 0 || it == 1
        hist.step(end+1) = it;
        hist.val(end+1) = s5_eval_group(G, X, Y);
    end
end
% first sampled step within 5% of the final training loss
if ~isempty(hist.val)
    thr = 1.05 * hist.val(end);
    k0 = find(hist.val <= thr, 1, 'first');
    if ~isempty(k0); hist.best_step = hist.step(k0); end
end
end
