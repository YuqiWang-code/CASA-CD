function [G, hist] = train_arm(G, B, opts)
% TRAIN_ARM  Adam training loop for one arm on the controlled fitting task.
%   opts.steps (default 400), opts.lr (3e-3), opts.batch (64), opts.seed (1)
%   The batch is drawn without replacement per step; training-time centroid
%   statistics depend on the batch, deployment statistics are recalibrated on
%   the full training split afterwards.
if nargin < 3 || isempty(opts); opts = struct(); end
steps = getopt(opts, 'steps', 400);
lr = getopt(opts, 'lr', 3e-3);
bs = getopt(opts, 'batch', 64);
seed = getopt(opts, 'seed', 1);
verbose = getopt(opts, 'verbose', false);
N = size(B.X, 2);
bs = min(bs, N);
state = rng(seed);
P = pack_params(G);
S = adam_init(P, lr);
hist = struct('loss', nan(1, steps), 'gmax', nan(1, steps), 'acc', true(1, steps));
for t = 1:steps
    idx = randperm(N, bs);
    G.guide = B.guide(idx);
    [Y, ~, cache] = group_forward(G, B.X(:, idx), struct('mode', 'train'));
    if strcmp(G.kind, 'euclid')
        [L, gY] = pair_loss(Y, B.Y(:, idx), 'euclid_mse');
    else
        [L, gY] = pair_loss(Y, B.Y(:, idx), 'lorentz_mse');
    end
    gr = group_backward(G, cache, gY);
    GP = pack_grads(G, gr);
    [P, S, step] = adam_step(P, GP, S);
    [G, acc] = unpack_params(G, P, step, B.X(:, idx));
    hist.loss(t) = L;
    hist.gmax(t) = max(cellfun(@(x) max(abs(x(:))), GP(~cellfun(@isempty, GP))));
    hist.acc(t) = acc;
    if verbose && mod(t, 50) == 0
        fprintf('  step %4d  loss %.5e  gmax %.2e\n', t, L, hist.gmax(t));
    end
end
G.guide = B.guide;
if ~(isfield(G, 'freeze_init') && G.freeze_init)
    G = finalize_stats(G, B);
end
rng(state);
end

function v = getopt(s, name, def)
if isfield(s, name); v = s.(name); else; v = def; end
end
