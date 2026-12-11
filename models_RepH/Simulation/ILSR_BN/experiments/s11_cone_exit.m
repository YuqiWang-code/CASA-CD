% S11a  How fast does a free (unconstrained) Lorentz matrix leave the legal set?
% Trains M with Adam on the controlled fitting task and records, after every
% step, the fraction of training points whose image is not future timelike
% (q = -t^2 + |x_s|^2 >= 0 is the illegal side in the project convention).
clear; clc;
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', 'core')));
addpath(genpath(fullfile(here, '..', '..', 'ILSR', 'core')));
outdir = fullfile(here, '..', 'results');
d = 4; m = d + 1;
B = gen_lorentz_batch(struct('d', d, 'N', 512, 'seed', 94));
G = build_arm('H-Plain', d, struct('eta', 0, 'seed', 11));
G.guide = B.guide; G = finalize_stats(G, B);
P = pack_params(G); S = adam_init(P, 1e-2);
q = @(Z) -Z(1, :).^2 + sum(Z(2:end, :).^2, 1);
rows = {};
for t = 1:10
    idx = randperm(512, 64);
    G.guide = B.guide(idx);
    [Y, ~, c] = group_forward(G, B.X(:, idx), struct('mode', 'train'));
    [L, gY] = pair_loss(Y, B.Y(:, idx), 'lorentz_mse');
    gr = group_backward(G, c, gY);
    GP = pack_grads(G, gr);
    [P, S, step] = adam_step(P, GP, S);
    Mold = G.M; dM = step{1};
    for k = 0:12
        trial = Mold - dM;
        Sz = trial * B.X; qq = q(Sz);
        illegal = mean(qq >= 0);
        if illegal == 0; break; end
        dM = 0.5 * dM;
    end
    G.M = trial;
    rows(end + 1, :) = {num_str(t), num_str(L), num_str(norm(dM, 'fro')), num_str(illegal), ...
        num_str(min(qq))}; %#ok<SAGROW>
    fprintf('t=%d loss=%.4e accept_step=%.2e illegal_frac=%.3f minq=%.3e\n', ...
        t, L, norm(dM, 'fro'), illegal, min(qq));
end
write_csv(fullfile(outdir, 's11_free_matrix_exit.csv'), ...
    {'step', 'loss', 'accepted_step_norm', 'illegal_fraction', 'min_q'}, rows);
fprintf('wrote s11_free_matrix_exit.csv\n');
