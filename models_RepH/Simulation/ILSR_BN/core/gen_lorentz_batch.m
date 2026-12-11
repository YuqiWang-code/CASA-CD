function B = gen_lorentz_batch(opts)
% GEN_LORENTZ_BATCH  Synthetic Lorentz batches for the controlled fitting task.
%   Samples tangent-space Gaussians around a base point, then applies a smooth
%   nonlinear target map that is NOT a Lorentz isometry, so the arms differ in
%   expressivity.
if nargin < 1 || isempty(opts); opts = struct(); end
d = getopt(opts, 'd', 8);
N = getopt(opts, 'N', 256);
seed = getopt(opts, 'seed', 1);
scale = getopt(opts, 'scale', 0.6);
offset = getopt(opts, 'offset', 1.0);
noise = getopt(opts, 'noise', 0.05);
state = rng(seed);
base = [cosh(offset); zeros(d, 1)];
X = zeros(d + 1, N);
for j = 1:N
    X(:, j) = exp_map(base, randn(d, 1) * scale, d);
    if noise > 0
        X(:, j) = exp_map(X(:, j), randn(d, 1) * noise, d);
    end
end
guide = 1 ./ (1 + exp(-(2.5 * X(2, :) - 0.4)));
B = struct('X', X, 'guide', guide, 'seed', seed, 'd', d);
B.Y = target_map(B.X);
rng(state);
end

function y = exp_map(p, z, d)
% exp_p(v) with v = z + <p,(0;z)>_L p (Lorentz-orthogonal projection).
m = d + 1;
v0 = [0; z];
c = p(2:end).' * z;           % <p, v0>_L = -s.z  ->  c = s.z
v = v0 + c * p;               % <p, v>_L = 0
nv = sqrt(max(-sum(v .* (diag([1, -ones(1, m - 1)]) * v), 1), 0));
if nv < 1e-12
    y = p;
    return
end
y = cosh(nv) * p + sinh(nv) * v / nv;
y = normalize_checked(y);
end

function Y = target_map(X)
% Smooth nonlinear map mixing time and space (deliberately not an isometry).
[m, N] = size(X);
Y = X;
Y(1, :) = X(1, :) + 0.35 * tanh(X(2, :)) + 0.10 * sum(X(2:min(3, m), :), 1);
if m > 2
    Y(2, :) = X(2, :) + 0.25 * tanh(X(1, :)) + 0.10 * X(3, :);
end
for k = 3:m
    Y(k, :) = X(k, :) + 0.08 * tanh(X(k, :) .* X(1, :));
end
for j = 1:N
    Y(:, j) = normalize_checked(Y(:, j));
end
end

function v = getopt(s, name, def)
if isfield(s, name); v = s.(name); else; v = def; end
end
