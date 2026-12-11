function [p, S, step] = adam_step(p, g, S, b1, b2, epsa)
% ADAM_STEP  One Adam update; returns the raw step (before any projection).
if nargin < 4 || isempty(b1); b1 = 0.9; end
if nargin < 5 || isempty(b2); b2 = 0.999; end
if nargin < 6 || isempty(epsa); epsa = 1e-8; end
S.t = S.t + 1;
step = cell(size(p));
for i = 1:numel(p)
    S.m{i} = b1 * S.m{i} + (1 - b1) * g{i};
    S.v{i} = b2 * S.v{i} + (1 - b2) * (g{i} .^ 2);
    mh = S.m{i} / (1 - b1 ^ S.t);
    vh = S.v{i} / (1 - b2 ^ S.t);
    step{i} = S.lr * mh ./ (sqrt(vh) + epsa);
    p{i} = p{i} - step{i};
end
end
