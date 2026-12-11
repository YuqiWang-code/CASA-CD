function [Y, mag] = normalize_repair(S)
% NORMALIZE_REPAIR  normalize_checked with a projection fallback.
%   Future-timelike vectors are normalized exactly as normalize_checked does.
%   A vector that left the cone (q <= 0 or t <= 0) is repaired by changing
%   only its time coordinate: t' = sqrt(|z|^2 + 1), which is the orthogonal
%   projection of the point onto the upper Lorentz hyperboloid along the time
%   axis.  The relative repair magnitude is returned so the caller can report
%   how much non-linearity a free matrix needs to stay legal.
if isempty(S); Y = S; mag = 0; return; end
Sd = double(S);
q = Sd(1, :) .^ 2 - sum(Sd(2:end, :) .^ 2, 1);
bad = ~isfinite(q) | q <= 0 | Sd(1, :) <= 0 | any(~isfinite(Sd), 1);
Y = Sd;
if any(bad)
    zs = Sd(2:end, bad);
    Y(1, bad) = sqrt(sum(zs .^ 2, 1) + 1);
end
sq = sqrt(max(Y(1, :) .^ 2 - sum(Y(2:end, :) .^ 2, 1), realmin));
Y = Y ./ sq;
mag = norm(Y - Sd, 'fro') / max(1e-30, norm(Sd, 'fro'));
Y = cast(Y, 'like', S);
end
