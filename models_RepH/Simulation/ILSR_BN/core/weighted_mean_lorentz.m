function [nu, r, ess] = weighted_mean_lorentz(X, a)
% WEIGHTED_MEAN_LORENTZ  Normalised Lorentz centroid of a weighted batch.
%   r   = sum_j a_j x_j / sum_j a_j     (ambient weighted mean, future timelike)
%   nu  = N_L(r)
%   ess = (sum a)^2 / sum(a.^2)        effective number of support samples
a = a(:);
if numel(a) ~= size(X, 2)
    error('ilsrbn:support', 'Weight vector does not match the batch size.');
end
if any(~isfinite(a)) || any(a < 0) || sum(a) <= 0
    error('ilsrbn:support', 'Support weights must be finite, nonnegative and nonempty.');
end
r = X * (a / sum(a));
[nu, q] = normalize_checked(r);
if q <= 0
    error('ilsrbn:support', 'Weighted mean left the future cone.');
end
ess = sum(a) ^ 2 / sum(a .^ 2);
end
