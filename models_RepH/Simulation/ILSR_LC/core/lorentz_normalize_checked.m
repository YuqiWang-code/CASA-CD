function [Y, m, q] = lorentz_normalize_checked(S)
% LORENTZ_NORMALIZE_CHECKED  Y = S / sqrt(q(S)), with strict validity checks.
%   S : (d+1) x ... future-timelike array. No silent repair.
q = S(1,:,:).^2 - sum(S(2:end,:,:).^2, 1);
if any(~isfinite(S(:)))
    error('LC:NonFinite','Non-finite entries in S.');
end
if any(~isfinite(q(:)))
    error('LC:NonFiniteQ','Non-finite q(S).');
end
if any(q(:) <= 0)
    error('LC:IllegalCone','q(S) <= 0: S not in the future light cone (min q = %.3e).', min(q(:)));
end
if any(S(1,:,:) <= 0, 'all')
    error('LC:IllegalTime','Non-positive time coordinate in S.');
end
m = sqrt(q);
Y = S ./ m;
end
