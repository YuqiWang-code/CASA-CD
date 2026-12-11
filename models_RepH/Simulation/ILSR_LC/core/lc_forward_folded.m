function [Y, S] = lc_forward_folded(X, kt, ks)
% LC_FORWARD_FOLDED  Deployed single structured Lorentz 3x3 convolution.
%   T(p) = sum_delta kt_delta t(p+delta), Z(p) = sum_delta ks_delta z(p+delta)
%   Y = N([T;Z]).  Padding: replicate (must match the expanded path).
T = zeros(1, size(X,2), size(X,3), 'like', X);
Z = zeros(size(X,1)-1, size(X,2), size(X,3), 'like', X);
for dy = -1:1
    for dx = -1:1
        N = replicate_shift(X,dy,dx);
        T = T + kt(dy+2,dx+2) .* N(1,:,:);
        Z = Z + ks(dy+2,dx+2) .* N(2:end,:,:);
    end
end
S = cat(1, T, Z);
Y = lorentz_normalize_checked(S);
end
