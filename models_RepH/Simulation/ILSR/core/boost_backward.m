function g = boost_backward(GB, b, dB)
% BOOST_BACKWARD  Gradient with respect to the boost vector b.
%   GB : dL/dB (m x m), dB : (m x m x d) derivatives from lorentz_boost.
g = zeros(numel(b), 1, 'like', b);
for k = 1:numel(b)
    g(k) = sum(sum(GB .* dB(:, :, k)));
end
end
