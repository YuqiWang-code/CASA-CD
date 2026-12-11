function Y = lc_direct_forward(X, dir)
% LC_DIRECT_FORWARD  H-Plain-LC: thirteen effective coefficients, no branches.
%   dir.u (3x3), dir.b (3x3 with the four cross positions).  Forward is the
%   folded structured convolution directly (raw path).
kt = dir.u + dir.b;
ks = dir.u - dir.b;
if any(kt(:) < abs(ks(:)) - 1e-12)
    error('LC:IllegalKernel','kt < |ks|.');
end
[Y, ~] = lc_forward_folded(X, kt, ks);
end
