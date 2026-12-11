function [kt, ks, a, bmat] = lc_fold(co)
% LC_FOLD  Fold the four branches into a structured Lorentz 3x3 convolution.
%   a_delta = c_delta (non-centre), a_0 = c_0 + i + sum(b_delta),
%   K_delta = a_delta*I + b_delta*R = diag(a+b, (a-b) I_d)
%   kt = a + b (time kernel), ks = a - b (spatial kernel).
bmat = zeros(3,3);
bmat(2,1) = co.h(1); bmat(2,3) = co.h(2);
bmat(1,2) = co.v(1); bmat(3,2) = co.v(2);
a = co.c;
a(2,2) = a(2,2) + co.i + sum(co.h) + sum(co.v);
kt = a + bmat;
ks = a - bmat;
if any(kt(:) < abs(ks(:)) - 1e-12)
    error('LC:IllegalKernel','kt < |ks|; folded kernel not cone preserving.');
end
if ~any(kt(:) > 0)
    error('LC:ZeroTimeKernel','All time-kernel coefficients are zero.');
end
end
