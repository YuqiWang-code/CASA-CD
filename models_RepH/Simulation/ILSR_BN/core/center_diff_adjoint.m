function [gt, gz] = center_diff_adjoint(t, z, GC)
% CENTER_DIFF_ADJOINT  Adjoint of the linear map v -> center_diff(t,z,v).
%   Given GC = dL/dC, return the gradient with respect to (t,z).
z = z(:);
t = double(t);
d = numel(z);
gtt = GC(1, 1);
gtz = GC(1, 2:end).';
gzt = GC(2:end, 1);
Gzz = GC(2:end, 2:end);
gt = gtt - (z.' * Gzz * z) / (1 + t) ^ 2;
gz = -(gtz + gzt) + ((Gzz + Gzz.') * z) / (1 + t);
end
