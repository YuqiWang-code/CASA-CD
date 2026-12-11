function [ok, lam, info] = cone_certify(M, tol)
% CONE_CERTIFY  Sufficient certificate that M maps the future cone into itself.
%   G = diag(1,-I).  If the first row (a,b^T) has a > ||b|| and there is
%   lambda > 0 with  M'GM - lambda*G >= 0  (Euclidean PSD), then
%   q(Mx) >= lambda*q(x) > 0 for every future timelike x.
%
%   The feasible lambda set {W - lambda*G >= 0} is a convex interval because
%   the map is affine in lambda and the PSD cone is convex; f(lambda) =
%   min(eig(W - lambda*G)) is concave, so the maximum is found by a golden
%   section search (small dimensions only).
if nargin < 2 || isempty(tol); tol = 1e-10; end
m = size(M, 1);
G = diag([1, -ones(1, m - 1)]);
row = M(1, 1);
bb = M(1, 2:end).';
rowok = row > norm(bb);
W = M.' * G * M;
W = 0.5 * (W + W.');
scale = max(1, max(abs(W(:))));
f = @(lam) min(eig(W - lam * G));
B = 2 * max(1, norm(W, 'fro')) + 1;
lo = -B; hi = B;
phi = (sqrt(5) - 1) / 2;
c = hi - phi * (hi - lo); d = lo + phi * (hi - lo);
fc = f(c); fd = f(d);
for it = 1:200
    if fc > fd
        hi = d; d = c; fd = fc; c = hi - phi * (hi - lo); fc = f(c);
    else
        lo = c; c = d; fc = fd; d = lo + phi * (hi - lo); fd = f(d);
    end
    if hi - lo < 1e-14 * (1 + abs(lo) + abs(hi)); break; end
end
lam = 0.5 * (lo + hi);
fstar = f(lam);
info.rowok = rowok;
info.scale = scale;
info.min_eig = fstar;
info.max_lambda = lam;
ok = rowok && lam > tol && fstar >= -tol * scale;
if ~ok && nargout < 2
    return
end
end
