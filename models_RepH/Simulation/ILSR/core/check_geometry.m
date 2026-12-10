function info = check_geometry(X, tol)
% CHECK_GEOMETRY  Verify that columns of X are points of the upper hyperboloid.
%   info.manifold_err : max |<X,X>_L + 1|
%   info.min_time     : min time coordinate (must be > 0)
%   info.finite       : no NaN / Inf
%   info.ok           : all checks below tol
if nargin < 2 || isempty(tol)
    tol = 1e-12;
end
m = size(X, 1);
J = lorentz_J(m);
quad = sum(X .* (J * X), 1);
info.manifold_err = max(abs(quad + 1));
info.min_time     = min(X(1, :));
info.max_time     = max(X(1, :));
info.finite       = all(isfinite(X(:)));
info.ok = info.finite && (info.manifold_err <= tol) && (info.min_time > 0);
end
