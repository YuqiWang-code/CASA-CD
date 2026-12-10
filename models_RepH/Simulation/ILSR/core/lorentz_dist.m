function D = lorentz_dist(X, Y)
% LORENTZ_DIST  Geodesic distance on H^d (positive), stable near coincident points.
if nargin < 2 || isempty(Y)
    Y = X;
end
D2 = lorentz_dist2(X, Y);
D  = sqrt(max(D2, 0));
end
