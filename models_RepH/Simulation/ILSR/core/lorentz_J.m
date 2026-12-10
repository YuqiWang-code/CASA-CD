function J = lorentz_J(m)
% LORENTZ_J  Minkowski metric diag(-1, 1, ..., 1), m = d + 1.
J = diag([-1, ones(1, m-1)]);
end
