function J = lorentz_J(d)
% LORENTZ_J  Metric J = diag(1,-1,...,-1), time-first.
J = diag([1, -ones(1,d)]);
end
