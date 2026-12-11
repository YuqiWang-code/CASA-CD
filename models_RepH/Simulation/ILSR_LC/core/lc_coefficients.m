function co = lc_coefficients(prm)
% LC_COEFFICIENTS  Non-negative branch coefficients from raw parameters.
%   prm.theta_c (3x3), prm.theta_h (1x2), prm.theta_v (1x2), prm.theta_i (1x1)
%   co.c (3x3), co.h (1x2), co.v (1x2), co.i (1x1) -- all >= 0.
co.c = softplus(prm.theta_c);
co.h = softplus(prm.theta_h);
co.v = softplus(prm.theta_v);
co.i = softplus(prm.theta_i);
end
