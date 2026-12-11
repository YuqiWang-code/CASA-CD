function [prm, direct] = lc_init_pair(d)
% LC_INIT_PAIR  Matched initialisation for the rep/direct parameterisations.
%   prm    : raw (softplus) parameters of H-Rep-LC
%   direct : effective coefficients of H-Plain-LC at the same folded kernel
% Init (before any scaling): c0=0.30, c_other=0.025, i=0.30, h=v=0.025.
% The scale is arbitrary (normalised output invariant); it is kept fixed.
if nargin < 1, d = 8; end %#ok<NASGU>
c = 0.025 * ones(3,3); c(2,2) = 0.30;
h = [0.025 0.025];
v = [0.025 0.025];
i = 0.30;
co = struct('c',c,'h',h,'v',v,'i',i);
[kt, ks, a, bmat] = lc_fold(co); %#ok<NASGU>
% direct effective coefficients: u = a with u0 = c0 + i, b sides as h/v
direct.u = a; direct.u(2,2) = c(2,2) + i;   % a0 = u0 + sum(b)
direct.b = bmat;
% rep raw parameters
prm.theta_c = inv_softplus(c);
prm.theta_h = inv_softplus(h);
prm.theta_v = inv_softplus(v);
prm.theta_i = inv_softplus(i);
end
