function [dM, acc] = cone_feasible_step(M, dM, maxback, tol)
% CONE_FEASIBLE_STEP  Backtracking so that M - dM keeps the cone certificate.
%   Returns the accepted step and whether it succeeded.  A failed step is
%   reported, never silently clamped.
if nargin < 3 || isempty(maxback); maxback = 12; end
if nargin < 4 || isempty(tol); tol = 1e-10; end
acc = false;
for k = 1:maxback
    ok = cone_certify(M - dM, tol);
    if ok
        acc = true;
        return
    end
    dM = 0.5 * dM;
end
dM = zeros(size(dM));
end
