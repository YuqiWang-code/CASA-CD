function dM = s5_cone_feasible_step(M, dM, Xprobe, m)
% S5_CONE_FEASIBLE_STEP  Sampled feasibility backtracking for the direct matrix.
%   Requires M_new*Xprobe to stay in the open future cone for the probe set.
%   This is a sampled certificate only; it does not prove global legality.
step = dM;
for k = 0:10
    Mn = M - step;
    C = Mn * Xprobe;
    q = -sum(C .* (lorentz_J(m) * C), 1);
    if all(q > 1e-6) && all(C(1, :) > 0)
        dM = step;
        return;
    end
    step = step / 2;
end
dM = zeros(size(dM));
end
