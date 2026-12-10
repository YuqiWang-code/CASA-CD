function M = s5_ilsr_target(d, st)
% S5_ILSR_TARGET  Target map of the ILSR family: 0.5 I + 0.2 R + 0.2 B + 0.1 BR.
R = lorentz_rotation(rotation_givens(0.9 * randn(st, d*(d-1)/2, 1)));
B = lorentz_boost(0.9 * randn(st, d, 1));
M = 0.5*eye(d+1) + 0.2*R + 0.2*B + 0.1*(B*R);
end
