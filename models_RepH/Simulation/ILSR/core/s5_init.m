function INIT = s5_init(d, st)
% S5_INIT  One shared random draw per (d, seed); every arm starts from it.
INIT.raw = 0.6 * randn(st, d*(d-1)/2, 1);
INIT.b   = 0.6 * randn(st, d, 1);
INIT.w   = zeros(4, 1);                       % uniform simplex over 4 branches
Lb = s5_ilsr_branch_list(INIT.raw, INIT.b, d);
INIT.M0 = 0.25*Lb{1} + 0.25*Lb{2} + 0.25*Lb{3} + 0.25*Lb{4};
INIT.p0 = zeros(16, 1);                       % uniform dictionary weights
end
