function L = s5_ilsr_branch_list(raw, b, d)
% S5_ILSR_BRANCH_LIST  The four ILSR branches: I, R, B, B*R.
[U, ~] = rotation_cayley(raw);
R = blkdiag(1, U);
B = lorentz_boost(b);
L = {eye(d+1), R, B, B*R};
end
