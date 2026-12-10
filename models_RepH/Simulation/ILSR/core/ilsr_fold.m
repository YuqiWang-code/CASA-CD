function M = ilsr_fold(Ls, w)
% ILSR_FOLD  Equivalent single deployment matrix  M = sum_i w_i L_i.
% M is a positive combination of Lorentz isometries.  It maps the future
% cone into itself but in general does NOT satisfy M'JM = J, so a single
% Lorentz normalization N_L(M X) must be kept on the deployment path.
m = size(Ls{1}, 1);
M = zeros(m, 'like', Ls{1});
for i = 1:numel(Ls)
    M = M + w(i) * Ls{i};
end
end
