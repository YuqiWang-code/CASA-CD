function D = s5_make_dict(d, K, st)
% S5_MAKE_DICT  Fixed geometric dictionary: I + rotations + boosts.
%   D{1} = I, next floor((K-1)/2) entries are rotations, the rest boosts.
m = d + 1;
D = cell(1, K);
D{1} = eye(m);
nrot = floor((K-1)/2);
nboost = K - 1 - nrot;
for j = 1:nrot
    th = 1.2 * randn(st, d*(d-1)/2, 1);
    D{1+j} = lorentz_rotation(rotation_givens(th));
end
for j = 1:nboost
    b = 0.8 * randn(st, d, 1);
    D{1+nrot+j} = lorentz_boost(b);
end
end
