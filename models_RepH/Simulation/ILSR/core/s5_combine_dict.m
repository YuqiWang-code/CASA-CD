function M = s5_combine_dict(D, w, idx)
% S5_COMBINE_DICT  Convex combination of dictionary atoms.
w = w(:) / sum(w);
M = zeros(size(D{1}));
for t = 1:numel(idx)
    M = M + w(t) * D{idx(t)};
end
end
