function [r, rk] = rank_data(v)
% RANK_DATA  Average ranks (ties share the mean rank); no toolbox required.
v = v(:);
n = numel(v);
[s, order] = sort(v);
rk = zeros(n, 1);
i = 1;
while i <= n
    j = i;
    while j < n && s(j+1) == s(i)
        j = j + 1;
    end
    rk(order(i:j)) = (i + j) / 2;
    i = j + 1;
end
r = rk;
end
