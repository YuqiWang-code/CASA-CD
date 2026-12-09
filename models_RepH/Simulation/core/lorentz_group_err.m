function e = lorentz_group_err(A)
% 洛伦兹群条件 A' g A = g 的残差（最大绝对值），g = diag(-1,1,...,1)
n1 = size(A, 1); n = n1 - 1;
g  = diag([-1, ones(1, n)]);
e  = max(abs(A'*g*A - g), [], 'all');
end
