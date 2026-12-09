function d2 = lorentz_dist2(x, y, c)
% 洛伦兹距离平方: d(x,y) = (1/sqrt(c)) * arccosh(-c*<x,y>_L)
%   x, y: (n+1) x N 流形上的点
al = -c .* (-x(1,:).*y(1,:) + sum(x(2:end,:).*y(2:end,:), 1));
al = max(al, 1 + 1e-14);
d2 = (acosh(al) ./ sqrt(c)).^2;
end
