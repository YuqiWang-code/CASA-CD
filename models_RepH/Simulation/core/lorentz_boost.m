function B = lorentz_boost(rho, d)
% 洛伦兹 boost（洛伦兹群元素，作用在 R^{n+1} 环境坐标，保持双曲面不变）
%   rho: rapidity; d: n x 1 单位方向
%   B = [ch, sh*d'; sh*d, I + (ch-1)*d*d'],  ch=cosh(rho), sh=sinh(rho)
n = numel(d); d = d ./ norm(d);
ch = cosh(rho); sh = sinh(rho);
B = [ch, sh.*d'; sh.*d, eye(n) + (ch-1).*(d*d')];
end
