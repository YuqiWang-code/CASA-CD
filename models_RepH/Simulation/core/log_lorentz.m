function v = log_lorentz(y, c)
% 洛伦兹对数映射 log_o: L^n_c (~ R^{n+1}) -> T_o L^n_c (~ R^n)
%   y: (n+1) x N 流形上的点
%   v: n x N，满足 exp_lorentz(v,c) == y（双射逆）
% 公式: a = arccosh(sqrt(c)*y_0),  v = (a/sqrt(c)) * y_s / ||y_s||
y0 = y(1,:); ys = y(2:end,:);
a  = acosh(sqrt(c) .* y0);        % 1 x N
r  = a ./ sqrt(c);
ns = vecnorm(ys, 2, 1);
scale = r ./ ns; scale(ns < 1e-300) = 0;
v = ys .* scale;
end
