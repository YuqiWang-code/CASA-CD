function y = exp_lorentz(v, c)
% 洛伦兹指数映射 exp_o: T_o L^n_c (~ R^n) -> L^n_c (~ R^{n+1})
%   v: n x N 列向量为切空间向量（锚点 o = (1/sqrt(c), 0, ..., 0)）
%   y: (n+1) x N，满足 <y,y>_L = -1/c, y_0 > 0
% 公式: y_0 = cosh(a)/sqrt(c),  y_s = (sinh(a)/a) * v,  a = sqrt(c)*||v||
r  = vecnorm(v, 2, 1);            % 1 x N
a  = sqrt(c) .* r;                % 1 x N
tiny = a < 1e-12;
sa = sinh(a) ./ a;                % sinh(a)/a -> 1 (a->0)
sa(tiny) = 1;
y0 = cosh(a) ./ sqrt(c);          % 1 x N
ys = sa .* v;                     % n x N
y  = [y0; ys];
end
